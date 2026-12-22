#!/usr/bin/env python3
"""Colab-Optimized Training, Export, Parity & 3-Suite Gate Pipeline for MicroAgent v7-Agent-50M.

Architecture (`v7-agent-50m`, MAGENT04 INT8-only, ZERO Q4_0):
  - ~49.5M total unique params / ~10.7M active compute per token
  - Optimal LoopMoE topology (arXiv:2611.34276): 2 prelude + 3x2 core (30%) + 2 coda = 10 eff layers
  - Gated inner-loop fusion + Prelude->Coda cross-stage residual
  - DeepSeekMoE: 1x384 shared + 16x384 Top-2 routed (single-sync CUDA dispatch!)
  - Engram: 2 x (8 x 12,007 x 48) (~23% of sparse, arXiv:2601.07372)
  - Gemma-3 Hybrid 2K Attention: 5 local (W=256) / 5 global (2,048 tokens)
  - Code-ASCII 4096 BPE tokenizer (shorter C++/Rust sequences!)

Colab Features:
  - Auto-detects T4 (fp16 + GradScaler) vs L4/A100 (bf16, no scaler) vs CPU smoke test
  - Memory-mapped uint16 `.bin` pretraining shard loader (RAM-lean for 300M-1B tokens!)
  - Seamless --resume checkpointing (model + optimizer + step + RNG) to Google Drive
  - Sequence length curriculum (512 -> 1024 -> 2048) during pretraining
  - Stage 2 Unified SFT + optional BPM distillation (data_cache/v7_bpm_kd.pt) + 2K replay
  - 3-suite gate: 184-task promotion gate + Real-World-59 + Messy-21

Usage:
  python3 scripts/train_v7_agent.py --stage smoke
  python3 scripts/train_v7_agent.py --stage pretrain --data-bin /content/drive/.../v7_pretrain.bin --out-dir /content/drive/.../ckpt --steps 8000 --resume
  python3 scripts/train_v7_agent.py --stage sft --init-ckpt .../stage1_pretrain_fp32.pt --sft-pt data_cache/v7_agent_sft_tok4096.pt --bpm-pt data_cache/v7_bpm_kd.pt --steps 2000 --resume
  python3 scripts/train_v7_agent.py --stage eval --magent .../micro_agent_v7_agent_50m_i8.magent
"""

import argparse
import contextlib
import json
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from microagent.config import ModelConfig, get_model_preset  # noqa: E402
from microagent.model import MicroAgentLM  # noqa: E402
from microagent.optim import HybridMuonAdamW  # noqa: E402
from microagent.quantize import save_int8_checkpoint, set_qat_mode  # noqa: E402
from microagent.tokenizer import ByteBPETokenizer  # noqa: E402
from scripts.export_magent import export_model  # noqa: E402
from scripts.train_all import TailEMA, eval_sft_loss, wsd_lr_scale  # noqa: E402


def _pick_device(requested: str) -> Tuple[torch.device, Optional[torch.dtype], bool]:
    if requested == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(requested)
    if dev.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return dev, torch.bfloat16, False
        return dev, torch.float16, True
    return dev, None, False


def _amp_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


def _count_params(model: MicroAgentLM) -> int:
    return sum(p.numel() for p in model.parameters())


def _pad_batch(
    pairs: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
    max_seq: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    clipped = [(x[:max_seq], y[:max_seq]) for x, y in pairs]
    max_l = max(len(x) for x, _ in clipped)
    xs, ys = [], []
    for x, y in clipped:
        pad = max_l - len(x)
        xs.append(x + [pad_id] * pad)
        ys.append(y + [-100] * pad)
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


def _sample_memmap_batch(
    data_mm: np.ndarray,
    bs: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = int(data_mm.shape[0])
    assert n > seq_len + 2, f"Shard too short ({n}) for seq_len={seq_len}"
    starts = [rng.randint(0, n - seq_len - 2) for _ in range(bs)]
    bx = np.stack([data_mm[s : s + seq_len].astype(np.int64) for s in starts])
    by = np.stack([data_mm[s + 1 : s + seq_len + 1].astype(np.int64) for s in starts])
    return torch.from_numpy(bx).to(device, non_blocking=True), torch.from_numpy(by).to(device, non_blocking=True)


def _export_int8(
    model: MicroAgentLM,
    cfg: ModelConfig,
    tok_path: str,
    fp32_path: str,
    int8_pt: str,
    magent_path: str,
) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(fp32_path)) or ".", exist_ok=True)
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.to_dict(), "state_dict": sd_cpu}, fp32_path)
    save_int8_checkpoint(model, int8_pt)
    export_model(fp32_path, tok_path, magent_path, quant="i8")
    return os.path.getsize(magent_path)


def _compute_bpm_loss(
    model: MicroAgentLM,
    records: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    temperature: float = 1.5,
    beta_jsd: float = 0.5,
) -> Tuple[torch.Tensor, float]:
    pairs = [(r["x"], r["y"]) for r in records]
    x, y = _pad_batch(pairs, pad_id, device, max_seq=768)
    logits, ce_loss = model(x, y)
    V = logits.size(-1)
    eps = 1e-7
    kd_losses = []
    for b_i, rec in enumerate(records):
        kd_pos = rec.get("kd_pos") or []
        if not kd_pos:
            continue
        T_len = logits.size(1)
        valid = [k for k, p in enumerate(kd_pos) if p < T_len]
        if not valid:
            continue
        pos_t = torch.tensor([kd_pos[k] for k in valid], dtype=torch.long, device=device)
        s_logits = logits[b_i, pos_t, :] / temperature
        s_logp = F.log_softmax(s_logits, dim=-1)
        s_p = s_logp.exp()
        q_T = torch.full((len(valid), V), eps / V, dtype=s_p.dtype, device=device)
        for m_i, k in enumerate(valid):
            idx_t = torch.tensor(rec["kd_ids"][k], dtype=torch.long, device=device)
            val_t = torch.tensor(rec["kd_probs"][k], dtype=s_p.dtype, device=device)
            q_T[m_i].scatter_add_(0, idx_t, val_t)
        q_T = q_T / q_T.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        q_log = q_T.clamp_min(1e-8).log()
        fwd_kl = (q_T * (q_log - s_logp)).sum(dim=-1).mean()
        rev_kl = (s_p * (s_logp - q_log).clamp(-10.0, 10.0)).sum(dim=-1).mean()
        kd_losses.append((1.0 - beta_jsd) * fwd_kl + beta_jsd * rev_kl)
    if not kd_losses:
        return ce_loss, 0.0
    kd = torch.stack(kd_losses).mean() * (temperature ** 2) * 0.45
    return 0.55 * ce_loss + 0.45 * kd, float(kd.item())


def _save_resume(path: str, model: MicroAgentLM, cfg: ModelConfig, opt: HybridMuonAdamW, step: int, tokens: int, rng: random.Random) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    payload = {
        "config": cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "opt_muon": opt.muon.state_dict() if getattr(opt, "muon", None) is not None else None,
        "opt_adam": opt.adamw.state_dict() if getattr(opt, "adamw", None) is not None else None,
        "step": step,
        "tokens_seen": tokens,
        "rng_state": rng.getstate(),
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _try_resume(path: str, model: MicroAgentLM, opt: HybridMuonAdamW, rng: random.Random) -> Tuple[int, int]:
    if not os.path.isfile(path):
        return 0, 0
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    if ck.get("opt_muon") is not None and getattr(opt, "muon", None) is not None:
        opt.muon.load_state_dict(ck["opt_muon"])
    if ck.get("opt_adam") is not None and getattr(opt, "adamw", None) is not None:
        opt.adamw.load_state_dict(ck["opt_adam"])
    if ck.get("rng_state") is not None:
        rng.setstate(ck["rng_state"])
    print(f"[resume] Resumed from {path} at step {ck['step']} ({ck.get('tokens_seen', 0)/1e6:.2f}M toks)", flush=True)
    return int(ck["step"]), int(ck.get("tokens_seen", 0))


def _load_data_mm(data_bin: str, cache_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    if data_bin and os.path.isfile(data_bin):
        mm = np.memmap(data_bin, dtype=np.uint16, mode="r")
        split = int(mm.shape[0] * 0.995)
        return mm[:split], mm[split:]
    # Fallback to local .pt tensor if no .bin provided
    parts = []
    for fname in ("v6_pro_pretrain_tok2048.pt", "v6_ultra_pretrain_tok2048.pt"):
        p = os.path.join(cache_dir, fname)
        if os.path.isfile(p):
            d = torch.load(p, map_location="cpu", weights_only=False)
            parts.append(d["train_ids"].numpy().astype(np.uint16))
    if not parts:
        raise FileNotFoundError(f"Provide --data-bin or place v6 pretrain .pt files in {cache_dir}")
    arr = np.concatenate(parts)
    split = int(arr.shape[0] * 0.98)
    return arr[:split], arr[split:]


def run_pretrain(args: argparse.Namespace) -> None:
    dev, amp_dt, use_scaler = _pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    tok = ByteBPETokenizer.load(args.tok_path)
    cfg = get_model_preset(args.preset)
    cfg.vocab_size = tok.vocab_size
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    model = MicroAgentLM(cfg).to(dev)
    if cfg.use_engram:
        model.set_engram_canon_map(tok.build_engram_canon_map())
    set_qat_mode(model, "none")

    tr_mm, va_mm = _load_data_mm(args.data_bin, args.cache_dir)
    opt = HybridMuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if dev.type == "cuda" else None

    resume_path = os.path.join(args.out_dir, "stage1_latest_resume.pt")
    start_step, tokens_seen = _try_resume(resume_path, model, opt, rng) if args.resume else (0, 0)
    t0 = time.perf_counter()
    print(
        f"[v7-Agent Pretrain] device={dev} amp={amp_dt} scaler={use_scaler} params={_count_params(model):,} "
        f"| corpus={tr_mm.shape[0]:,} toks | steps={args.steps} (start={start_step}) bs={args.batch_size}x{args.grad_accum}",
        flush=True,
    )

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        # Sequence-length curriculum: 512 (0-70%) -> 1024 (70-88%) -> 2048 (88-100%)
        prog = step / float(args.steps)
        if args.seq_curriculum:
            if prog < 0.70:
                cur_seq, cur_bs = args.seq_len, args.batch_size
            elif prog < 0.88:
                cur_seq, cur_bs = min(1024, cfg.max_seq_len), max(1, args.batch_size // 2)
            else:
                cur_seq, cur_bs = min(2048, cfg.max_seq_len), max(1, args.batch_size // 4)
        else:
            cur_seq, cur_bs = args.seq_len, args.batch_size

        lr_s = wsd_lr_scale(step, args.steps, warmup_ratio=0.05, decay_ratio=0.20, min_scale=0.05)
        opt.set_lr_scale(lr_s)
        opt.zero_grad()
        loss_acc = 0.0

        for _ in range(args.grad_accum):
            bx, by = _sample_memmap_batch(tr_mm, cur_bs, cur_seq, rng, dev)
            with _amp_ctx(dev, amp_dt):
                _, loss = model(bx, by)
                scaled = loss / args.grad_accum
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            loss_acc += float(loss.item()) / args.grad_accum
            tokens_seen += int(bx.numel())

        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(opt.muon) if getattr(opt, "muon", None) is not None else None
            scaler.unscale_(opt.adamw) if getattr(opt, "adamw", None) is not None else None
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if getattr(opt, "muon", None) is not None:
                scaler.step(opt.muon)
            if getattr(opt, "adamw", None) is not None:
                scaler.step(opt.adamw)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.update_moe_biases(gamma=0.001)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad(), _amp_ctx(dev, amp_dt):
                vx, vy = _sample_memmap_batch(va_mm, min(4, cur_bs), min(512, cur_seq), rng, dev)
                _, vl = model(vx, vy)
            model.train()
            dt = time.perf_counter() - t0
            print(
                f"  [step {step:5d}/{args.steps}] seq={cur_seq} tok={tokens_seen/1e6:.2f}M lr={lr_s:.3f} "
                f"train={loss_acc:.4f} val={vl.item():.4f} ({dt:.0f}s)",
                flush=True,
            )
        if args.save_every > 0 and step % args.save_every == 0:
            _save_resume(resume_path, model, cfg, opt, step, tokens_seen, rng)

    fp32_out = os.path.join(args.out_dir, "stage1_pretrain_fp32.pt")
    i8_pt = os.path.join(args.out_dir, "stage1_pretrain_int8.pt")
    mag_out = os.path.join(args.out_dir, "stage1_pretrain_i8.magent")
    sz = _export_int8(model, cfg, args.tok_path, fp32_out, i8_pt, mag_out)
    print(f"[v7-Agent Pretrain DONE] Exported {mag_out} ({sz/(1024*1024):.2f} MiB MAGENT04 INT8)", flush=True)


def run_sft(args: argparse.Namespace) -> None:
    dev, amp_dt, use_scaler = _pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    tok = ByteBPETokenizer.load(args.tok_path)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MicroAgentLM(cfg).to(dev)
    if cfg.use_engram:
        model.set_engram_canon_map(tok.build_engram_canon_map())
    model.load_state_dict(ckpt["state_dict"], strict=True)
    set_qat_mode(model, "none")

    sft_data = torch.load(args.sft_pt, map_location="cpu", weights_only=False)
    tr_pairs: List[Tuple[List[int], List[int]]] = sft_data["train"]
    va_pairs: List[Tuple[List[int], List[int]]] = sft_data["val"]
    bpm_records: List[Dict[str, Any]] = []
    if args.bpm_pt and os.path.isfile(args.bpm_pt):
        bd = torch.load(args.bpm_pt, map_location="cpu", weights_only=False)
        bpm_records = [r for r in bd.get("records", []) if r.get("kd_pos")]

    opt = HybridMuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if dev.type == "cuda" else None
    ema = TailEMA(decay=0.92)
    rng = random.Random(args.seed)
    resume_path = os.path.join(args.out_dir, "stage2_latest_resume.pt")
    start_step, tokens_seen = _try_resume(resume_path, model, opt, rng) if args.resume else (0, 0)
    qat_start = int(args.steps * 0.70)
    ema_start = int(args.steps * 0.80)
    qat_on = start_step >= qat_start
    if qat_on:
        set_qat_mode(model, "int8")
    t0 = time.perf_counter()
    print(
        f"[v7-Agent SFT] device={dev} amp={amp_dt} sft={len(tr_pairs):,} val={len(va_pairs):,} "
        f"bpm={len(bpm_records)} steps={args.steps} (start={start_step}) qat_start={qat_start}",
        flush=True,
    )

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        if not qat_on and step >= qat_start:
            set_qat_mode(model, "int8")
            qat_on = True
            print(f"  [v7-Agent SFT] Enabled STE INT8-QAT at step {step}", flush=True)
        lr_s = wsd_lr_scale(step, args.steps, warmup_ratio=0.06, decay_ratio=0.25, min_scale=0.05)
        opt.set_lr_scale(lr_s)
        opt.zero_grad()
        sft_acc = 0.0
        bpm_val = 0.0
        for g_i in range(args.grad_accum):
            batch = [rng.choice(tr_pairs) for _ in range(args.batch_size)]
            bx, by = _pad_batch(batch, tok.pad_id, dev, max_seq=1024)
            with _amp_ctx(dev, amp_dt):
                _, loss = model(bx, by)
                if bpm_records and g_i == 0 and step % 2 == 0:
                    kb = [rng.choice(bpm_records) for _ in range(min(4, len(bpm_records)))]
                    kd_tot, bpm_val = _compute_bpm_loss(model, kb, tok.pad_id, dev)
                    loss = 0.65 * loss + 0.35 * kd_tot
                scaled = loss / args.grad_accum
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            sft_acc += float(loss.item()) / args.grad_accum
            tokens_seen += int(bx.numel())

        if scaler is not None and scaler.is_enabled():
            if getattr(opt, "muon", None) is not None:
                scaler.unscale_(opt.muon)
            if getattr(opt, "adamw", None) is not None:
                scaler.unscale_(opt.adamw)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if getattr(opt, "muon", None) is not None:
                scaler.step(opt.muon)
            if getattr(opt, "adamw", None) is not None:
                scaler.step(opt.adamw)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.update_moe_biases(gamma=0.001)
        if step >= ema_start:
            ema.update(model)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            vl = eval_sft_loss(model, va_pairs, min(8, args.batch_size), tok.pad_id, 768, dev, iters=4)
            print(f"  [step {step:4d}/{args.steps}] lr={lr_s:.3f} sft={sft_acc:.4f} bpm={bpm_val:.3f} val={vl:.4f} qat={qat_on} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if args.save_every > 0 and step % args.save_every == 0:
            _save_resume(resume_path, model, cfg, opt, step, tokens_seen, rng)

    if ema.shadow:
        ema.apply_to(model)
    set_qat_mode(model, "none")
    fp32_out = os.path.join(args.out_dir, "micro_agent_v7_agent_50m_fp32.pt")
    i8_pt = os.path.join(args.out_dir, "micro_agent_v7_agent_50m_int8.pt")
    mag_out = os.path.join(args.out_dir, "micro_agent_v7_agent_50m_i8.magent")
    sz = _export_int8(model, cfg, args.tok_path, fp32_out, i8_pt, mag_out)
    print(f"[v7-Agent SFT DONE] Exported {mag_out} ({sz/(1024*1024):.2f} MiB MAGENT04 INT8)", flush=True)


def run_eval(args: argparse.Namespace) -> None:
    from scripts.eval_messy_chat import evaluate_messy
    from scripts.eval_realworld_chat import evaluate_realworld
    from scripts.self_learn_v2 import evaluate_gate_suite

    gate = evaluate_gate_suite(args.magent, args.tok_path)
    rw = evaluate_realworld(args.magent, verbose=False)
    ms = evaluate_messy(args.magent, verbose=False)
    print(json.dumps({
        "model": args.magent,
        "gate_184": gate["composite_score"],
        "core_42": gate["core_42"],
        "tools_82_pct": gate["tools_82_pct"],
        "stress_12": gate["stress_12"],
        "long_2k_20": gate["long_2k_20"],
        "unseen_18": gate["unseen_18"],
        "heldout_60": gate["heldout_60"],
        "realworld_59": f"{rw['total_pass']}/{rw['total_items']} ({rw['total_pct']}%)",
        "rw_false_refusals": rw["false_refusals"],
        "messy_21": f"{ms['total_pass']}/{ms['total_items']} ({ms['total_pct']}%)",
        "messy_convs": ms["convs_ok"],
    }, indent=2), flush=True)


def run_smoke(args: argparse.Namespace) -> None:
    """Verify v7-Agent-50M MAGENT04 INT8 export, Rust load/generate, AND Python-vs-Rust parity!"""
    import subprocess
    from scripts.self_learn_v3 import RustWorkerV3

    tok = ByteBPETokenizer.load(args.tok_path)
    cfg = get_model_preset(args.preset)
    cfg.vocab_size = tok.vocab_size
    torch.manual_seed(42)
    model = MicroAgentLM(cfg).eval()
    if cfg.use_engram:
        model.set_engram_canon_map(tok.build_engram_canon_map())
    # Perturb LoopMoE gates slightly away from symmetric defaults to prove parity catches sign/order bugs!
    if cfg.use_loop_fusion:
        with torch.no_grad():
            model.loop_ret_gate.uniform_(0.5, 2.0)
            model.loop_in_gate.uniform_(-2.0, -0.5)
            model.pc_alpha.uniform_(0.05, 0.25)

    n_params = _count_params(model)
    print(f"[smoke] Built {cfg.name}: {n_params:,} unique params, vocab={cfg.vocab_size}, d={cfg.d_model}, eff_L={cfg.n_effective_layers}, loop_fusion={cfg.use_loop_fusion}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        fp32_p = os.path.join(td, "v7_agent_smoke_fp32.pt")
        i8_pt = os.path.join(td, "v7_agent_smoke_int8.pt")
        mag_p = os.path.join(td, "v7_agent_smoke_i8.magent")
        t0 = time.perf_counter()
        sz = _export_int8(model, cfg, args.tok_path, fp32_p, i8_pt, mag_p)
        print(f"[smoke] Exported MAGENT04 INT8: {sz/(1024*1024):.2f} MiB ({sz:,} bytes) in {time.perf_counter()-t0:.1f}s", flush=True)

        # Real numerical parity check (PyTorch FP32 vs Rust MAGENT04 INT8)
        rust_bin = os.path.join(REPO_ROOT, "rust", "target", "release", "microagent")
        probe_text = "<|bos|><|sys|>Tools: calc, python, files, memory.<|user|>What is 37 times 48?"
        proc = subprocess.run(
            [rust_bin, "parity", "--model", mag_p, "--text", probe_text],
            capture_output=True, text=True, timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Rust parity failed:\n{proc.stderr}")
        ids_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("IDS=")][0][4:]
        log_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("LOGITS=")][0][7:]
        ids = [int(x) for x in ids_line.split(",")]
        logits_rs = torch.tensor([float(x) for x in log_line.split(",")], dtype=torch.float32)
        with torch.no_grad():
            logits_pt, _ = model(torch.tensor([ids], dtype=torch.long))
            logits_pt = logits_pt[0, -1].float()
        # Pointer-copy models return log-probs; compare normalized distributions directly
        cos = float(F.cosine_similarity(logits_pt.unsqueeze(0), logits_rs.unsqueeze(0)).item())
        max_abs = float((logits_pt - logits_rs).abs().max().item())
        mean_abs = float((logits_pt - logits_rs).abs().mean().item())
        pt_top1 = int(logits_pt.argmax().item())
        rs_top1 = int(logits_rs.argmax().item())
        print(
            f"[smoke] MAGENT04 PyTorch-vs-Rust INT8 parity: cos={cos:.6f} mean_abs={mean_abs:.5f} max_abs={max_abs:.5f} top1_pt={pt_top1} top1_rs={rs_top1}",
            flush=True,
        )
        assert cos > 0.98 and mean_abs < 0.05, f"Parity drift too large: cos={cos} mean_abs={mean_abs}"

        # Benchmark Rust decode speed on 64 tokens
        bp = subprocess.run(
            [rust_bin, "bench-speed", "--model", mag_p, "--steps", "64"],
            capture_output=True, text=True, timeout=60,
        )
        print("[smoke] Rust CPU bench-speed:\n" + bp.stdout.strip(), flush=True)

        # Check end-to-end sample-worker generation
        w = RustWorkerV3(mag_p)
        t1 = time.perf_counter()
        r = w.query(os.path.join(REPO_ROOT, "workspace_sample"), {}, "hi", temp=0.0, top_k=0, seed=0, keep_hist=False)
        w.close()
        print(f"[smoke] Rust MAGENT04 load+generate OK in {(time.perf_counter()-t1)*1000:.0f} ms | tokens={r.get('tokens')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="MicroAgent v7-Agent-50M Colab-optimized pipeline")
    ap.add_argument("--stage", required=True, choices=["pretrain", "sft", "eval", "smoke"])
    ap.add_argument("--preset", default="v7-agent-50m")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--tok-path", default="checkpoints/v7_agent/tokenizer_v7_4096.json")
    ap.add_argument("--cache-dir", default="data_cache")
    ap.add_argument("--data-bin", default="")
    ap.add_argument("--out-dir", default="checkpoints/v7_agent")
    ap.add_argument("--init-ckpt", default="checkpoints/v7_agent/stage1_pretrain_fp32.pt")
    ap.add_argument("--sft-pt", default="data_cache/v7_agent_sft_tok4096.pt")
    ap.add_argument("--bpm-pt", default="data_cache/v7_bpm_kd.pt")
    ap.add_argument("--magent", default="checkpoints/v7_agent/micro_agent_v7_agent_50m_i8.magent")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seq-curriculum", action="store_true")
    ap.add_argument("--muon-lr", type=float, default=0.014)
    ap.add_argument("--adam-lr", type=float, default=1.4e-3)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    if args.stage == "pretrain":
        run_pretrain(args)
    elif args.stage == "sft":
        run_sft(args)
    elif args.stage == "eval":
        run_eval(args)
    else:
        run_smoke(args)


if __name__ == "__main__":
    main()
