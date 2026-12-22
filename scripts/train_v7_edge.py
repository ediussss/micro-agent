"""Unified GPU-ready training, export, and 3-suite gating pipeline for MicroAgent v7-Edge.

v7-Edge (~35.4M total / ~6.7M active params per token, strictly INT8-only MAGENT03, zero Q4_0):
  - 2x width vs v6-Pro: d_model=384, n_heads=6, n_kv_heads=2, head_dim=64
  - 10 effective layers (1 prelude + 4x2 recurrent + 1 coda)
  - DeepSeekMoE: 1x384 shared + 12x384 Top-2 routed (1,152 active FFN dim per layer)
  - DeepSeek Engram: 2 tables x 8 heads x 10,883 prime buckets x 48 dim
  - Gemma-3 Hybrid 2K Attention: 5 local (W=256) / 5 global (2,048 tokens)
  - Reuses Code-ASCII 2048 BPE tokenizer & ALL existing v6_ultra + v6_messy caches (0% eval leak)

Auto-uses CUDA (bf16/fp16 AMP) when available; runs clean CPU fallback for smoke tests.

Usage (on Colab / Kaggle / RunPod GPU):
  python3 scripts/train_v7_edge.py --stage pretrain --steps 4000 --batch-size 16 --grad-accum 2 --seq-len 512
  python3 scripts/train_v7_edge.py --stage sft --init-ckpt checkpoints/v7_edge/stage1_pretrain_fp32.pt --steps 1500
  python3 scripts/train_v7_edge.py --stage eval --magent checkpoints/v7_edge/micro_agent_v7_edge_i8.magent

Quick end-to-end PyTorch -> MAGENT03 INT8 -> Rust runtime smoke test (CPU, ~15s):
  python3 scripts/train_v7_edge.py --stage smoke
"""

import argparse
import contextlib
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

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


def _pick_device(requested: str) -> Tuple[torch.device, Optional[torch.dtype]]:
    if requested == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(requested)
    if dev.type == "cuda":
        amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return dev, amp_dt
    return dev, None


def _amp_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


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


def _sample_pretrain_batch(
    ids: torch.Tensor,
    bs: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = ids.numel()
    starts = [rng.randint(0, n - seq_len - 2) for _ in range(bs)]
    bx = torch.stack([ids[s : s + seq_len] for s in starts]).long().to(device)
    by = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts]).long().to(device)
    return bx, by


def _export_int8(
    model: MicroAgentLM,
    cfg: ModelConfig,
    tok_path: str,
    fp32_path: str,
    int8_pt: str,
    magent_path: str,
) -> int:
    os.makedirs(os.path.dirname(fp32_path) or ".", exist_ok=True)
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.to_dict(), "state_dict": sd_cpu}, fp32_path)
    save_int8_checkpoint(model, int8_pt)
    export_model(fp32_path, tok_path, magent_path, quant="i8")
    return os.path.getsize(magent_path)


def _count_params(model: MicroAgentLM) -> int:
    return sum(p.numel() for p in model.parameters())


def _load_pretrain_ids(cache_dir: str) -> Tuple[torch.Tensor, torch.Tensor]:
    train_parts, val_parts = [], []
    for fname in ("v6_pro_pretrain_tok2048.pt", "v6_ultra_pretrain_tok2048.pt"):
        path = os.path.join(cache_dir, fname)
        if os.path.isfile(path):
            d = torch.load(path, map_location="cpu", weights_only=False)
            train_parts.append(d["train_ids"].long())
            if "val_ids" in d:
                val_parts.append(d["val_ids"].long())
    if not train_parts:
        raise FileNotFoundError(f"No v6 pretrain token files found in {cache_dir}")
    tr = torch.cat(train_parts, dim=0)
    va = torch.cat(val_parts, dim=0) if val_parts else tr[:50000]
    return tr, va


def _load_sft_pairs(cache_dir: str) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]]]:
    """Combine clean v6_ultra SFT + precision polish + v6_messy_m3 phone-chat + native 2K long-context."""
    train_pairs: List[Tuple[List[int], List[int]]] = []
    val_pairs: List[Tuple[List[int], List[int]]] = []
    specs = [
        ("v6_ultra_sft_tok2048.pt", 1),
        ("v6_ultra_precision_polish_tok2048.pt", 1),
        ("v6_messy_m3_tok2048.pt", 1),
    ]
    for fname, mult in specs:
        path = os.path.join(cache_dir, fname)
        if os.path.isfile(path):
            d = torch.load(path, map_location="cpu", weights_only=False)
            train_pairs.extend(d.get("train", []) * mult)
            val_pairs.extend(d.get("val", [])[:100])
    l2k_pairs: List[Tuple[List[int], List[int]]] = []
    for fname in ("v6_pro_long2k_tok2048.pt", "v6_ultra_long2k_tok2048.pt"):
        path = os.path.join(cache_dir, fname)
        if os.path.isfile(path):
            d = torch.load(path, map_location="cpu", weights_only=False)
            l2k_pairs.extend(d.get("train_pairs", d.get("train", [])))
    if not train_pairs:
        raise FileNotFoundError(f"No v6 SFT token files found in {cache_dir}")
    return train_pairs, val_pairs, l2k_pairs


def run_pretrain(args: argparse.Namespace) -> None:
    dev, amp_dt = _pick_device(args.device)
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

    tr_ids, va_ids = _load_pretrain_ids(args.cache_dir)
    opt = HybridMuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.05)
    t0 = time.perf_counter()
    tokens_seen = 0
    print(
        f"[v7-Edge Pretrain] device={dev} amp={amp_dt} params={_count_params(model):,} "
        f"| corpus={tr_ids.numel():,} toks | steps={args.steps} bs={args.batch_size}x{args.grad_accum} seq={args.seq_len}",
        flush=True,
    )

    model.train()
    for step in range(1, args.steps + 1):
        lr_s = wsd_lr_scale(step, args.steps, warmup_ratio=0.05, decay_ratio=0.20, min_scale=0.05)
        opt.set_lr_scale(lr_s)
        opt.zero_grad()
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            bx, by = _sample_pretrain_batch(tr_ids, args.batch_size, args.seq_len, rng, dev)
            with _amp_ctx(dev, amp_dt):
                _, loss = model(bx, by)
            (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum
            tokens_seen += int(bx.numel())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_biases(gamma=0.001)

        if step == 1 or step % 50 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad(), _amp_ctx(dev, amp_dt):
                vx, vy = _sample_pretrain_batch(va_ids, min(4, args.batch_size), args.seq_len, rng, dev)
                _, vl = model(vx, vy)
            model.train()
            dt = time.perf_counter() - t0
            print(
                f"  [step {step:5d}/{args.steps}] tok={tokens_seen/1e6:.2f}M lr={lr_s:.3f} "
                f"train={loss_acc:.4f} val={vl.item():.4f} tok/s={tokens_seen/max(dt,1e-3):.0f} ({dt:.0f}s)",
                flush=True,
            )
        if args.save_every > 0 and step % args.save_every == 0:
            ck_p = os.path.join(args.out_dir, f"stage1_step{step}_fp32.pt")
            torch.save({"config": cfg.to_dict(), "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step}, ck_p)

    fp32_out = os.path.join(args.out_dir, "stage1_pretrain_fp32.pt")
    i8_pt = os.path.join(args.out_dir, "stage1_pretrain_int8.pt")
    mag_out = os.path.join(args.out_dir, "stage1_pretrain_i8.magent")
    sz = _export_int8(model, cfg, args.tok_path, fp32_out, i8_pt, mag_out)
    print(f"[v7-Edge Pretrain DONE] Exported {mag_out} ({sz/1e6:.2f} MB INT8)", flush=True)


def run_sft(args: argparse.Namespace) -> None:
    dev, amp_dt = _pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    tok = ByteBPETokenizer.load(args.tok_path)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MicroAgentLM(cfg).to(dev)
    if cfg.use_engram:
        model.set_engram_canon_map(tok.build_engram_canon_map())
    model.load_state_dict(ckpt["state_dict"])
    set_qat_mode(model, "none")

    tr_pairs, va_pairs, l2k_pairs = _load_sft_pairs(args.cache_dir)
    opt = HybridMuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.01)
    ema = TailEMA(decay=0.92)
    rng = random.Random(args.seed)
    qat_start = int(args.steps * 0.70)
    ema_start = int(args.steps * 0.80)
    qat_on = False
    t0 = time.perf_counter()
    print(
        f"[v7-Edge SFT] device={dev} amp={amp_dt} sft={len(tr_pairs):,} l2k={len(l2k_pairs):,} "
        f"| steps={args.steps} qat_start={qat_start}",
        flush=True,
    )

    model.train()
    for step in range(1, args.steps + 1):
        if not qat_on and step >= qat_start:
            set_qat_mode(model, "int8")
            qat_on = True
            print(f"  [v7-Edge SFT] Enabled STE INT8-QAT at step {step}", flush=True)
        lr_s = wsd_lr_scale(step, args.steps, warmup_ratio=0.06, decay_ratio=0.25, min_scale=0.05)
        opt.set_lr_scale(lr_s)
        opt.zero_grad()
        sft_acc = 0.0
        for g_i in range(args.grad_accum):
            batch = [rng.choice(tr_pairs) for _ in range(args.batch_size)]
            bx, by = _pad_batch(batch, tok.pad_id, dev, max_seq=768)
            with _amp_ctx(dev, amp_dt):
                _, loss = model(bx, by)
                if l2k_pairs and g_i == 0 and step % 6 == 0:
                    lb = [rng.choice(l2k_pairs) for _ in range(2)]
                    lx, ly = _pad_batch(lb, tok.pad_id, dev, max_seq=2048)
                    _, l2k_loss = model(lx, ly)
                    loss = loss + 0.25 * l2k_loss
            (loss / args.grad_accum).backward()
            sft_acc += float(loss.item()) / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_biases(gamma=0.001)
        if step >= ema_start:
            ema.update(model)

        if step == 1 or step % 50 == 0 or step == args.steps:
            vl = eval_sft_loss(model, va_pairs, min(8, args.batch_size), tok.pad_id, 768, dev, iters=4)
            print(f"  [step {step:4d}/{args.steps}] lr={lr_s:.3f} sft={sft_acc:.4f} val={vl:.4f} qat={qat_on} ({time.perf_counter()-t0:.0f}s)", flush=True)

    if ema.shadow:
        ema.apply_to(model)
    set_qat_mode(model, "none")
    fp32_out = os.path.join(args.out_dir, "micro_agent_v7_edge_fp32.pt")
    i8_pt = os.path.join(args.out_dir, "micro_agent_v7_edge_int8.pt")
    mag_out = os.path.join(args.out_dir, "micro_agent_v7_edge_i8.magent")
    sz = _export_int8(model, cfg, args.tok_path, fp32_out, i8_pt, mag_out)
    print(f"[v7-Edge SFT DONE] Exported {mag_out} ({sz/1e6:.2f} MB INT8)", flush=True)


def run_eval(args: argparse.Namespace) -> None:
    from scripts.eval_messy_chat import evaluate_messy
    from scripts.eval_realworld_chat import evaluate_realworld
    from scripts.self_learn_v2 import evaluate_gate_suite

    gate = evaluate_gate_suite(args.magent, args.tok_path)
    rw = evaluate_realworld(args.magent, verbose=False)
    ms = evaluate_messy(args.magent, verbose=False)
    summary = {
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
    }
    print(json.dumps(summary, indent=2), flush=True)


def run_smoke(args: argparse.Namespace) -> None:
    """Verify v7-Edge instantiates, exports cleanly to INT8 MAGENT03, and runs in the Rust binary."""
    import tempfile
    from scripts.self_learn_v3 import RustWorkerV3

    tok = ByteBPETokenizer.load(args.tok_path)
    cfg = get_model_preset(args.preset)
    cfg.vocab_size = tok.vocab_size
    model = MicroAgentLM(cfg)
    if cfg.use_engram:
        model.set_engram_canon_map(tok.build_engram_canon_map())
    n_params = _count_params(model)
    print(f"[smoke] Built {cfg.name}: {n_params:,} unique params, d_model={cfg.d_model}, eff_layers={cfg.n_effective_layers}", flush=True)

    with tempfile.TemporaryDirectory() as td:
        fp32_p = os.path.join(td, "v7_smoke_fp32.pt")
        i8_pt = os.path.join(td, "v7_smoke_int8.pt")
        mag_p = os.path.join(td, "v7_smoke_i8.magent")
        t0 = time.perf_counter()
        sz = _export_int8(model, cfg, args.tok_path, fp32_p, i8_pt, mag_p)
        print(f"[smoke] Exported MAGENT03 INT8: {sz / (1024*1024):.2f} MiB ({sz:,} bytes) in {time.perf_counter()-t0:.1f}s", flush=True)

        w = RustWorkerV3(mag_p)
        ws = os.path.join(REPO_ROOT, "workspace_sample")
        t1 = time.perf_counter()
        r = w.query(ws, {}, "hi", temp=0.0, top_k=0, seed=0, keep_hist=False)
        w.close()
        print(f"[smoke] Rust MAGENT03 load+generate OK in {(time.perf_counter()-t1)*1000:.0f} ms | tokens={r.get('tokens')} model_ms={r.get('model_ms')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="MicroAgent v7-Edge (35.4M INT8 MoE+Engram) pipeline")
    ap.add_argument("--stage", required=True, choices=["pretrain", "sft", "eval", "smoke"])
    ap.add_argument("--preset", default="v7-edge")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--tok-path", default="checkpoints/v6_pro/tokenizer_v6_pro.json")
    ap.add_argument("--cache-dir", default="data_cache")
    ap.add_argument("--out-dir", default="checkpoints/v7_edge")
    ap.add_argument("--init-ckpt", default="checkpoints/v7_edge/stage1_pretrain_fp32.pt")
    ap.add_argument("--magent", default="checkpoints/v7_edge/micro_agent_v7_edge_i8.magent")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--adam-lr", type=float, default=1.5e-3)
    ap.add_argument("--save-every", type=int, default=500)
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
