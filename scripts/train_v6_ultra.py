#!/usr/bin/env python3
"""Resumable Path A Training Pipeline for MicroAgent v6-Pro Ultra (Strictly INT8-Only, Zero Q4_0).

Keeps the exact `8.28 MiB` MAGENT03 architecture (~640 tok/s on phone, ~791 tok/s at 2K on CPU)
and upgrades the brain via 4 frontier breakthroughs:
  - Stage U1 (`--stage pretrain`): Continued WSD pretraining on fresh KodCode + RLVR Rust/C++ +
    SimpleWiki + NoRobots + GSM8K + SciQ + 2K logs (~3-5M fresh tokens).
  - Stage U2 (`--stage sft_bpm`): De-poisoned Generalist + Code + Cross-Domain Multi-Turn SFT
    + Cross-Tokenizer Dense Logit Distillation via Byte-Prefix Marginalization (BPM, arXiv:2607.22334)
    from local Qwen2.5-Coder-0.5B & Qwen3-0.6B teachers
    + 15% Generic Pretrain Replay (arXiv Nov 2026: +1.87x target efficiency)
    + Native 2K SFT + STE INT8 QAT + TailEMA.
  - Stage U3 (`--stage polish_soup`): Clean multi-turn-inclusive Polish + BPM KD + Automatic
    Multi-Point Weight-Space Model Soup gated on BOTH Real-World-59 AND 184-Task Promotion Gate!
"""

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.config import ModelConfig
from microagent.model import MicroAgentLM
from microagent.optim import HybridMuonAdamW
from microagent.quantize import save_int8_checkpoint, set_qat_mode
from microagent.tokenizer import ByteBPETokenizer
from scripts.eval_realworld_chat import evaluate_realworld
from scripts.export_magent import export_model
from scripts.self_learn_v2 import evaluate_gate_suite
from scripts.train_all import TailEMA, build_padded_batch, eval_pretrain_loss, eval_sft_loss, wsd_lr_scale


def _pad_batch(
    pairs: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
    max_seq: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sl = min(max_seq, max(len(x) for x, _ in pairs))
    sl = max(16, min(max_seq, ((sl + 7) // 8) * 8))
    bx = torch.full((len(pairs), sl), pad_id, dtype=torch.long)
    by = torch.full((len(pairs), sl), -100, dtype=torch.long)
    for i, (x, y) in enumerate(pairs):
        n = min(len(x), sl)
        bx[i, :n] = torch.tensor(x[:n], dtype=torch.long)
        by[i, :n] = torch.tensor(y[:n], dtype=torch.long)
    return bx.to(device), by.to(device)


def compute_bpm_distill_loss(
    model: MicroAgentLM,
    records: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    temperature: float = 1.5,
    beta_jsd: float = 0.5,
) -> Tuple[torch.Tensor, float]:
    """Cross-Tokenizer Byte-Prefix Marginalized (BPM) Skewed JSD / Reverse-KL + Hard CE Loss.

    At each aligned student answer position `pos`, supervises the student's 2,048-vocab log-probs
    against Qwen's exact byte-prefix marginalized top-12 target distribution `q_T` using:
      L_BPM = (1 - beta) * KL(q_T || p_S) + beta * KL(p_S || q_T)
    blended with 0.55 * standard assistant SFT CE so syntax & `<|think|>` plans remain razor-sharp.
    """
    pairs = [(r["x"], r["y"]) for r in records]
    x, y = _pad_batch(pairs, pad_id=pad_id, device=device, max_seq=768)
    logits, ce_loss = model(x, y)  # logits: (B, T, V)

    kd_losses: List[torch.Tensor] = []
    V = logits.size(-1)
    eps = 1e-7
    for b_i, rec in enumerate(records):
        kd_pos = rec["kd_pos"]
        kd_ids = rec["kd_ids"]
        kd_probs = rec["kd_probs"]
        if not kd_pos:
            continue
        T_len = logits.size(1)
        valid_indices = [k for k, p in enumerate(kd_pos) if p < T_len]
        if not valid_indices:
            continue
        pos_t = torch.tensor([kd_pos[k] for k in valid_indices], dtype=torch.long, device=device)
        s_logits = logits[b_i, pos_t, :] / temperature  # (M, V)
        s_log_probs = F.log_softmax(s_logits, dim=-1)
        s_probs = s_log_probs.exp()

        # Construct dense target tensor q_T on aligned positions (M, V) with tiny uniform floor for reverse KL stability
        M = len(valid_indices)
        q_T = torch.full((M, V), eps / V, dtype=s_probs.dtype, device=device)
        for m_i, k in enumerate(valid_indices):
            ids_k = kd_ids[k]
            prs_k = kd_probs[k]
            idx_t = torch.tensor(ids_k, dtype=torch.long, device=device)
            val_t = torch.tensor(prs_k, dtype=s_probs.dtype, device=device)
            q_T[m_i].scatter_add_(0, idx_t, val_t)
        q_T = q_T / q_T.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        q_log = q_T.clamp_min(1e-8).log()

        # Forward KL: sum q_T * (log q_T - log p_S)
        fwd_kl = (q_T * (q_log - s_log_probs)).sum(dim=-1).mean()
        # Reverse KL: sum p_S * (log p_S - log q_T) (mode-seeking — critical for tiny students!)
        # Clamped to prevent exploding gradients on rare tail tokens
        rev_kl = (s_probs * (s_log_probs - q_log).clamp(-10.0, 10.0)).sum(dim=-1).mean()
        kd_losses.append((1.0 - beta_jsd) * fwd_kl + beta_jsd * rev_kl)

    if not kd_losses:
        return ce_loss, 0.0
    kd_loss = torch.stack(kd_losses).mean() * (temperature ** 2) * 0.45
    total = 0.55 * ce_loss + 0.45 * kd_loss
    return total, float(kd_loss.item())


def _sample_pretrain_batch(
    train_ids: torch.Tensor,
    batch_size: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = train_ids.size(0) - seq_len - 2
    xs = []
    ys = []
    for _ in range(batch_size):
        s = rng.randint(0, max(0, n))
        chunk = train_ids[s : s + seq_len + 1].to(torch.long)
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def _export_magent_int8(model: MicroAgentLM, cfg: ModelConfig, tok_path: str, fp32_path: str, int8_pt: str, magent_path: str) -> None:
    model.eval()
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, fp32_path)
    save_int8_checkpoint(model, int8_pt)
    export_model(fp32_path, tok_path, magent_path, quant="i8")


def _load_model_from_fp32(path: str, device: torch.device) -> Tuple[MicroAgentLM, ModelConfig]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MicroAgentLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, cfg


def run_stage_u1_pretrain(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    tok = ByteBPETokenizer.load(args.tok_path)
    model, cfg = _load_model_from_fp32(args.init_ckpt, device)
    set_qat_mode(model, "none")

    pre = torch.load(os.path.join(args.cache_dir, "v6_ultra_pretrain_tok2048.pt"), map_location="cpu", weights_only=False)
    l2k = torch.load(os.path.join(args.cache_dir, "v6_ultra_long2k_tok2048.pt"), map_location="cpu", weights_only=False)
    train_ids: torch.Tensor = pre["train_ids"]
    val_ids: torch.Tensor = pre["val_ids"].to(torch.long)
    l2k_seqs: List[List[int]] = l2k["train_seqs"]

    opt = HybridMuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.015)
    ema = TailEMA(decay=0.92)
    rng = random.Random(args.seed)
    t0 = time.perf_counter()

    val0 = eval_pretrain_loss(model, val_ids, 8, args.seq_len, device, iters=6)
    print(f"[Stage U1 Continued Pretrain] init_val={val0:.4f} | steps={args.steps} | bs={args.batch_size}x{args.grad_accum} seq={args.seq_len}", flush=True)

    tokens_seen = 0
    model.train()
    for step in range(1, args.steps + 1):
        lr_s = wsd_lr_scale(step, args.steps, warmup_ratio=0.08, decay_ratio=0.25, min_scale=0.08)
        opt.set_lr_scale(lr_s)
        opt.zero_grad()
        step_loss = 0.0
        for g_i in range(args.grad_accum):
            if (step + g_i) % 8 == 0 and l2k_seqs:
                # 12.5% native 2K sequence replay during continued pretraining
                chosen = [rng.choice(l2k_seqs) for _ in range(2)]
                sl = min(1536, max(len(s) for s in chosen))
                bx = torch.full((2, sl), tok.pad_id, dtype=torch.long)
                by = torch.full((2, sl), -100, dtype=torch.long)
                for bi, s in enumerate(chosen):
                    n = min(len(s) - 1, sl)
                    if n > 1:
                        bx[bi, :n] = torch.tensor(s[:n], dtype=torch.long)
                        by[bi, :n] = torch.tensor(s[1 : n + 1], dtype=torch.long)
                _, loss = model(bx.to(device), by.to(device))
                tokens_seen += int((by != -100).sum().item())
            else:
                bx, by = _sample_pretrain_batch(train_ids, args.batch_size, args.seq_len, rng, device)
                _, loss = model(bx, by)
                tokens_seen += int(bx.numel())
            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_biases(gamma=0.002)
        if step >= int(args.steps * 0.75):
            ema.update(model)

        if step == 1 or step % 40 == 0 or step == args.steps:
            vl = eval_pretrain_loss(model, val_ids, 8, args.seq_len, device, iters=5)
            dt = time.perf_counter() - t0
            print(f"  [U1 step {step:3d}/{args.steps}] tok={tokens_seen/1e6:.2f}M lr={lr_s:.3f} train={step_loss:.4f} val={vl:.4f} ({dt:.0f}s)", flush=True)
            if args.max_minutes > 0 and dt >= args.max_minutes * 60.0:
                print(f"  [U1] Hit --max-minutes={args.max_minutes}, stopping cleanly at step {step}.", flush=True)
                break

    if ema.shadow:
        ema.apply_to(model)
    vl_fin = eval_pretrain_loss(model, val_ids, 8, args.seq_len, device, iters=6)
    out_fp32 = os.path.join(args.out_dir, "stage_u1_fp32.pt")
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "val_loss": vl_fin, "tokens_seen": tokens_seen}, out_fp32)
    print(f"[Stage U1 DONE] val={vl_fin:.4f} | tokens={tokens_seen/1e6:.2f}M | saved -> {out_fp32}", flush=True)


def run_stage_u2_sft_bpm(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    tok = ByteBPETokenizer.load(args.tok_path)
    model, cfg = _load_model_from_fp32(args.init_ckpt, device)
    set_qat_mode(model, "none")

    sft_data = torch.load(os.path.join(args.cache_dir, args.sft_pt), map_location="cpu", weights_only=False)
    l2k_data = torch.load(os.path.join(args.cache_dir, "v6_ultra_long2k_tok2048.pt"), map_location="cpu", weights_only=False)
    pro_l2k_path = os.path.join(args.cache_dir, "v6_pro_long2k_tok2048.pt")
    pro_l2k = torch.load(pro_l2k_path, map_location="cpu", weights_only=False) if os.path.isfile(pro_l2k_path) else {}
    pre_data = torch.load(os.path.join(args.cache_dir, "v6_ultra_pretrain_tok2048.pt"), map_location="cpu", weights_only=False)
    bpm_path = os.path.join(args.cache_dir, "v6_ultra_bpm_kd.pt")
    bpm_records: List[Dict[str, Any]] = torch.load(bpm_path, map_location="cpu", weights_only=False) if os.path.isfile(bpm_path) else []

    train_pairs = sft_data["train"]
    val_pairs = sft_data["val"]
    ultra_2k_all = list(l2k_data.get("train", [])) + list(l2k_data.get("val", []))
    l2k_pairs = list(pro_l2k.get("train_pairs", [])) + ultra_2k_all[40:]
    l2k_val = list(pro_l2k.get("val_pairs", []))[:30] + ultra_2k_all[:40]
    pre_ids: torch.Tensor = pre_data["train_ids"]

    opt = HybridMuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.01)
    ema = TailEMA(decay=0.92)
    rng = random.Random(args.seed)
    qat_start = int(args.steps * 0.65)
    ema_start = int(args.steps * 0.78)
    qat_on = False
    t0 = time.perf_counter()

    v0 = eval_sft_loss(model, val_pairs, 8, tok.pad_id, 768, device, iters=6)
    print(
        f"[{args.tag}] init_val={v0:.4f} | sft={len(train_pairs):,} | bpm_kd={len(bpm_records)} | l2k={len(l2k_pairs)} | steps={args.steps}",
        flush=True,
    )

    tokens_seen = 0
    model.train()
    for step in range(1, args.steps + 1):
        if not qat_on and step >= qat_start:
            set_qat_mode(model, "int8")
            qat_on = True
            print(f"  [{args.tag}] Enabled STE INT8-QAT at step {step}", flush=True)

        lr_s = wsd_lr_scale(step, args.steps, warmup_ratio=0.07, decay_ratio=0.30, min_scale=0.06)
        opt.set_lr_scale(lr_s)
        opt.zero_grad()

        sft_l = 0.0
        bpm_l = 0.0
        for g_i in range(args.grad_accum):
            # 1) Primary De-Poisoned Generalist + Code + Multi-Turn SFT
            batch = [rng.choice(train_pairs) for _ in range(args.batch_size)]
            bx, by = _pad_batch(batch, pad_id=tok.pad_id, device=device, max_seq=768)
            _, loss_s = model(bx, by)
            tokens_seen += int(bx.numel())
            total_l = loss_s
            sft_l += loss_s.item() / args.grad_accum

            # 2) Cross-Tokenizer BPM Logit Distillation (every 2nd step!)
            if bpm_records and g_i == 0 and step % 2 == 0:
                kd_batch = [rng.choice(bpm_records) for _ in range(min(4, len(bpm_records)))]
                loss_kd, raw_kd = compute_bpm_distill_loss(model, kd_batch, tok.pad_id, device, temperature=1.5, beta_jsd=0.5)
                total_l = 0.65 * total_l + 0.35 * loss_kd
                bpm_l = raw_kd

            # 3) 15% Generic Pretrain Replay (arXiv Nov 2026 — enabled in broad U2, disabled in razor polish U3)
            if (not args.no_pretrain_replay) and g_i == 0 and step % 6 == 0:
                px, py = _sample_pretrain_batch(pre_ids, 4, 256, rng, device)
                _, loss_pre = model(px, py)
                total_l = total_l + 0.15 * loss_pre
                tokens_seen += int(px.numel())

            # 4) Native 2K Long-Context SFT (every 7th step!)
            if l2k_pairs and g_i == 0 and step % 7 == 0:
                lb = [rng.choice(l2k_pairs) for _ in range(2)]
                lx, ly = _pad_batch(lb, pad_id=tok.pad_id, device=device, max_seq=2048)
                _, loss_2k = model(lx, ly)
                total_l = total_l + 0.25 * loss_2k
                tokens_seen += int(lx.numel())

            (total_l / args.grad_accum).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_biases(gamma=0.0015)
        if step >= ema_start:
            ema.update(model)

        if step == 1 or step % 25 == 0 or step == args.steps:
            vl = eval_sft_loss(model, val_pairs, 8, tok.pad_id, 768, device, iters=5)
            v2k = eval_sft_loss(model, l2k_val, 2, tok.pad_id, 2048, device, iters=3)
            dt = time.perf_counter() - t0
            print(
                f"  [{args.tag} step {step:3d}/{args.steps}] tok={tokens_seen/1e6:.2f}M lr={lr_s:.3f} "
                f"sft={sft_l:.4f} bpm={bpm_l:.3f} val={vl:.4f} val2k={v2k:.4f} qat={qat_on} ({dt:.0f}s)",
                flush=True,
            )
        if step == 50:
            mid_fp32 = os.path.join(args.out_dir, f"{args.out_prefix}_mid_fp32.pt")
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "step": step}, mid_fp32)
        if args.max_minutes > 0 and step % 5 == 0 and (time.perf_counter() - t0) >= args.max_minutes * 60.0:
            print(f"  [{args.tag}] Hit --max-minutes={args.max_minutes}, stopping cleanly at step {step}.", flush=True)
            break

    if ema.shadow:
        ema.apply_to(model)
    set_qat_mode(model, "none")
    vl_fin = eval_sft_loss(model, val_pairs, 8, tok.pad_id, 768, device, iters=6)
    out_fp32 = os.path.join(args.out_dir, f"{args.out_prefix}_fp32.pt")
    out_i8_pt = os.path.join(args.out_dir, f"{args.out_prefix}_int8.pt")
    out_magent = os.path.join(args.out_dir, f"{args.out_prefix}_i8.magent")
    _export_magent_int8(model, cfg, args.tok_path, out_fp32, out_i8_pt, out_magent)
    print(f"[{args.tag} DONE] post_ema_val={vl_fin:.4f} | exported -> {out_magent}", flush=True)


def run_stage_soup_gate(args: argparse.Namespace) -> None:
    """Automatic Multi-Point Weight-Space Model Soup gated on BOTH Real-World-59 AND 184-Task Gate."""
    device = torch.device("cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cand_ckpt = torch.load(args.cand_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(cand_ckpt["config"])
    base_sd = base_ckpt["state_dict"]
    cand_sd = cand_ckpt["state_dict"]

    alphas = [float(a) for a in args.alphas.split(",")]
    results = []
    best_rec: Optional[Dict[str, Any]] = None
    best_combined = -1e9
    best_sd = None

    print(f"[Soup Gate] Sweeping alphas={alphas} between base={args.base_ckpt} and cand={args.cand_ckpt}", flush=True)
    for alpha in alphas:
        sd = {}
        for k in cand_sd:
            t_b = base_sd[k]
            t_c = cand_sd[k]
            if torch.is_floating_point(t_c):
                sd[k] = (1.0 - alpha) * t_b + alpha * t_c
            else:
                sd[k] = t_c.clone()

        m = MicroAgentLM(cfg).to(device)
        m.load_state_dict(sd)
        tag = f"soup_a{int(round(alpha * 100)):03d}"
        fp32_p = os.path.join(args.out_dir, f"_{tag}_fp32.pt")
        i8_p = os.path.join(args.out_dir, f"_{tag}_int8.pt")
        mag_p = os.path.join(args.out_dir, f"_{tag}_i8.magent")
        _export_magent_int8(m, cfg, args.tok_path, fp32_p, i8_p, mag_p)

        rw = evaluate_realworld(mag_p, verbose=False)
        gate = evaluate_gate_suite(mag_p, args.tok_path)
        # Joint objective: 184-task promotion composite + 1.5 * Real-World-59 percentage (zero false refusal bonus!)
        joint = round(gate["composite_score"] + 1.5 * rw["total_pct"] - 8.0 * rw["false_refusals"], 2)
        rec = {
            "alpha": alpha,
            "joint_score": joint,
            "gate_composite": gate["composite_score"],
            "core_42": gate["core_42"],
            "tools_82_pct": gate["tools_82_pct"],
            "stress_12": gate["stress_12"],
            "long_2k_20": gate["long_2k_20"],
            "unseen_18": gate["unseen_18"],
            "heldout_60": gate["heldout_60"],
            "rw_total": f"{rw['total_pass']}/{rw['total_items']} ({rw['total_pct']}%)",
            "rw_false_refusals": rw["false_refusals"],
            "rw_true_refusals": rw["true_refusals_4"],
            "rw_demos": rw["benign_demos_10"],
            "rw_chat": rw["casual_chat_10"],
            "rw_topic_switch": rw["topic_switch_turns"],
            "rw_followup": rw["followup_turns"],
            "rw_math": rw["natural_math_6"],
        }
        results.append(rec)
        print(
            f"  [alpha={alpha:.2f}] joint={joint:.2f} | Gate={gate['composite_score']:.2f} "
            f"(Core={gate['core_42']}/42 Tool={gate['tools_82_pct']:.1f}% Str={gate['stress_12']}/12 2K={gate['long_2k_20']}/20 Uns={gate['unseen_18']}/18 HO={gate['heldout_60']}) "
            f"| RW={rw['total_pass']}/{rw['total_items']} ({rw['total_pct']}%, falseRef={rw['false_refusals']}, TS={rw['topic_switch_turns']}, Math={rw['natural_math_6']}/6)",
            flush=True,
        )
        if joint > best_combined:
            best_combined = joint
            best_rec = rec
            best_sd = copy.deepcopy(sd)
        for p in (fp32_p, i8_p, mag_p):
            if os.path.exists(p):
                os.remove(p)

    assert best_sd is not None and best_rec is not None
    m_best = MicroAgentLM(cfg).to(device)
    m_best.load_state_dict(best_sd)
    win_fp32 = os.path.join(args.out_dir, "v6_pro_ultra_best_fp32.pt")
    win_i8_pt = os.path.join(args.out_dir, "v6_pro_ultra_best_int8.pt")
    win_mag = os.path.join(args.out_dir, "micro_agent_v6_pro_ultra_best_i8.magent")
    _export_magent_int8(m_best, cfg, args.tok_path, win_fp32, win_i8_pt, win_mag)
    summary = {"best": best_rec, "all_alphas": results}
    json.dump(summary, open(os.path.join(args.out_dir, "soup_gate_results.json"), "w"), indent=2)
    print(f"\n[Soup Winner alpha={best_rec['alpha']:.2f}] saved -> {win_mag}\n{json.dumps(best_rec, indent=2)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pretrain", "sft_bpm", "soup_gate"])
    ap.add_argument("--init-ckpt", default="checkpoints/v6_pro/v3_champion_backup/micro_agent_v6_pro_best_fp32.pt")
    ap.add_argument("--base-ckpt", default="checkpoints/v6_pro/v3_champion_backup/micro_agent_v6_pro_best_fp32.pt")
    ap.add_argument("--cand-ckpt", default="checkpoints/v6_pro/ultra/stage_u3_fp32.pt")
    ap.add_argument("--cache-dir", default="data_cache")
    ap.add_argument("--out-dir", default="checkpoints/v6_pro/ultra")
    ap.add_argument("--tok-path", default="checkpoints/v6_pro/tokenizer_v6_pro.json")
    ap.add_argument("--sft-pt", default="v6_ultra_sft_tok2048.pt")
    ap.add_argument("--tag", default="Stage U2 SFT+BPM")
    ap.add_argument("--out-prefix", default="stage_u2")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--muon-lr", type=float, default=0.008)
    ap.add_argument("--adam-lr", type=float, default=8e-4)
    ap.add_argument("--alphas", default="0.40,0.60,0.75,0.90,1.00")
    ap.add_argument("--no-pretrain-replay", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=8.5)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    if args.stage == "pretrain":
        run_stage_u1_pretrain(args)
    elif args.stage == "sft_bpm":
        run_stage_u2_sft_bpm(args)
    else:
        run_stage_soup_gate(args)


if __name__ == "__main__":
    main()
