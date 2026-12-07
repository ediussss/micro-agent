#!/usr/bin/env python3
"""Resumable 3-Stage Training Pipeline for MicroAgent v6-Pro (INT8-Only — Zero Q4_0).

Trains the 8.13M-total / 2.35M-active `cpu-micro-v6-pro` architecture:
  - Fine-Grained ReLU^2 DeepSeekMoE (1 shared + 12 routed Top-2, aux-loss-free load balancing)
  - DeepSeek Engram O(1) Conditional N-Gram Memory (steps 0 & 7, INT8-quantizable tables)
  - Code-ASCII 2,048 BPE with 6 explicit domain routing markers (<|dom:py|..2k|>)
  - Gemma 3 Hybrid Local (W=256) / Global (2K) Attention + Global Pointer-Copy Head

Stages:
  --stage prep : Pre-tokenize pretrain, native-2K, broad SFT, and dense SFT caches once.
  --stage 1    : Native-2K Domain-Tagged Pretraining (WSD + MTP + MoE bias + Engram + TailEMA).
  --stage 2a   : Broad Verified Micro-Plan SFT + Repair + Native 2K (WSD Stable).
  --stage 2b   : Dense High-Signal SFT + Native 2K + STE INT8 QAT + TailEMA -> exports MAGENT03 INT8.

Every stage supports `--resume` and `--max-minutes` so long CPU runs save & resume cleanly with zero data loss!
"""

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.config import PRESETS, ModelConfig
from microagent.data.agent_gen import encode_sft_trajectory
from microagent.model import MicroAgentLM
from microagent.optim import HybridMuonAdamW
from microagent.quantize import save_int8_checkpoint, set_qat_mode
from microagent.tokenizer import ByteBPETokenizer
from scripts.export_magent import export_model
from scripts.train_all import TailEMA, build_padded_batch, eval_pretrain_loss, eval_sft_loss, wsd_lr_scale


def ensure_v6_caches(tok: ByteBPETokenizer, cache_dir: str, seed: int = 42) -> Dict[str, str]:
    """Build deterministic, document-shuffled token caches for v6-Pro pretrain, 2K, and SFT."""
    os.makedirs(cache_dir, exist_ok=True)
    paths = {
        "pretrain": os.path.join(cache_dir, f"v6_pro_pretrain_tok{tok.vocab_size}.pt"),
        "long2k": os.path.join(cache_dir, f"v6_pro_long2k_tok{tok.vocab_size}.pt"),
        "sft_broad": os.path.join(cache_dir, f"v6_pro_sft_broad_tok{tok.vocab_size}.pt"),
        "sft_dense": os.path.join(cache_dir, f"v6_pro_sft_dense_tok{tok.vocab_size}.pt"),
    }

    # 1. Pretrain corpus (preserve <|dom:*|> special tokens & shuffle documents before train/val split!)
    if not os.path.isfile(paths["pretrain"]):
        t0 = time.perf_counter()
        raw_path = os.path.join(cache_dir, "v6_pro_pretrain.txt")
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        blocks = [b.strip() for b in raw_text.split("\n\n") if b.strip()]
        rng = random.Random(seed)
        rng.shuffle(blocks)

        eos_id = tok.eos_id
        encoded_blocks: List[List[int]] = []
        sec_blocks: List[List[int]] = []
        for b in blocks:
            ids = tok.encode(b, allow_special=True)
            if len(ids) < 8:
                continue
            ids.append(eos_id)
            encoded_blocks.append(ids)
            if b.startswith("<|dom:sec|>"):
                sec_blocks.append(ids)

        # Also harvest compact <|dom:sec|> Q&A blocks from sft_broad for balanced AppSec pretrain replay
        sft_b_path = os.path.join(cache_dir, "v6_pro_sft_broad.json")
        if os.path.isfile(sft_b_path):
            for tr in json.load(open(sft_b_path, encoding="utf-8")):
                if "<|dom:sec|>" in tr:
                    u = tr.split("<|user|>", 1)[-1].split("<|think|>", 1)[0].strip()
                    a = tr.split("<|ans|>", 1)[-1].replace("<|eos|>", "").strip()
                    if u and a:
                        s_ids = tok.encode(f"<|dom:sec|>Q: {u}\nA: {a}", allow_special=True)
                        s_ids.append(eos_id)
                        sec_blocks.append(s_ids)

        n_val_b = max(400, len(encoded_blocks) // 25)
        val_flat = [t for blk in encoded_blocks[:n_val_b] for t in blk]
        train_flat = [t for blk in encoded_blocks[n_val_b:] for t in blk]
        sec_flat = [t for blk in sec_blocks for t in blk]

        payload = {
            "train_ids": torch.tensor(train_flat, dtype=torch.int32),
            "val_ids": torch.tensor(val_flat, dtype=torch.int32),
            "sec_ids": torch.tensor(sec_flat, dtype=torch.int32),
        }
        torch.save(payload, paths["pretrain"])
        print(
            f"[prep] Pretrain cache -> train={len(train_flat):,} tok | val={len(val_flat):,} tok | "
            f"sec_replay={len(sec_flat):,} tok ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # 2. Native 2K long-context trajectories (both raw token seqs for pretraining AND masked pairs for SFT!)
    if not os.path.isfile(paths["long2k"]):
        t0 = time.perf_counter()
        raw_2k: List[str] = json.load(open(os.path.join(cache_dir, "v6_pro_long2k.json"), encoding="utf-8"))
        rng = random.Random(seed + 19)
        rng.shuffle(raw_2k)
        sft_pairs = [encode_sft_trajectory(tok, tr, max_seq_len=2048) for tr in raw_2k]
        raw_seqs = [tok.encode(tr, allow_special=True)[:2048] for tr in raw_2k]
        n_val = min(80, max(40, len(raw_2k) // 12))
        payload = {
            "train_pairs": sft_pairs[n_val:],
            "val_pairs": sft_pairs[:n_val],
            "train_seqs": raw_seqs[n_val:],
            "val_seqs": raw_seqs[:n_val],
        }
        torch.save(payload, paths["long2k"])
        avg_l = sum(len(s) for s in raw_seqs) / max(1, len(raw_seqs))
        print(
            f"[prep] Native-2K cache -> train={len(sft_pairs)-n_val} | val={n_val} | avg_len={avg_l:.0f} tok ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # 3 & 4. Broad & Dense SFT trajectories (max_seq_len=512; native 2K comes from long2k cache!)
    for key, src_name, s_off in [
        ("sft_broad", "v6_pro_sft_broad.json", 31),
        ("sft_dense", "v6_pro_sft_dense.json", 53),
    ]:
        if not os.path.isfile(paths[key]):
            t0 = time.perf_counter()
            raw_trajs: List[str] = json.load(open(os.path.join(cache_dir, src_name), encoding="utf-8"))
            rng = random.Random(seed + s_off)
            rng.shuffle(raw_trajs)
            pairs = []
            for tr in raw_trajs:
                x, y = encode_sft_trajectory(tok, tr, max_seq_len=512)
                if len(x) >= 8 and any(t != -100 for t in y):
                    pairs.append((x, y))
            n_val = max(250, min(500, len(pairs) // 30))
            torch.save({"train": pairs[n_val:], "val": pairs[:n_val]}, paths[key])
            avg_l = sum(len(x) for x, _ in pairs) / max(1, len(pairs))
            print(
                f"[prep] {key} cache -> train={len(pairs)-n_val:,} | val={n_val} | avg_len={avg_l:.1f} tok ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    return paths


def _build_long_pretrain_batch(
    seqs: List[List[int]],
    batch_size: int,
    pad_id: int,
    max_seq: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chosen = [rng.choice(seqs) for _ in range(batch_size)]
    sl = min(max_seq, max(len(s) for s in chosen))
    sl = max(64, min(max_seq, ((sl + 7) // 8) * 8))
    bx = torch.full((batch_size, sl), pad_id, dtype=torch.long)
    by = torch.full((batch_size, sl), -100, dtype=torch.long)
    for i, s in enumerate(chosen):
        n = min(len(s) - 1, sl)
        if n <= 1:
            continue
        bx[i, :n] = torch.tensor(s[:n], dtype=torch.long)
        by[i, :n] = torch.tensor(s[1 : n + 1], dtype=torch.long)
    return bx.to(device), by.to(device)


@torch.no_grad()
def _eval_long_pretrain(
    model: MicroAgentLM,
    val_seqs: List[List[int]],
    pad_id: int,
    max_seq: int,
    device: torch.device,
    iters: int = 4,
) -> float:
    model.eval()
    rng = random.Random(777)
    losses = []
    for _ in range(iters):
        x, y = _build_long_pretrain_batch(val_seqs, 2, pad_id, max_seq, rng, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def _save_resume(
    path: str,
    cfg: ModelConfig,
    model: MicroAgentLM,
    opt: HybridMuonAdamW,
    ema: TailEMA,
    step: int,
    total_steps: int,
    tokens_seen: int,
    history: List[Dict[str, Any]],
    rng: random.Random,
) -> None:
    tmp = path + ".tmp"
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "opt_muon": opt.muon.state_dict() if opt.muon is not None else None,
            "opt_adam": opt.adamw.state_dict() if opt.adamw is not None else None,
            "ema_shadow": ema.shadow,
            "step": step,
            "total_steps": total_steps,
            "tokens_seen": tokens_seen,
            "history": history,
            "py_rng": rng.getstate(),
            "torch_rng": torch.random.get_rng_state(),
        },
        tmp,
    )
    os.replace(tmp, path)


def _load_resume(
    path: str,
    model: MicroAgentLM,
    opt: HybridMuonAdamW,
    ema: TailEMA,
    rng: random.Random,
    device: torch.device,
) -> Tuple[int, int, List[Dict[str, Any]]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    if opt.muon is not None and ckpt.get("opt_muon") is not None:
        opt.muon.load_state_dict(ckpt["opt_muon"])
    if opt.adamw is not None and ckpt.get("opt_adam") is not None:
        opt.adamw.load_state_dict(ckpt["opt_adam"])
    if ckpt.get("ema_shadow"):
        ema.shadow = ckpt["ema_shadow"]
    if ckpt.get("py_rng") is not None:
        rng.setstate(ckpt["py_rng"])
    if ckpt.get("torch_rng") is not None:
        torch.random.set_rng_state(ckpt["torch_rng"])
    return int(ckpt["step"]), int(ckpt.get("tokens_seen", 0)), list(ckpt.get("history", []))


def run_stage1_pretrain(
    model: MicroAgentLM,
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    caches: Dict[str, str],
    ckpt_dir: str,
    total_steps: int,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    long_seq_len: int,
    muon_lr: float,
    adam_lr: float,
    max_minutes: float,
    resume: bool,
    seed: int,
    device: torch.device,
) -> bool:
    """Stage 1: Native-2K Domain-Tagged Pretraining with WSD, MTP, Aux-Loss-Free MoE, Engram & TailEMA."""
    pt_data = torch.load(caches["pretrain"], map_location="cpu", weights_only=False)
    l2k_data = torch.load(caches["long2k"], map_location="cpu", weights_only=False)
    train_ids = pt_data["train_ids"].long()
    val_ids = pt_data["val_ids"].long()
    sec_ids = pt_data["sec_ids"].long()
    long_train_seqs = l2k_data["train_seqs"]
    long_val_seqs = l2k_data["val_seqs"]

    opt = HybridMuonAdamW(model, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=0.015)
    ema = TailEMA(decay=0.92)
    rng = random.Random(seed + 101)
    resume_path = os.path.join(ckpt_dir, "stage1_resume.pt")
    final_path = os.path.join(ckpt_dir, "stage1_pretrain.pt")
    hist_path = os.path.join(ckpt_dir, "train_v6_history.json")

    start_step = 0
    tokens_seen = 0
    stage_hist: List[Dict[str, Any]] = []
    if resume and os.path.isfile(resume_path):
        start_step, tokens_seen, stage_hist = _load_resume(resume_path, model, opt, ema, rng, device)
        print(
            f"[stage1] Resumed from step {start_step}/{total_steps} ({tokens_seen/1e6:.2f}M tokens seen)",
            flush=True,
        )
    else:
        torch.manual_seed(seed)
        print(
            f"[stage1] Starting fresh | total_steps={total_steps} | B={batch_size}x{grad_accum} T={seq_len} "
            f"(~{batch_size*grad_accum*seq_len:,} tok/step) | NorMuon={opt.param_counts[0]:,} AdamW={opt.param_counts[1]:,}",
            flush=True,
        )

    ema_start = int(total_steps * 0.80)
    bias_stop = int(total_steps * 0.90)
    eval_every = max(20, min(40, total_steps // 12))
    max_start_tr = len(train_ids) - seq_len - 1
    max_start_sec = max(1, len(sec_ids) - seq_len - 1)

    t_run = time.perf_counter()
    t_last = t_run
    toks_since_log = 0
    run_loss = 0.0
    run_n = 0
    moe_stats = {"moe_min_ratio": 1.0, "moe_max_ratio": 1.0}

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        sc = wsd_lr_scale(step - 1, total_steps, warmup_ratio=0.05, decay_ratio=0.20, min_scale=0.05)
        opt.set_lr_scale(sc)
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_toks = 0
        # Every 6th step (~16.7%): native 2K long-context block (trains global RoPE 50k + local W=256 + copy head!)
        # Every 14th step (~7.1%): compact AppSec replay (keeps defensive security sharp with zero essay bloat!)
        if step % 6 == 0:
            n_micro = max(1, grad_accum // 2)
            for _ in range(n_micro):
                bx, by = _build_long_pretrain_batch(long_train_seqs, 2, tok.pad_id, long_seq_len, rng, device)
                _, loss = model(bx, by)
                (loss / n_micro).backward()
                step_loss += loss.item() / n_micro
                step_toks += int((by != -100).sum().item())
        elif step % 14 == 0 and len(sec_ids) > seq_len + 2:
            for _ in range(grad_accum):
                ix = torch.randint(0, max_start_sec, (batch_size,))
                bx = torch.stack([sec_ids[i : i + seq_len] for i in ix]).to(device)
                by = torch.stack([sec_ids[i + 1 : i + seq_len + 1] for i in ix]).to(device)
                _, loss = model(bx, by)
                (loss / grad_accum).backward()
                step_loss += loss.item() / grad_accum
                step_toks += batch_size * seq_len
        else:
            for _ in range(grad_accum):
                ix = torch.randint(0, max_start_tr, (batch_size,))
                bx = torch.stack([train_ids[i : i + seq_len] for i in ix]).to(device)
                by = torch.stack([train_ids[i + 1 : i + seq_len + 1] for i in ix]).to(device)
                _, loss = model(bx, by)
                (loss / grad_accum).backward()
                step_loss += loss.item() / grad_accum
                step_toks += batch_size * seq_len

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step <= bias_stop:
            gamma_cur = 0.018 if step < int(total_steps * 0.45) else 0.006
            moe_stats = model.update_moe_biases(gamma=gamma_cur)
        if step >= ema_start:
            ema.update(model)

        tokens_seen += step_toks
        toks_since_log += step_toks
        run_loss += step_loss
        run_n += 1

        elapsed_min = (time.perf_counter() - t_run) / 60.0
        hit_time_cap = max_minutes > 0 and elapsed_min >= max_minutes and step < total_steps

        if step == 1 or step % eval_every == 0 or step == total_steps or hit_time_cap:
            now = time.perf_counter()
            tps = toks_since_log / max(1e-3, now - t_last)
            avg_tr = run_loss / max(1, run_n)
            val_loss = eval_pretrain_loss(model, val_ids, batch_size, seq_len, device, iters=6)
            val_2k = _eval_long_pretrain(model, long_val_seqs, tok.pad_id, long_seq_len, device, iters=3)
            eg = [round(g, 3) for g in model.engram_gate_means()]
            print(
                f"[stage1] step {step:4d}/{total_steps} | tok={tokens_seen/1e6:.2f}M | lr={sc:.3f} | "
                f"tr={avg_tr:.4f} val={val_loss:.4f} val2k={val_2k:.4f} | "
                f"moe=[{moe_stats['moe_min_ratio']:.2f}..{moe_stats['moe_max_ratio']:.2f}] eg={eg} | "
                f"{tps:,.0f} tok/s | {now-t_run:.0f}s",
                flush=True,
            )
            stage_hist.append(
                {
                    "step": step,
                    "tokens_m": round(tokens_seen / 1e6, 3),
                    "lr_scale": round(sc, 4),
                    "train_loss": round(avg_tr, 4),
                    "val_loss": round(val_loss, 4),
                    "val_2k_loss": round(val_2k, 4),
                    "moe_min": round(moe_stats["moe_min_ratio"], 3),
                    "moe_max": round(moe_stats["moe_max_ratio"], 3),
                    "engram_gates": eg,
                }
            )
            run_loss = 0.0
            run_n = 0
            toks_since_log = 0
            t_last = now
            _save_resume(resume_path, cfg, model, opt, ema, step, total_steps, tokens_seen, stage_hist, rng)

        if hit_time_cap:
            print(
                f"[stage1 PAUSED CLEANLY] Reached {elapsed_min:.2f}m cap at step {step}/{total_steps} "
                f"({tokens_seen/1e6:.2f}M tok). Re-run with --resume to continue!",
                flush=True,
            )
            _update_history_file(hist_path, "stage1_pretrain", stage_hist)
            return False

    # Finalize Stage 1 with TailEMA
    ema.apply_to(model)
    post_val = eval_pretrain_loss(model, val_ids, batch_size, seq_len, device, iters=8)
    post_2k = _eval_long_pretrain(model, long_val_seqs, tok.pad_id, long_seq_len, device, iters=4)
    print(f"[stage1 DONE] Post-EMA val={post_val:.4f} | val_2k={post_2k:.4f} | tokens={tokens_seen/1e6:.2f}M", flush=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "stage": "stage1_pretrain",
            "tokens_seen": tokens_seen,
            "val_loss": post_val,
            "val_2k_loss": post_2k,
        },
        final_path,
    )
    _update_history_file(hist_path, "stage1_pretrain", stage_hist)
    print(f"[stage1] Saved {final_path}", flush=True)
    return True


def run_stage2_sft(
    stage_name: str,
    model: MicroAgentLM,
    cfg: ModelConfig,
    tok: ByteBPETokenizer,
    caches: Dict[str, str],
    ckpt_dir: str,
    tok_path: str,
    init_ckpt: str,
    sft_cache_key: str,
    total_steps: int,
    batch_size: int,
    grad_accum: int,
    long_prob: float,
    muon_lr: float,
    adam_lr: float,
    use_qat_int8: bool,
    decay_mode: bool,
    max_minutes: float,
    resume: bool,
    seed: int,
    device: torch.device,
) -> bool:
    """Stage 2a (Broad SFT) or Stage 2b (Dense SFT + Native 2K + STE INT8 QAT + TailEMA)."""
    sft_data = torch.load(caches[sft_cache_key], map_location="cpu", weights_only=False)
    l2k_data = torch.load(caches["long2k"], map_location="cpu", weights_only=False)
    sft_train = [(x, y) for x, y in sft_data["train"] if any(t != -100 for t in y)]
    sft_val = [(x, y) for x, y in sft_data["val"] if any(t != -100 for t in y)]
    l2k_train = [(x, y) for x, y in l2k_data["train_pairs"] if any(t != -100 for t in y)]
    l2k_val = [(x, y) for x, y in l2k_data["val_pairs"] if any(t != -100 for t in y)]

    resume_path = os.path.join(ckpt_dir, f"{stage_name}_resume.pt")
    final_path = os.path.join(ckpt_dir, f"{stage_name}_fp32.pt")
    hist_path = os.path.join(ckpt_dir, "train_v6_history.json")

    if use_qat_int8:
        set_qat_mode(model, True, bits=8)

    opt = HybridMuonAdamW(model, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=0.015)
    ema = TailEMA(decay=0.92)
    rng = random.Random(seed + (201 if stage_name == "stage2a" else 307))

    start_step = 0
    tokens_seen = 0
    stage_hist: List[Dict[str, Any]] = []
    if resume and os.path.isfile(resume_path):
        start_step, tokens_seen, stage_hist = _load_resume(resume_path, model, opt, ema, rng, device)
        print(
            f"[{stage_name}] Resumed from step {start_step}/{total_steps} ({tokens_seen/1e6:.2f}M tok)",
            flush=True,
        )
    else:
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(
            f"[{stage_name}] Loaded init weights from {init_ckpt} | train={len(sft_train):,} + 2K={len(l2k_train)} "
            f"| QAT_INT8={use_qat_int8} | steps={total_steps}",
            flush=True,
        )

    ema_start = int(total_steps * 0.60) if decay_mode else total_steps + 1
    bias_stop = int(total_steps * 0.85) if decay_mode else total_steps
    eval_every = max(20, min(40, total_steps // 10))

    t_run = time.perf_counter()
    t_last = t_run
    toks_since_log = 0
    run_loss = 0.0
    run_n = 0
    moe_stats = {"moe_min_ratio": 1.0, "moe_max_ratio": 1.0}

    model.train()
    for step in range(start_step + 1, total_steps + 1):
        if decay_mode:
            sc = wsd_lr_scale(step - 1, total_steps, warmup_ratio=0.04, decay_ratio=0.50, min_scale=0.05)
        else:
            sc = wsd_lr_scale(step - 1, total_steps, warmup_ratio=0.06, stable_only=True)
        opt.set_lr_scale(sc)
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_toks = 0
        valid_micros = 0
        # Mix native 2K SFT trajectories smoothly so 2K attention & copy head stay 100% razor sharp!
        is_long = rng.random() < long_prob
        if is_long:
            n_micro = max(1, (grad_accum + 1) // 2)
            for _ in range(n_micro):
                bx, by = build_padded_batch(l2k_train, 2, tok.pad_id, 2048, rng, device)
                if not (by != -100).any():
                    continue
                _, loss = model(bx, by)
                if torch.isfinite(loss):
                    (loss / n_micro).backward()
                    step_loss += loss.item()
                    valid_micros += 1
                step_toks += bx.numel()
        else:
            for _ in range(grad_accum):
                bx, by = build_padded_batch(sft_train, batch_size, tok.pad_id, 512, rng, device)
                if not (by != -100).any():
                    continue
                _, loss = model(bx, by)
                if torch.isfinite(loss):
                    (loss / grad_accum).backward()
                    step_loss += loss.item()
                    valid_micros += 1
                step_toks += bx.numel()

        if valid_micros > 0:
            step_loss /= valid_micros
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step <= bias_stop:
            moe_stats = model.update_moe_biases(gamma=0.005 if not decay_mode else 0.002)
        if step >= ema_start:
            ema.update(model)

        tokens_seen += step_toks
        toks_since_log += step_toks
        run_loss += step_loss
        run_n += 1

        elapsed_min = (time.perf_counter() - t_run) / 60.0
        hit_time_cap = max_minutes > 0 and elapsed_min >= max_minutes and step < total_steps

        if step == 1 or step % eval_every == 0 or step == total_steps or hit_time_cap:
            now = time.perf_counter()
            tps = toks_since_log / max(1e-3, now - t_last)
            avg_tr = run_loss / max(1, run_n)
            val_loss = eval_sft_loss(model, sft_val, batch_size, tok.pad_id, 512, device, iters=8)
            val_2k = eval_sft_loss(model, l2k_val, 2, tok.pad_id, 2048, device, iters=4)
            eg = [round(g, 3) for g in model.engram_gate_means()]
            print(
                f"[{stage_name}] step {step:4d}/{total_steps} | tok={tokens_seen/1e6:.2f}M | lr={sc:.3f} | "
                f"tr={avg_tr:.4f} val={val_loss:.4f} val2k={val_2k:.4f} | "
                f"moe=[{moe_stats['moe_min_ratio']:.2f}..{moe_stats['moe_max_ratio']:.2f}] eg={eg} | "
                f"{tps:,.0f} tok/s | {now-t_run:.0f}s",
                flush=True,
            )
            stage_hist.append(
                {
                    "step": step,
                    "tokens_m": round(tokens_seen / 1e6, 3),
                    "lr_scale": round(sc, 4),
                    "train_loss": round(avg_tr, 4),
                    "val_loss": round(val_loss, 4),
                    "val_2k_loss": round(val_2k, 4),
                    "moe_min": round(moe_stats["moe_min_ratio"], 3),
                    "moe_max": round(moe_stats["moe_max_ratio"], 3),
                    "engram_gates": eg,
                }
            )
            run_loss = 0.0
            run_n = 0
            toks_since_log = 0
            t_last = now
            _save_resume(resume_path, cfg, model, opt, ema, step, total_steps, tokens_seen, stage_hist, rng)

        if hit_time_cap:
            print(
                f"[{stage_name} PAUSED CLEANLY] Reached {elapsed_min:.2f}m cap at step {step}/{total_steps}. "
                f"Re-run with --resume to continue!",
                flush=True,
            )
            _update_history_file(hist_path, stage_name, stage_hist)
            return False

    if decay_mode:
        ema.apply_to(model)
    post_val = eval_sft_loss(model, sft_val, batch_size, tok.pad_id, 512, device, iters=10)
    post_2k = eval_sft_loss(model, l2k_val, 2, tok.pad_id, 2048, device, iters=5)
    print(f"[{stage_name} DONE] Final val={post_val:.4f} | val_2k={post_2k:.4f}", flush=True)

    torch.save(
        {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "stage": stage_name,
            "tokens_seen": tokens_seen,
            "val_loss": post_val,
            "val_2k_loss": post_2k,
        },
        final_path,
    )
    _update_history_file(hist_path, stage_name, stage_hist)
    print(f"[{stage_name}] Saved {final_path}", flush=True)

    if use_qat_int8:
        i8_pt = os.path.join(ckpt_dir, "stage2b_sft_qat_int8.pt")
        save_int8_checkpoint(model, i8_pt, extra={"stage": stage_name})
        out_magent = os.path.join(ckpt_dir, "micro_agent_v6_pro_sft_i8.magent")
        export_model(final_path, tok_path, out_magent, quant="i8")
        print(f"[{stage_name}] Exported INT8 MAGENT03 -> {out_magent}", flush=True)

    return True


def _update_history_file(path: str, key: str, entries: List[Dict[str, Any]]) -> None:
    data = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    data[key] = entries
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MicroAgent v6-Pro (INT8-Only, Resumable)")
    parser.add_argument("--stage", type=str, required=True, choices=["prep", "1", "2a", "2b", "2c"])
    parser.add_argument("--tokenizer", type=str, default="checkpoints/v6_pro/tokenizer_v6_pro.json")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/v6_pro")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--total-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--long-seq-len", type=int, default=1536)
    parser.add_argument("--long-prob", type=float, default=0.20)
    parser.add_argument("--muon-lr", type=float, default=0.024)
    parser.add_argument("--adam-lr", type=float, default=3.2e-3)
    parser.add_argument("--max-minutes", type=float, default=7.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cpu")
    tok = ByteBPETokenizer.load(args.tokenizer)
    caches = ensure_v6_caches(tok, args.cache_dir, seed=args.seed)
    caches["sft_polish"] = os.path.join(args.cache_dir, f"v6_pro_sft_polish_tok{tok.vocab_size}.pt")
    if args.stage == "prep":
        print("[prep] All v6-Pro token caches ready!", flush=True)
        return

    cfg = replace(PRESETS["cpu-micro-v6-pro"], vocab_size=tok.vocab_size)
    model = MicroAgentLM(cfg).to(device)
    model.set_engram_canon_map(tok.build_engram_canon_map())

    if args.stage == "1":
        run_stage1_pretrain(
            model=model,
            cfg=cfg,
            tok=tok,
            caches=caches,
            ckpt_dir=args.ckpt_dir,
            total_steps=args.total_steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            grad_accum=args.grad_accum,
            long_seq_len=args.long_seq_len,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            max_minutes=args.max_minutes,
            resume=args.resume,
            seed=args.seed,
            device=device,
        )
    elif args.stage == "2a":
        init = args.init_ckpt or os.path.join(args.ckpt_dir, "stage1_pretrain.pt")
        run_stage2_sft(
            stage_name="stage2a",
            model=model,
            cfg=cfg,
            tok=tok,
            caches=caches,
            ckpt_dir=args.ckpt_dir,
            tok_path=args.tokenizer,
            init_ckpt=init,
            sft_cache_key="sft_broad",
            total_steps=args.total_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            long_prob=args.long_prob,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            use_qat_int8=False,
            decay_mode=False,
            max_minutes=args.max_minutes,
            resume=args.resume,
            seed=args.seed,
            device=device,
        )
    elif args.stage == "2b":
        init = args.init_ckpt or os.path.join(args.ckpt_dir, "stage2a_fp32.pt")
        run_stage2_sft(
            stage_name="stage2b",
            model=model,
            cfg=cfg,
            tok=tok,
            caches=caches,
            ckpt_dir=args.ckpt_dir,
            tok_path=args.tokenizer,
            init_ckpt=init,
            sft_cache_key="sft_dense",
            total_steps=args.total_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            long_prob=args.long_prob,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            use_qat_int8=True,
            decay_mode=True,
            max_minutes=args.max_minutes,
            resume=args.resume,
            seed=args.seed,
            device=device,
        )
    elif args.stage == "2c":
        init = args.init_ckpt or os.path.join(args.ckpt_dir, "stage2b_fp32.pt")
        run_stage2_sft(
            stage_name="stage2c",
            model=model,
            cfg=cfg,
            tok=tok,
            caches=caches,
            ckpt_dir=args.ckpt_dir,
            tok_path=args.tokenizer,
            init_ckpt=init,
            sft_cache_key="sft_polish",
            total_steps=args.total_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            long_prob=args.long_prob,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            use_qat_int8=True,
            decay_mode=True,
            max_minutes=args.max_minutes,
            resume=args.resume,
            seed=args.seed + 77,
            device=device,
        )


if __name__ == "__main__":
    main()
