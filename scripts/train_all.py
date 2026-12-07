#!/usr/bin/env python3
"""3-Stage Training Pipeline: Stage 1 Pretrain -> Stage 2 Compositional Agent SFT -> Stage 3 Verifier RFT + INT8 QAT."""

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.config import get_model_preset
from microagent.data.agent_gen import (
    AgentTask,
    encode_sft_trajectory,
    generate_dataset,
    verify_task_result,
)
from microagent.data.pretrain_data import load_pretrain_corpus
from microagent.model import MicroAgentLM
from microagent.optim import HybridMuonAdamW
from microagent.quantize import save_int8_checkpoint, set_qat_mode
from microagent.runtime import AgentRuntime, DEFAULT_SYSTEM_PROMPT
from microagent.tokenizer import ByteBPETokenizer
from microagent.tools import build_default_tools


def wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_ratio: float = 0.08,
    decay_ratio: float = 0.22,
    min_scale: float = 0.05,
    stable_only: bool = False,
) -> float:
    """Warmup-Stable-Decay (WSD) with 1 - sqrt(t) decay (Wen et al. 2024; IMU-1 Jan 2026)."""
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return (step + 1) / warmup
    if stable_only:
        return 1.0
    decay_start = int(total_steps * (1.0 - decay_ratio))
    if step < decay_start:
        return 1.0
    p = (step - decay_start) / max(1, total_steps - decay_start)
    return min_scale + (1.0 - min_scale) * (1.0 - math.sqrt(min(1.0, p)))


class TailEMA:
    """Lightweight post-decay Exponential Moving Average of model weights (IMU-1 +1.4% boost)."""

    def __init__(self, decay: float = 0.92):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                continue
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module) -> None:
        if not self.shadow:
            return
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v)


def build_padded_batch(
    pairs: List[Tuple[List[int], List[int]]],
    batch_size: int,
    pad_id: int,
    max_seq_len: int,
    rng: random.Random,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chosen = [rng.choice(pairs) for _ in range(batch_size)]
    seq_len = min(max_seq_len, max(len(x) for x, _ in chosen))
    seq_len = min(max_seq_len, ((seq_len + 7) // 8) * 8)

    bx = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    by = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(chosen):
        n = min(len(x), seq_len)
        bx[i, :n] = torch.tensor(x[:n], dtype=torch.long)
        by[i, :n] = torch.tensor(y[:n], dtype=torch.long)
    return bx.to(device), by.to(device)


@torch.no_grad()
def eval_pretrain_loss(
    model: MicroAgentLM,
    val_tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    iters: int = 8,
) -> float:
    model.eval()
    losses = []
    max_start = len(val_tokens) - seq_len - 1
    for _ in range(iters):
        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([val_tokens[i : i + seq_len] for i in ix]).to(device)
        y = torch.stack([val_tokens[i + 1 : i + seq_len + 1] for i in ix]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def eval_sft_loss(
    model: MicroAgentLM,
    val_pairs: List[Tuple[List[int], List[int]]],
    batch_size: int,
    pad_id: int,
    max_seq_len: int,
    device: torch.device,
    iters: int = 12,
) -> float:
    model.eval()
    rng = random.Random(999)
    losses = []
    for _ in range(iters):
        x, y = build_padded_batch(val_pairs, batch_size, pad_id, max_seq_len, rng, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run_rft_rollouts(
    model: MicroAgentLM,
    tokenizer: ByteBPETokenizer,
    rft_tasks: List[AgentTask],
    device: torch.device,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Run Stage-2 model live against REAL sandboxed tools and collect verified winners + failure repairs."""
    model.eval()
    winners: List[str] = []
    repairs: List[str] = []
    by_cat: Dict[str, Dict[str, int]] = {}
    ans_ok_total = 0
    route_ok_total = 0

    for task in rft_tasks:
        cat_stat = by_cat.setdefault(task.category, {"total": 0, "pass": 0, "route": 0})
        cat_stat["total"] += 1

        with tempfile.TemporaryDirectory() as tmp:
            for rel, content in task.files.items():
                full = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8") as f:
                    f.write(content)
            tools = build_default_tools(tmp, initial_memory=task.initial_memory)
            rt = AgentRuntime(model, tokenizer, tools, max_tool_calls=4, constrained=True, device=device)
            res = rt.run(task.prompt, temperature=0.0)
            mem_snap = dict(tools.tools["memory"].data)
            ans_ok, route_ok = verify_task_result(task, res.answer, res.steps, mem_snap)

        if route_ok:
            route_ok_total += 1
            cat_stat["route"] += 1
        if ans_ok and route_ok:
            ans_ok_total += 1
            cat_stat["pass"] += 1
            full_traj = f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}{res.raw_trace}"
            winners.append(full_traj)
        else:
            if task.gold_trajectory:
                repairs.append(task.gold_trajectory)

    summary = {
        "rft_rollout_total": len(rft_tasks),
        "rft_verified_winners": len(winners),
        "rft_targeted_repairs": len(repairs),
        "rft_pre_pass_rate": round(ans_ok_total / max(1, len(rft_tasks)), 4),
        "rft_pre_route_rate": round(route_ok_total / max(1, len(rft_tasks)), 4),
        "by_category": by_cat,
    }
    model.train()
    return winners, repairs, summary


def load_or_gen_sft_pairs(
    tok: ByteBPETokenizer, cache_dir: str, seq2: int, seed: int, sft_json: str = ""
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]]]:
    os.makedirs(cache_dir, exist_ok=True)
    sft_cache = sft_json if sft_json else os.path.join(cache_dir, "sft_train_v3_10k.json")
    stem = os.path.splitext(os.path.basename(sft_cache))[0]
    enc_cache = os.path.join(cache_dir, f"{stem}_tok{tok.vocab_size}_seq{seq2}.pt")
    if os.path.isfile(enc_cache):
        encoded_pairs = torch.load(enc_cache, map_location="cpu", weights_only=False)
    else:
        if os.path.isfile(sft_cache):
            with open(sft_cache, "r", encoding="utf-8") as f:
                raw_trajs = json.load(f)
        else:
            print("[stage2] Generating 10,000 open-vocabulary real-tool v3 trajectories...", flush=True)
            train_tasks = generate_dataset(split="train")
            raw_trajs = [t.gold_trajectory for t in train_tasks if t.gold_trajectory]
            with open(sft_cache, "w", encoding="utf-8") as f:
                json.dump(raw_trajs, f)
        print(f"[sft] Tokenizing {len(raw_trajs):,} trajectories (vocab={tok.vocab_size}, seq={seq2})...", flush=True)
        encoded_pairs = [encode_sft_trajectory(tok, tr, max_seq_len=seq2) for tr in raw_trajs]
        torch.save(encoded_pairs, enc_cache)

    rng = random.Random(seed + 7)
    idx_order = list(range(len(encoded_pairs)))
    rng.shuffle(idx_order)
    shuffled = [encoded_pairs[i] for i in idx_order]
    n_val = max(200, min(500, len(shuffled) // 30))
    return shuffled[n_val:], shuffled[:n_val]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MicroAgentLM across curriculum stages")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu-micro-v3",
        choices=["cpu-micro", "cpu-micro-v3", "cpu-micro-v4", "cpu-micro-v5-en", "gpu-small", "gpu-medium"],
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "1", "1a", "1b", "2", "2a", "2b", "2c", "3", "3q4"],
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/v3")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--pretrain-corpus", type=str, default="", help="Optional custom pretrain text file (e.g. data_cache/v4_pretrain_corpus.txt)")
    parser.add_argument("--sft-json", type=str, default="", help="Optional custom SFT JSON file (e.g. data_cache/v4_sft_omni.json)")
    parser.add_argument("--init-ckpt", type=str, default="", help="Optional explicit checkpoint to initialize stage weights from")
    parser.add_argument("--three-phase-sft", action="store_true", help="Make stage 2b a middle stable continuation before stage 2c decay+EMA")
    parser.add_argument("--pretrain-steps", type=int, default=550)
    parser.add_argument("--sft-steps", type=int, default=550)
    parser.add_argument("--rft-steps", type=int, default=320)
    parser.add_argument("--q4-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--pretrain-seq-len", type=int, default=160)
    parser.add_argument("--sft-seq-len", type=int, default=288)
    parser.add_argument("--rft-rollout-limit", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    use_amp = device.type == "cuda"

    if not os.path.isfile(args.tokenizer):
        print(f"Tokenizer not found at {args.tokenizer}. Run scripts/train_tokenizer.py first.", flush=True)
        sys.exit(1)

    tok = ByteBPETokenizer.load(args.tokenizer)
    cfg = get_model_preset(args.preset)
    cfg.vocab_size = tok.vocab_size
    model = MicroAgentLM(cfg).to(device)
    pstats = model.count_parameters()

    hist_path = os.path.join(args.ckpt_dir, "train_history.json")
    if os.path.isfile(hist_path) and args.stage not in ("1", "1a"):
        with open(hist_path, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = {
            "config": cfg.to_dict(),
            "param_stats": pstats,
            "device": str(device),
            "stage1_pretrain": [],
            "stage2_sft": [],
            "stage3_rft_qat": [],
            "stage3_q4_qat": [],
            "rft_rollout_summary": {},
            "timings_sec": {},
        }

    print(
        f"[init] stage={args.stage} | preset={cfg.name} | device={device} | "
        f"unique={pstats['unique_params']:,} ({pstats['unique_params']/1e6:.2f}M) | "
        f"effective={pstats['effective_params']:,} ({pstats['effective_params']/1e6:.2f}M) | "
        f"layers={pstats['unique_layers']} -> {pstats['effective_layers']}",
        flush=True,
    )

    stage1a_path = os.path.join(args.ckpt_dir, "stage1a_pretrain_stable.pt")
    stage1_path = os.path.join(args.ckpt_dir, "stage1_pretrain.pt")
    stage2a_path = os.path.join(args.ckpt_dir, "stage2a_sft_stable.pt")
    stage2b_path = os.path.join(args.ckpt_dir, "stage2b_sft_mid.pt")
    stage2_path = os.path.join(args.ckpt_dir, "stage2_sft.pt")
    fp32_path = os.path.join(args.ckpt_dir, "stage3_fp32.pt")
    seq2 = min(args.sft_seq_len, cfg.max_seq_len)

    # =========================================================================
    # STAGE 1 / 1a / 1b: BASE PRETRAINING (NorMuon + PolarExpress + WSD + EMA)
    # =========================================================================
    if args.stage in ("all", "1", "1a", "1b"):
        is_1a = args.stage == "1a"
        is_1b = args.stage == "1b"
        lbl1 = "stage1a" if is_1a else ("stage1b" if is_1b else "stage1")
        if is_1b:
            ckpt1a = torch.load(stage1a_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt1a["state_dict"])
            print(f"[stage1b] Loaded Stage-1a stable checkpoint from {stage1a_path}", flush=True)
        else:
            history["stage1_pretrain"] = []

        print(f"\n=== STAGE {lbl1.upper()}: Pretraining (NorMuon + PolarExpress + WSD + EMA) ===", flush=True)
        t1 = time.perf_counter()
        corpus_tag = os.path.splitext(os.path.basename(args.pretrain_corpus))[0] if args.pretrain_corpus else "pretrain_v3"
        token_cache_path = os.path.join(args.cache_dir, f"{corpus_tag}_ids_{tok.vocab_size}.pt")
        if os.path.isfile(token_cache_path):
            all_ids = torch.load(token_cache_path, map_location="cpu", weights_only=True)
        else:
            if args.pretrain_corpus and os.path.isfile(args.pretrain_corpus):
                with open(args.pretrain_corpus, "r", encoding="utf-8") as f:
                    raw_text = f.read()
            else:
                raw_text = load_pretrain_corpus(args.cache_dir)
            print(f"[{lbl1}] Tokenizing {len(raw_text)/1e6:.2f} MB pretraining corpus (vocab={tok.vocab_size})...", flush=True)
            all_ids = torch.tensor(tok.encode(raw_text, allow_special=False), dtype=torch.long)
            torch.save(all_ids, token_cache_path)

        split_idx = int(0.95 * len(all_ids))
        train_ids = all_ids[:split_idx]
        val_ids = all_ids[split_idx:]
        print(f"[{lbl1}] Pretrain tokens: train={len(train_ids):,} | val={len(val_ids):,}", flush=True)

        opt1 = HybridMuonAdamW(
            model,
            muon_lr=0.020 if is_1b else 0.025,
            adam_lr=2.4e-3 if is_1b else 3e-3,
            weight_decay=0.015,
        )
        ema1 = TailEMA(decay=0.92)
        print(f"[{lbl1}] Optimizer split -> NorMuon: {opt1.param_counts[0]:,} | CautiousAdamW: {opt1.param_counts[1]:,}", flush=True)

        seq1 = min(args.pretrain_seq_len, cfg.max_seq_len - 1)
        max_start = len(train_ids) - seq1 - 1
        eval_every_1 = max(25, args.pretrain_steps // 8)
        ema_start_1 = int(args.pretrain_steps * 0.78) if not is_1a else args.pretrain_steps + 1

        if is_1b:
            torch.manual_seed(args.seed + 101)
        model.train()
        running_loss = 0.0
        for step in range(1, args.pretrain_steps + 1):
            if is_1a:
                sc = wsd_lr_scale(step - 1, args.pretrain_steps, warmup_ratio=0.08, stable_only=True)
            elif is_1b:
                sc = wsd_lr_scale(step - 1, args.pretrain_steps, warmup_ratio=0.02, decay_ratio=0.45, min_scale=0.04)
            else:
                sc = wsd_lr_scale(step - 1, args.pretrain_steps)
            opt1.set_lr_scale(sc)
            ix = torch.randint(0, max_start, (args.batch_size,))
            x = torch.stack([train_ids[i : i + seq1] for i in ix]).to(device)
            y = torch.stack([train_ids[i + 1 : i + seq1 + 1] for i in ix]).to(device)

            opt1.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            if step >= ema_start_1:
                ema1.update(model)
            running_loss += loss.item()

            if step == 1 or step % eval_every_1 == 0 or step == args.pretrain_steps:
                val_loss = eval_pretrain_loss(model, val_ids, args.batch_size, seq1, device, iters=8)
                denom = 1 if step == 1 else (step % eval_every_1 or eval_every_1)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t1
                print(
                    f"[{lbl1}] step {step:4d}/{args.pretrain_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage1_pretrain"].append(
                    {"phase": lbl1, "step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        if not is_1a:
            ema1.apply_to(model)
            ema_val = eval_pretrain_loss(model, val_ids, args.batch_size, seq1, device, iters=8)
            print(f"[{lbl1}] Post-EMA val_loss={ema_val:.4f}", flush=True)
        history["timings_sec"][lbl1] = round(time.perf_counter() - t1, 1)
        out_1 = stage1a_path if is_1a else stage1_path
        torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": lbl1}, out_1)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"[{lbl1}] Saved {out_1}", flush=True)

    # =========================================================================
    # STAGE 2 / 2a / 2b / 2c: OMNI AGENT SFT (WSD + Tail EMA)
    # =========================================================================
    if args.stage in ("all", "2", "2a", "2b", "2c"):
        if args.init_ckpt:
            ckpt_init = torch.load(args.init_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt_init["state_dict"])
            print(f"[stage{args.stage}] Loaded explicit init checkpoint from {args.init_ckpt}", flush=True)
        elif args.stage in ("2", "2a"):
            ckpt1 = torch.load(stage1_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt1["state_dict"])
            print(f"[stage{args.stage}] Loaded Stage-1 checkpoint from {stage1_path}", flush=True)
            history["stage2_sft"] = []
        elif args.stage == "2b":
            ckpt2a = torch.load(stage2a_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt2a["state_dict"])
            print(f"[stage2b] Loaded Stage-2a checkpoint from {stage2a_path}", flush=True)
        elif args.stage == "2c":
            ckpt2b = torch.load(stage2b_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt2b["state_dict"])
            print(f"[stage2c] Loaded Stage-2b checkpoint from {stage2b_path}", flush=True)

        is_stable_phase = args.stage == "2a" or (args.stage == "2b" and args.three_phase_sft)
        is_mid_phase = args.stage == "2b" and args.three_phase_sft
        is_decay_phase = args.stage == "2c" or (args.stage == "2b" and not args.three_phase_sft)
        phase_lbl = "stage2a-stable" if args.stage == "2a" else ("stage2b-mid" if is_mid_phase else ("stage2c-decay" if args.stage == "2c" else ("stage2b-decay" if args.stage == "2b" else "stage2")))
        print(f"\n=== STAGE {phase_lbl.upper()}: Omni Agent SFT (NorMuon + WSD + EMA) ===", flush=True)
        t2 = time.perf_counter()
        sft_train, sft_val = load_or_gen_sft_pairs(tok, args.cache_dir, seq2, args.seed, sft_json=args.sft_json)
        avg_toks = sum(len(x) for x, _ in sft_train) / len(sft_train)
        print(f"[{phase_lbl}] Trajectories: train={len(sft_train):,} | val={len(sft_val):,} | avg_len={avg_toks:.1f} tok", flush=True)

        opt2 = HybridMuonAdamW(
            model,
            muon_lr=0.016 if is_decay_phase else (0.020 if is_mid_phase else 0.022),
            adam_lr=1.6e-3 if is_decay_phase else (2.0e-3 if is_mid_phase else 2.2e-3),
            weight_decay=0.015,
        )
        ema2 = TailEMA(decay=0.92)
        eval_every_2 = max(25, args.sft_steps // 8)
        ema_start_2 = int(args.sft_steps * 0.72) if not is_stable_phase else args.sft_steps + 1
        seed_off = 13 if args.stage in ("2", "2a") else (53 if args.stage == "2b" else 97)
        rng_sft = random.Random(args.seed + seed_off)
        running_loss = 0.0
        model.train()

        for step in range(1, args.sft_steps + 1):
            if args.stage == "2a":
                sc = wsd_lr_scale(step - 1, args.sft_steps, warmup_ratio=0.08, stable_only=True)
            elif is_mid_phase:
                sc = wsd_lr_scale(step - 1, args.sft_steps, warmup_ratio=0.02, stable_only=True)
            elif is_decay_phase:
                sc = wsd_lr_scale(step - 1, args.sft_steps, warmup_ratio=0.02, decay_ratio=0.55, min_scale=0.04)
            else:
                sc = wsd_lr_scale(step - 1, args.sft_steps, warmup_ratio=0.08, decay_ratio=0.25, min_scale=0.05)
            opt2.set_lr_scale(sc)
            x, y = build_padded_batch(sft_train, args.batch_size, tok.pad_id, seq2, rng_sft, device)
            opt2.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            if step >= ema_start_2:
                ema2.update(model)
            running_loss += loss.item()

            if step == 1 or step % eval_every_2 == 0 or step == args.sft_steps:
                val_loss = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=12)
                denom = 1 if step == 1 else (step % eval_every_2 or eval_every_2)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t2
                print(
                    f"[{phase_lbl}] step {step:4d}/{args.sft_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage2_sft"].append(
                    {"phase": phase_lbl, "step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        if not is_stable_phase:
            ema2.apply_to(model)
            ema_val = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=12)
            print(f"[{phase_lbl}] Post-EMA val_loss={ema_val:.4f}", flush=True)

        history["timings_sec"][phase_lbl] = round(time.perf_counter() - t2, 1)
        out_p = stage2a_path if args.stage == "2a" else (stage2b_path if is_mid_phase else stage2_path)
        torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": phase_lbl}, out_p)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"[{phase_lbl}] Saved {out_p}", flush=True)

    # =========================================================================
    # STAGE 3: LIVE VERIFIER-GUIDED RFT + STE INT8 QAT + TAIL EMA
    # =========================================================================
    if args.stage in ("all", "3"):
        if args.stage == "3":
            ckpt2 = torch.load(stage2_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt2["state_dict"])
            print(f"[stage3] Loaded Stage-2 checkpoint from {stage2_path}", flush=True)

        print("\n=== STAGE 3: Verifier-Guided RFT + STE INT8 QAT + Tail EMA ===", flush=True)
        history["stage3_rft_qat"] = []
        t3 = time.perf_counter()
        sft_train, sft_val = load_or_gen_sft_pairs(tok, args.cache_dir, seq2, args.seed, sft_json=args.sft_json)
        rft_tasks = generate_dataset(split="rft")[: args.rft_rollout_limit]

        print(f"[stage3] Rolling out Stage-2 agent live on {len(rft_tasks)} unseen RFT tasks...", flush=True)
        winners, repairs, rft_summary = run_rft_rollouts(model, tok, rft_tasks, device)
        history["rft_rollout_summary"] = rft_summary
        print(
            f"[stage3] Live RFT rollout -> pass={rft_summary['rft_pre_pass_rate']*100:.1f}% "
            f"({rft_summary['rft_verified_winners']}/{rft_summary['rft_rollout_total']}) | "
            f"route={rft_summary['rft_pre_route_rate']*100:.1f}% | "
            f"targeted repairs={rft_summary['rft_targeted_repairs']}",
            flush=True,
        )

        rng_rft = random.Random(args.seed + 29)
        rft_pool_pairs: List[Tuple[List[int], List[int]]] = []
        for w in winners:
            rft_pool_pairs.append(encode_sft_trajectory(tok, w, max_seq_len=seq2))
        for r in repairs:
            pair = encode_sft_trajectory(tok, r, max_seq_len=seq2)
            # 2x targeted reinforcement on actual live failure modes!
            rft_pool_pairs.append(pair)
            rft_pool_pairs.append(pair)
        replay_count = min(len(sft_train), max(6000 if args.sft_json else 2400, len(rft_pool_pairs) * 16))
        rft_pool_pairs.extend(rng_rft.sample(sft_train, replay_count))
        print(f"[stage3] RFT+Replay pool size: {len(rft_pool_pairs)} | Enabling STE INT8 QAT...", flush=True)

        set_qat_mode(model, True, bits=8)
        opt3 = HybridMuonAdamW(model, muon_lr=0.008, adam_lr=8e-4, weight_decay=0.015)
        ema3 = TailEMA(decay=0.92)
        eval_every_3 = max(25, args.rft_steps // 6)
        ema_start_3 = int(args.rft_steps * 0.72)
        running_loss = 0.0
        model.train()

        for step in range(1, args.rft_steps + 1):
            opt3.set_lr_scale(wsd_lr_scale(step - 1, args.rft_steps, warmup_ratio=0.10, decay_ratio=0.30, min_scale=0.04))
            x, y = build_padded_batch(rft_pool_pairs, args.batch_size, tok.pad_id, seq2, rng_rft, device)
            opt3.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt3.step()
            if step >= ema_start_3:
                ema3.update(model)
            running_loss += loss.item()

            if step == 1 or step % eval_every_3 == 0 or step == args.rft_steps:
                val_loss = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=12)
                denom = 1 if step == 1 else (step % eval_every_3 or eval_every_3)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t3
                print(
                    f"[stage3-i8qat] step {step:4d}/{args.rft_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage3_rft_qat"].append(
                    {"step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        ema3.apply_to(model)
        ema_val = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=12)
        print(f"[stage3-i8qat] Post-EMA INT8-QAT val_loss={ema_val:.4f}", flush=True)

        history["timings_sec"]["stage3_rft_qat"] = round(time.perf_counter() - t3, 1)
        set_qat_mode(model, False)
        torch.save(
            {"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": "stage3_rft_i8qat"},
            fp32_path,
        )
        fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
        int8_path = os.path.join(args.ckpt_dir, "micro_agent_int8.pt")
        int8_mb = save_int8_checkpoint(model, int8_path, extra={"stage": "stage3_rft_i8qat"})
        history["checkpoint_sizes_mb"] = {
            "fp32": round(fp32_mb, 3),
            "int8_packed": round(int8_mb, 3),
            "compression_ratio": round(fp32_mb / max(1e-6, int8_mb), 2),
        }
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"[stage3] Saved FP32 ({fp32_mb:.2f} MB) & Packed INT8 ({int8_mb:.2f} MB) in {args.ckpt_dir}", flush=True)

    # =========================================================================
    # STAGE 3q4: NATIVE GROUP-32 INT4 (Q4_0) QAT SPECIALIZATION + TAIL EMA
    # =========================================================================
    if args.stage in ("all", "3q4"):
        ckpt3 = torch.load(fp32_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt3["state_dict"])
        print(f"\n=== STAGE 3q4: Native Group-32 INT4 (Q4_0) QAT Specialization ({args.q4_steps} steps) ===", flush=True)
        history["stage3_q4_qat"] = []
        t4 = time.perf_counter()
        sft_train, sft_val = load_or_gen_sft_pairs(tok, args.cache_dir, seq2, args.seed, sft_json=args.sft_json)
        set_qat_mode(model, True, bits=4)

        opt4 = HybridMuonAdamW(model, muon_lr=0.005, adam_lr=5e-4, weight_decay=0.01)
        ema4 = TailEMA(decay=0.92)
        eval_every_4 = max(25, args.q4_steps // 5)
        ema_start_4 = int(args.q4_steps * 0.70)
        rng_q4 = random.Random(args.seed + 71)
        running_loss = 0.0
        model.train()

        for step in range(1, args.q4_steps + 1):
            opt4.set_lr_scale(wsd_lr_scale(step - 1, args.q4_steps, warmup_ratio=0.10, decay_ratio=0.35, min_scale=0.04))
            x, y = build_padded_batch(sft_train, args.batch_size, tok.pad_id, seq2, rng_q4, device)
            opt4.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt4.step()
            if step >= ema_start_4:
                ema4.update(model)
            running_loss += loss.item()

            if step == 1 or step % eval_every_4 == 0 or step == args.q4_steps:
                val_loss = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=12)
                denom = 1 if step == 1 else (step % eval_every_4 or eval_every_4)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t4
                print(
                    f"[stage3-q4qat] step {step:4d}/{args.q4_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage3_q4_qat"].append(
                    {"step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        ema4.apply_to(model)
        ema_val = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=12)
        print(f"[stage3-q4qat] Post-EMA Q4_0-QAT val_loss={ema_val:.4f}", flush=True)
        history["timings_sec"]["stage3_q4_qat"] = round(time.perf_counter() - t4, 1)
        set_qat_mode(model, False)
        q4_fp32_path = os.path.join(args.ckpt_dir, "stage3_q4_fp32.pt")
        torch.save(
            {"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": "stage3_q4_qat"},
            q4_fp32_path,
        )
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"[stage3-q4qat] Saved {q4_fp32_path}", flush=True)


if __name__ == "__main__":
    main()
