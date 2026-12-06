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


def cosine_warmup_scale(step: int, total_steps: int, warmup_ratio: float = 0.08, min_scale: float = 0.08) -> float:
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * min(1.0, progress)))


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
    iters: int = 6,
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
    iters: int = 8,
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
    tok: ByteBPETokenizer, cache_dir: str, seq2: int, seed: int
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]]]:
    os.makedirs(cache_dir, exist_ok=True)
    sft_cache = os.path.join(cache_dir, "sft_train_openvocab.json")
    if os.path.isfile(sft_cache):
        with open(sft_cache, "r", encoding="utf-8") as f:
            raw_trajs = json.load(f)
    else:
        print("[stage2] Generating 2,600 open-vocabulary real-tool trajectories...", flush=True)
        train_tasks = generate_dataset(split="train")
        raw_trajs = [t.gold_trajectory for t in train_tasks if t.gold_trajectory]
        with open(sft_cache, "w", encoding="utf-8") as f:
            json.dump(raw_trajs, f)

    encoded_pairs = [encode_sft_trajectory(tok, tr, max_seq_len=seq2) for tr in raw_trajs]
    rng = random.Random(seed + 7)
    rng.shuffle(encoded_pairs)
    n_val = max(64, len(encoded_pairs) // 10)
    return encoded_pairs[n_val:], encoded_pairs[:n_val]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MicroAgentLM across 3 curriculum stages")
    parser.add_argument("--preset", type=str, default="cpu-micro", choices=["cpu-micro", "gpu-small", "gpu-medium"])
    parser.add_argument("--stage", type=str, default="all", choices=["all", "1", "2", "3"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--pretrain-steps", type=int, default=350)
    parser.add_argument("--sft-steps", type=int, default=650)
    parser.add_argument("--rft-steps", type=int, default=260)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--pretrain-seq-len", type=int, default=128)
    parser.add_argument("--sft-seq-len", type=int, default=320)
    parser.add_argument("--rft-rollout-limit", type=int, default=80)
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
    if os.path.isfile(hist_path) and args.stage != "1":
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

    stage1_path = os.path.join(args.ckpt_dir, "stage1_pretrain.pt")
    stage2_path = os.path.join(args.ckpt_dir, "stage2_sft.pt")
    seq2 = min(args.sft_seq_len, cfg.max_seq_len)

    # =========================================================================
    # STAGE 1: MINI PRETRAINING + INDUCTION-HEAD COPY WARMUP
    # =========================================================================
    if args.stage in ("all", "1"):
        print("\n=== STAGE 1: Mini Pretraining + Induction-Head Copy Warmup (Muon + AdamW) ===", flush=True)
        history["stage1_pretrain"] = []
        t1 = time.perf_counter()
        raw_text = load_pretrain_corpus(args.cache_dir)
        token_cache_path = os.path.join(args.cache_dir, f"pretrain_ids_v2_{tok.vocab_size}.pt")
        if os.path.isfile(token_cache_path):
            all_ids = torch.load(token_cache_path, map_location="cpu", weights_only=True)
        else:
            print("[stage1] Tokenizing pretraining + induction-copy corpus...", flush=True)
            all_ids = torch.tensor(tok.encode(raw_text, allow_special=False), dtype=torch.long)
            torch.save(all_ids, token_cache_path)

        split_idx = int(0.92 * len(all_ids))
        train_ids = all_ids[:split_idx]
        val_ids = all_ids[split_idx:]
        print(f"[stage1] Pretrain tokens: train={len(train_ids):,} | val={len(val_ids):,}", flush=True)

        opt1 = HybridMuonAdamW(model, muon_lr=0.025, adam_lr=3e-3, weight_decay=0.01)
        print(f"[stage1] Optimizer split -> Muon: {opt1.param_counts[0]:,} | AdamW: {opt1.param_counts[1]:,}", flush=True)

        seq1 = min(args.pretrain_seq_len, cfg.max_seq_len - 1)
        max_start = len(train_ids) - seq1 - 1
        eval_every_1 = max(25, args.pretrain_steps // 7)

        model.train()
        running_loss = 0.0
        for step in range(1, args.pretrain_steps + 1):
            opt1.set_lr_scale(cosine_warmup_scale(step - 1, args.pretrain_steps))
            ix = torch.randint(0, max_start, (args.batch_size,))
            x = torch.stack([train_ids[i : i + seq1] for i in ix]).to(device)
            y = torch.stack([train_ids[i + 1 : i + seq1 + 1] for i in ix]).to(device)

            opt1.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            running_loss += loss.item()

            if step == 1 or step % eval_every_1 == 0 or step == args.pretrain_steps:
                val_loss = eval_pretrain_loss(model, val_ids, args.batch_size, seq1, device, iters=6)
                denom = 1 if step == 1 else (step % eval_every_1 or eval_every_1)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t1
                print(
                    f"[stage1] step {step:4d}/{args.pretrain_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage1_pretrain"].append(
                    {"step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        history["timings_sec"]["stage1_pretrain"] = round(time.perf_counter() - t1, 1)
        torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": "stage1_pretrain"}, stage1_path)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"[stage1] Saved {stage1_path}", flush=True)

    # =========================================================================
    # STAGE 2: OPEN-VOCABULARY COMPOSITIONAL AGENT SFT (Loss-Masked)
    # =========================================================================
    if args.stage in ("all", "2"):
        if args.stage == "2":
            ckpt1 = torch.load(stage1_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt1["state_dict"])
            print(f"[stage2] Loaded Stage-1 checkpoint from {stage1_path}", flush=True)

        print("\n=== STAGE 2: Open-Vocab Compositional Agent SFT (Loss-Masked) ===", flush=True)
        history["stage2_sft"] = []
        t2 = time.perf_counter()
        sft_train, sft_val = load_or_gen_sft_pairs(tok, args.cache_dir, seq2, args.seed)
        avg_toks = sum(len(x) for x, _ in sft_train) / len(sft_train)
        print(f"[stage2] Trajectories: train={len(sft_train)} | val={len(sft_val)} | avg_len={avg_toks:.1f} tokens", flush=True)

        opt2 = HybridMuonAdamW(model, muon_lr=0.022, adam_lr=2.2e-3, weight_decay=0.01)
        eval_every_2 = max(25, args.sft_steps // 8)
        rng_sft = random.Random(args.seed + 13)
        running_loss = 0.0
        model.train()

        for step in range(1, args.sft_steps + 1):
            opt2.set_lr_scale(cosine_warmup_scale(step - 1, args.sft_steps))
            x, y = build_padded_batch(sft_train, args.batch_size, tok.pad_id, seq2, rng_sft, device)
            opt2.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            running_loss += loss.item()

            if step == 1 or step % eval_every_2 == 0 or step == args.sft_steps:
                val_loss = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=8)
                denom = 1 if step == 1 else (step % eval_every_2 or eval_every_2)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t2
                print(
                    f"[stage2] step {step:4d}/{args.sft_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage2_sft"].append(
                    {"step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        history["timings_sec"]["stage2_sft"] = round(time.perf_counter() - t2, 1)
        torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": "stage2_sft"}, stage2_path)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"[stage2] Saved {stage2_path}", flush=True)

    # =========================================================================
    # STAGE 3: VERIFIER-GUIDED RFT + STE INT8 QAT + ~1.5 MB INT8 EXPORT
    # =========================================================================
    if args.stage in ("all", "3"):
        if args.stage == "3":
            ckpt2 = torch.load(stage2_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt2["state_dict"])
            print(f"[stage3] Loaded Stage-2 checkpoint from {stage2_path}", flush=True)

        print("\n=== STAGE 3: Verifier-Guided RFT + STE INT8 QAT ===", flush=True)
        history["stage3_rft_qat"] = []
        t3 = time.perf_counter()
        sft_train, sft_val = load_or_gen_sft_pairs(tok, args.cache_dir, seq2, args.seed)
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

        # Mix verified self-play winners + failure-driven repairs (1x each) + rich open-vocab SFT replay buffer
        rng_rft = random.Random(args.seed + 29)
        rft_pool_pairs: List[Tuple[List[int], List[int]]] = []
        for w in winners:
            rft_pool_pairs.append(encode_sft_trajectory(tok, w, max_seq_len=seq2))
        for r in repairs:
            rft_pool_pairs.append(encode_sft_trajectory(tok, r, max_seq_len=seq2))
        # Strong open-vocab SFT replay ensures QAT adapts smoothly without narrowing entity copying
        replay_count = min(len(sft_train), max(900, len(rft_pool_pairs) * 6))
        rft_pool_pairs.extend(rng_rft.sample(sft_train, replay_count))
        print(f"[stage3] RFT+Replay pool size: {len(rft_pool_pairs)} | Enabling STE INT8 QAT...", flush=True)

        set_qat_mode(model, True)
        opt3 = HybridMuonAdamW(model, muon_lr=0.008, adam_lr=8e-4, weight_decay=0.01)
        eval_every_3 = max(25, args.rft_steps // 5)
        running_loss = 0.0
        model.train()

        for step in range(1, args.rft_steps + 1):
            opt3.set_lr_scale(cosine_warmup_scale(step - 1, args.rft_steps, warmup_ratio=0.1, min_scale=0.05))
            x, y = build_padded_batch(rft_pool_pairs, args.batch_size, tok.pad_id, seq2, rng_rft, device)
            opt3.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt3.step()
            running_loss += loss.item()

            if step == 1 or step % eval_every_3 == 0 or step == args.rft_steps:
                val_loss = eval_sft_loss(model, sft_val, args.batch_size, tok.pad_id, seq2, device, iters=8)
                denom = 1 if step == 1 else (step % eval_every_3 or eval_every_3)
                avg_tr = running_loss / denom
                running_loss = 0.0
                elapsed = time.perf_counter() - t3
                print(
                    f"[stage3-qat] step {step:4d}/{args.rft_steps} | train={avg_tr:.4f} | val={val_loss:.4f} | {elapsed:.1f}s",
                    flush=True,
                )
                history["stage3_rft_qat"].append(
                    {"step": step, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "elapsed_sec": round(elapsed, 1)}
                )

        history["timings_sec"]["stage3_rft_qat"] = round(time.perf_counter() - t3, 1)
        history["timings_sec"]["total"] = round(
            sum(v for k, v in history["timings_sec"].items() if k != "total"), 1
        )

        set_qat_mode(model, False)
        fp32_path = os.path.join(args.ckpt_dir, "stage3_fp32.pt")
        torch.save(
            {"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": "stage3_rft_qat"},
            fp32_path,
        )
        fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)

        int8_path = os.path.join(args.ckpt_dir, "micro_agent_int8.pt")
        int8_mb = save_int8_checkpoint(model, int8_path, extra={"stage": "stage3_rft_qat_int8"})

        history["checkpoint_sizes_mb"] = {
            "fp32": round(fp32_mb, 3),
            "int8_packed": round(int8_mb, 3),
            "compression_ratio": round(fp32_mb / max(1e-6, int8_mb), 2),
        }

        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"\n[DONE] Total training time: {history['timings_sec']['total']:.1f}s | "
            f"FP32: {fp32_mb:.2f} MB -> Packed INT8: {int8_mb:.2f} MB ({fp32_mb/int8_mb:.2f}x smaller!)",
            flush=True,
        )
        print(f"[DONE] Saved history to {hist_path}", flush=True)


if __name__ == "__main__":
    main()
