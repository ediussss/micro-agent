#!/usr/bin/env python3
"""Held-out Agent Benchmark & Ablation Suite (SFT vs RFT+QAT, Unconstrained vs FSM, FP32 vs INT8)."""

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.config import ModelConfig
from microagent.data.agent_gen import AgentTask, generate_dataset, verify_task_result
from microagent.model import MicroAgentLM
from microagent.quantize import convert_to_dynamic_int8, load_int8_checkpoint
from microagent.runtime import AgentRuntime
from microagent.tokenizer import ByteBPETokenizer
from microagent.tools import build_default_tools


def load_fp32_model(ckpt_path: str) -> MicroAgentLM:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MicroAgentLM(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate_variant(
    name: str,
    model: torch.nn.Module,
    tokenizer: ByteBPETokenizer,
    tasks: List[AgentTask],
    constrained: bool = True,
    capture_samples: bool = False,
) -> Dict[str, Any]:
    total = len(tasks)
    ans_ok_cnt = 0
    route_ok_cnt = 0
    joint_ok_cnt = 0
    syntax_ok_cnt = 0
    total_tokens = 0
    total_forced = 0
    total_ms = 0.0

    by_cat: Dict[str, Dict[str, int]] = {}
    samples: List[Dict[str, Any]] = []
    seen_sample_cats = set()

    for task in tasks:
        cstat = by_cat.setdefault(task.category, {"total": 0, "joint_ok": 0, "ans_ok": 0, "route_ok": 0, "syntax_ok": 0})
        cstat["total"] += 1

        with tempfile.TemporaryDirectory() as tmp:
            for rel, content in task.files.items():
                full = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8") as f:
                    f.write(content)
            tools = build_default_tools(tmp, initial_memory=task.initial_memory)
            rt = AgentRuntime(model, tokenizer, tools, max_tool_calls=4, constrained=constrained)
            res = rt.run(task.prompt, temperature=0.0)
            mem_snap = dict(tools.tools["memory"].data)
            ans_ok, route_ok = verify_task_result(task, res.answer, res.steps, mem_snap)

        joint_ok = ans_ok and route_ok
        if ans_ok:
            ans_ok_cnt += 1
            cstat["ans_ok"] += 1
        if route_ok:
            route_ok_cnt += 1
            cstat["route_ok"] += 1
        if joint_ok:
            joint_ok_cnt += 1
            cstat["joint_ok"] += 1
        if res.valid_syntax:
            syntax_ok_cnt += 1
            cstat["syntax_ok"] += 1

        total_tokens += res.tokens_generated
        total_forced += res.forced_tokens
        total_ms += res.elapsed_ms

        if capture_samples and task.category not in seen_sample_cats and joint_ok:
            seen_sample_cats.add(task.category)
            samples.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "prompt": task.prompt,
                    "expected": task.expected_answer,
                    "answer": res.answer,
                    "steps": [
                        {
                            "thought": s.thought,
                            "tool": s.tool_name,
                            "arg": s.tool_arg,
                            "obs": s.observation,
                            "ok": s.tool_ok,
                        }
                        for s in res.steps
                    ],
                    "tokens": res.tokens_generated,
                    "forced_tokens": res.forced_tokens,
                    "elapsed_ms": round(res.elapsed_ms, 1),
                    "tok_per_sec": round(res.tokens_per_sec, 1),
                }
            )

    avg_ms = total_ms / max(1, total)
    tps = total_tokens / max(1e-6, total_ms / 1000.0)

    cat_rates = {
        cat: {
            "total": v["total"],
            "joint_acc": round(v["joint_ok"] / max(1, v["total"]), 4),
            "ans_acc": round(v["ans_ok"] / max(1, v["total"]), 4),
            "route_acc": round(v["route_ok"] / max(1, v["total"]), 4),
            "syntax_acc": round(v["syntax_ok"] / max(1, v["total"]), 4),
        }
        for cat, v in sorted(by_cat.items())
    }

    report = {
        "variant": name,
        "constrained": constrained,
        "total_tasks": total,
        "joint_acc": round(joint_ok_cnt / max(1, total), 4),
        "ans_acc": round(ans_ok_cnt / max(1, total), 4),
        "route_acc": round(route_ok_cnt / max(1, total), 4),
        "syntax_acc": round(syntax_ok_cnt / max(1, total), 4),
        "avg_latency_ms": round(avg_ms, 1),
        "tokens_per_sec": round(tps, 1),
        "avg_tokens_per_task": round(total_tokens / max(1, total), 1),
        "forced_token_ratio": round(total_forced / max(1, total_tokens), 4),
        "by_category": cat_rates,
    }
    if capture_samples:
        report["sample_traces"] = samples

    print(
        f"[bench] {name:30s} | joint={report['joint_acc']*100:5.1f}% | "
        f"route={report['route_acc']*100:5.1f}% | syntax={report['syntax_acc']*100:5.1f}% | "
        f"{report['tokens_per_sec']:5.1f} tok/s | {report['avg_latency_ms']:5.1f} ms/task",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark trained MicroAgentLM across ablations")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--out", type=str, default="checkpoints/benchmark_results.json")
    args = parser.parse_args()

    tok = ByteBPETokenizer.load(args.tokenizer)
    eval_tasks = generate_dataset(split="eval")
    print(f"[bench] Loaded {len(eval_tasks)} strictly held-out eval tasks across 7 categories.", flush=True)

    stage2_path = os.path.join(args.ckpt_dir, "stage2_sft.pt")
    stage3_path = os.path.join(args.ckpt_dir, "stage3_fp32.pt")
    int8_path = os.path.join(args.ckpt_dir, "micro_agent_int8.pt")

    m_s2 = load_fp32_model(stage2_path)
    m_s3 = load_fp32_model(stage3_path)
    m_int8, _ = load_int8_checkpoint(MicroAgentLM, int8_path)
    m_dyn_int8 = convert_to_dynamic_int8(m_s3)

    variants = [
        evaluate_variant("Stage2-SFT (FP32 + FSM)", m_s2, tok, eval_tasks, constrained=True),
        evaluate_variant("Stage3-RFT+QAT (FP32 Unconstrained)", m_s3, tok, eval_tasks, constrained=False),
        evaluate_variant("Stage3-RFT+QAT (FP32 + FSM)", m_s3, tok, eval_tasks, constrained=True, capture_samples=True),
        evaluate_variant("Stage3-Packed-INT8 (~1.5MB + FSM)", m_int8, tok, eval_tasks, constrained=True),
        evaluate_variant("Stage3-Dynamic-INT8 (CPU GEMM + FSM)", m_dyn_int8, tok, eval_tasks, constrained=True),
    ]

    sizes = {
        "stage2_sft_mb": round(os.path.getsize(stage2_path) / (1024 * 1024), 3),
        "stage3_fp32_mb": round(os.path.getsize(stage3_path) / (1024 * 1024), 3),
        "micro_agent_int8_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 3),
    }

    # Side-by-side comparison vs naive starter in /home/antigravity/mini-llm (if present)
    comparison = {
        "micro_agent": {
            "unique_params": m_s3.count_parameters()["unique_params"],
            "effective_params": m_s3.count_parameters()["effective_params"],
            "unique_layers": m_s3.config.n_unique_layers,
            "effective_layers": m_s3.config.n_effective_layers,
            "vocab_size": m_s3.config.vocab_size,
            "int8_mb": sizes["micro_agent_int8_mb"],
            "features": [
                "Recurrent Depth (6 -> 10 layers)",
                "Value Residuals",
                "RoPE + RMSNorm + QK-Norm",
                "SwiGLU + GQA + Tied Weights",
                "Custom Digit-Split BPE",
                "Muon + AdamW",
                "KV-Cache + Static Prefix + FSM",
                "STE INT8 QAT (~1.5 MB)",
            ],
        },
        "naive_mini_llm_starter": {
            "unique_params": 810000,
            "effective_layers": 4,
            "vocab_size": 65,
            "features": ["Char-level", "Classic MHA", "LayerNorm + GELU", "No KV-Cache", "No Tools", "FP32 only"],
        },
    }

    payload = {
        "eval_task_count": len(eval_tasks),
        "checkpoint_sizes_mb": sizes,
        "variants": variants,
        "comparison": comparison,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[bench] Saved benchmark report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
