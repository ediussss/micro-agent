#!/usr/bin/env python3
"""Verify PyTorch<->Rust exact numerical parity and benchmark Rust INT8 / INT4 Q4_0 vs PyTorch on the 82 held-out tasks."""

import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.data.agent_gen import generate_dataset, verify_task_result
from microagent.model import MicroAgentLM
from microagent.quantize import load_int8_checkpoint
from microagent.tokenizer import ByteBPETokenizer

RUST_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rust/target/release/microagent")


def verify_parity(rust_model: str, pt_int8_ckpt: str, tok_path: str) -> Dict[str, Any]:
    text = "<|bos|><|sys|>Tools: calc, python, files, memory.<|user|>What is 37 times 48?"
    tok = ByteBPETokenizer.load(tok_path)
    py_ids = tok.encode(text, allow_special=True)
    m_py, _ = load_int8_checkpoint(MicroAgentLM, pt_int8_ckpt)
    with torch.no_grad():
        py_logits, _ = m_py(torch.tensor([py_ids], dtype=torch.long))
        py_last = py_logits[0, -1, :].float()

    proc = subprocess.run(
        [RUST_BIN, "parity", "--model", rust_model, "--text", text],
        capture_output=True,
        text=True,
        check=True,
    )
    rs_ids = []
    rs_logits = []
    for line in proc.stdout.splitlines():
        if line.startswith("IDS="):
            rs_ids = [int(x) for x in line[4:].split(",") if x]
        elif line.startswith("LOGITS="):
            rs_logits = [float(x) for x in line[7:].split(",") if x]

    rs_tensor = torch.tensor(rs_logits, dtype=torch.float32)
    ids_match = py_ids == rs_ids
    max_diff = (py_last - rs_tensor).abs().max().item()
    mean_diff = (py_last - rs_tensor).abs().mean().item()
    cos_sim = torch.nn.functional.cosine_similarity(py_last, rs_tensor, dim=0).item()
    top1_match = int(py_last.argmax().item()) == int(rs_tensor.argmax().item())

    print(
        f"[parity] tokenizer_exact={ids_match} | top1_match={top1_match} | "
        f"max_abs_diff={max_diff:.6f} | mean_abs_diff={mean_diff:.6f} | cos={cos_sim:.7f}",
        flush=True,
    )
    return {
        "tokenizer_exact": ids_match,
        "top1_match": top1_match,
        "max_abs_diff": round(max_diff, 6),
        "mean_abs_diff": round(mean_diff, 6),
        "cosine_sim": round(cos_sim, 7),
    }


def eval_rust_model(name: str, model_path: str, tasks: list) -> Dict[str, Any]:
    # Measure single-shot cold boot + peak RSS
    boot_proc = subprocess.run(
        [RUST_BIN, "run", "--model", model_path, "--workspace", "workspace_sample", "--prompt", "What is 37 times 48?"],
        capture_output=True,
        text=True,
        check=True,
    )
    boot_ms, rss_mb = 0.0, 0.0
    for line in boot_proc.stdout.splitlines():
        if line.startswith("BOOT_MS="):
            boot_ms = float(line.split("=", 1)[1])
        elif line.startswith("RSS_MB="):
            rss_mb = float(line.split("=", 1)[1])

    # Run all 82 held-out tasks via persistent worker
    proc = subprocess.Popen(
        [RUST_BIN, "worker", "--model", model_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    total = len(tasks)
    ans_ok_cnt = 0
    route_ok_cnt = 0
    joint_ok_cnt = 0
    syntax_ok_cnt = 0
    total_tokens = 0
    total_forced = 0
    total_model_ms = 0.0
    total_wall_ms = 0.0
    by_cat: Dict[str, Dict[str, int]] = {}

    for task in tasks:
        cstat = by_cat.setdefault(task.category, {"total": 0, "joint_ok": 0, "route_ok": 0})
        cstat["total"] += 1
        with tempfile.TemporaryDirectory() as tmp:
            for rel, content in task.files.items():
                full = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8") as f:
                    f.write(content)
            mem_kv = ";;".join(f"{k}={v}" for k, v in task.initial_memory.items())
            prompt_clean = task.prompt.replace("\t", " ").replace("\n", " ")
            proc.stdin.write(f"{tmp}\t{mem_kv}\t{prompt_clean}\n")
            proc.stdin.flush()
            resp = proc.stdout.readline()

        parts = resp.rstrip("\n").split("\t")
        valid_syn = parts[0] == "1"
        toks = int(parts[1])
        forced = int(parts[2])
        model_ms = float(parts[3])
        wall_ms = float(parts[4])
        called = [c for c in parts[5].split(",") if c]
        mem_snap: Dict[str, str] = {}
        if parts[6]:
            for kv in parts[6].split(";;"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    mem_snap[k] = v
        answer = parts[7]

        steps = [SimpleNamespace(tool_name=c) for c in called]
        ans_ok, route_ok = verify_task_result(task, answer, steps, mem_snap)
        joint_ok = ans_ok and route_ok

        if ans_ok: ans_ok_cnt += 1
        if route_ok:
            route_ok_cnt += 1
            cstat["route_ok"] += 1
        if joint_ok:
            joint_ok_cnt += 1
            cstat["joint_ok"] += 1
        if valid_syn: syntax_ok_cnt += 1

        total_tokens += toks
        total_forced += forced
        total_model_ms += model_ms
        total_wall_ms += wall_ms

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait()

    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    decode_tps = total_tokens / max(1e-6, total_model_ms / 1000.0)
    wall_tps = total_tokens / max(1e-6, total_wall_ms / 1000.0)
    avg_model_ms = total_model_ms / max(1, total)
    avg_wall_ms = total_wall_ms / max(1, total)

    res = {
        "variant": name,
        "model_path": model_path,
        "size_mb": round(size_mb, 3),
        "boot_ms": round(boot_ms, 2),
        "rss_mb": round(rss_mb, 2),
        "total_tasks": total,
        "joint_acc": round(joint_ok_cnt / max(1, total), 4),
        "ans_acc": round(ans_ok_cnt / max(1, total), 4),
        "route_acc": round(route_ok_cnt / max(1, total), 4),
        "syntax_acc": round(syntax_ok_cnt / max(1, total), 4),
        "model_tok_per_sec": round(decode_tps, 1),
        "e2e_tok_per_sec": round(wall_tps, 1),
        "avg_model_ms": round(avg_model_ms, 2),
        "avg_e2e_ms": round(avg_wall_ms, 2),
        "by_category": {
            cat: {
                "total": v["total"],
                "joint_acc": round(v["joint_ok"] / max(1, v["total"]), 4),
                "route_acc": round(v["route_ok"] / max(1, v["total"]), 4),
            }
            for cat, v in sorted(by_cat.items())
        },
    }
    print(
        f"[rust-bench] {name:28s} | size={size_mb:.2f} MB | joint={res['joint_acc']*100:5.1f}% | "
        f"route={res['route_acc']*100:5.1f}% | syntax={res['syntax_acc']*100:5.1f}% | "
        f"model={decode_tps:7.1f} tok/s ({avg_model_ms:5.1f} ms) | e2e={avg_wall_ms:5.1f} ms | "
        f"boot={boot_ms:.1f} ms | RSS={rss_mb:.1f} MB",
        flush=True,
    )
    return res


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify PyTorch<->Rust parity and benchmark .magent models on 82 held-out tasks")
    parser.add_argument("--i8", type=str, default="checkpoints/micro_agent_i8.magent")
    parser.add_argument("--q4", type=str, default="checkpoints/micro_agent_q4.magent")
    parser.add_argument("--pt-int8", type=str, default="checkpoints/micro_agent_int8.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--label", type=str, default="Rust AVX2")
    parser.add_argument("--out", type=str, default="checkpoints/benchmark_rust_vs_python.json")
    args = parser.parse_args()

    parity = verify_parity(args.i8, args.pt_int8, args.tokenizer)
    tasks = generate_dataset("eval")
    bin_kb = os.path.getsize(RUST_BIN) / 1024.0
    print(f"[rust-bench] Binary size: {bin_kb:.1f} KB | Evaluating {len(tasks)} held-out tasks...", flush=True)

    variants = []
    if args.i8 and os.path.isfile(args.i8):
        variants.append(eval_rust_model(f"{args.label} INT8 (.magent)", args.i8, tasks))
    if args.q4 and os.path.isfile(args.q4):
        variants.append(eval_rust_model(f"{args.label} INT4-Q4_0 (.magent)", args.q4, tasks))

    payload = {
        "rust_binary_kb": round(bin_kb, 1),
        "parity_i8_vs_pytorch": parity,
        "rust_variants": variants,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[rust-bench] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
