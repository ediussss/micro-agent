#!/usr/bin/env python3
"""Strictly Unseen Long-Context Evaluator (600 -> 1,900 tokens) for MicroAgentLM 2K (.magent Rust binary).

Tests:
  1. 16 Needle-in-a-Haystack (NIAH) exact retrieval & tool-chaining probes across 4 context bands:
     ~650 tok, ~1,050 tok, ~1,450 tok, and ~1,850 tok (all strictly beyond the old 512 limit!).
  2. 4 Multi-Turn Interactive Chat Recall sessions (6 turns each, >1,000 tokens total, recalling
     an unseen secret token introduced in Turn 1 via live `microagent chat` persistent KV cache!).
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
from typing import Any, Dict, List


def _exact_match(expected: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(expected)}(?![A-Za-z0-9_])", text) is not None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.tokenizer import ByteBPETokenizer

RUST_BIN = os.path.join(REPO_ROOT, "rust/target/release/microagent")


def _build_unseen_haystack(rng: random.Random, tok: ByteBPETokenizer, target_toks: int) -> List[str]:
    svcs = ["gateway", "indexer", "scheduler", "signer", "replica", "watcher", "collector", "proxy"]
    zones = ["east-a", "west-b", "north-c", "central-d"]
    lines = []
    cur_toks = 0
    i = 0
    while cur_toks < target_toks:
        ln = (
            f"2026-12-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:00Z "
            f"[INFO] svc={rng.choice(svcs)} zone={rng.choice(zones)} "
            f"port={rng.randint(4100,9800)} lat_ms={rng.randint(5,320)} seq={i:04d}"
        )
        lines.append(ln)
        cur_toks += len(tok.encode(ln + "\n", allow_special=False))
        i += 1
    return lines


def _run_rust_single(model_path: str, prompt: str) -> Dict[str, Any]:
    proc = subprocess.run(
        [RUST_BIN, "run", "--model", model_path, "--workspace", "workspace_sample", "--prompt", prompt],
        capture_output=True,
        text=True,
        check=True,
    )
    ans_lines: List[str] = []
    trace_lines: List[str] = []
    mode = ""
    model_ms = 0.0
    total_ms = 0.0
    for ln in proc.stdout.splitlines():
        if ln.startswith("MODEL_MS="):
            model_ms = float(ln.split("=", 1)[1])
        elif ln.startswith("TOTAL_MS="):
            total_ms = float(ln.split("=", 1)[1])
        elif ln.startswith("TRACE="):
            trace_lines.append(ln[6:])
            mode = "trace"
        elif ln.startswith("ANSWER="):
            ans_lines.append(ln[7:])
            mode = "ans"
        elif mode == "trace":
            trace_lines.append(ln)
        elif mode == "ans":
            ans_lines.append(ln)
    return {
        "answer": "\n".join(ans_lines).strip(),
        "model_ms": model_ms,
        "total_ms": total_ms,
        "trace": "\n".join(trace_lines).strip(),
    }


def _run_multiturn_chat_recall(model_path: str, secret_key: str, secret_val: str) -> Dict[str, Any]:
    """Run a real 6-turn interactive `microagent chat` session (>800-1,200 tok) and verify Turn-1 recall."""
    turns = [
        f"Remember for this session: {secret_key} is {secret_val}.",
        "Write a Rust function `fn is_prime(n: u64) -> bool` that checks if a number is prime.",
        "How do you prevent SQL injection in Python?",
        "Write a C++ function `bool is_balanced(const std::string& s)` to check balanced brackets (), [], {}.",
        "Write a Python function safe_join(base_dir, rel_path) that prevents path traversal and raises ValueError if the resolved path escapes base_dir.",
        f"Earlier in our conversation, what was {secret_key}?",
        "quit",
    ]
    proc = subprocess.run(
        [RUST_BIN, "chat", "--model", model_path, "--workspace", "workspace_sample"],
        input="\n".join(turns) + "\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    # Grab last Agent> answer and last ctx=... reading
    answers = [ln.split("Agent>", 1)[1].strip() for ln in proc.stdout.splitlines() if "Agent>" in ln]
    ctxs = [ln.split("ctx=", 1)[1].split()[0] for ln in proc.stdout.splitlines() if "ctx=" in ln]
    last_ans = answers[-1] if answers else ""
    last_ctx = ctxs[-1] if ctxs else ""
    ok = _exact_match(secret_val, last_ans)
    return {"passed": ok, "last_ans": last_ans, "ctx": last_ctx}


def evaluate_long_context(model_path: str, tok_path: str) -> Dict[str, Any]:
    tok = ByteBPETokenizer.load(tok_path)
    rng = random.Random(98765)  # strictly disjoint seed from training!
    bands = [
        ("650_tok", 600),
        ("1050_tok", 1000),
        ("1450_tok", 1400),
        ("1850_tok", 1800),
    ]
    niah_results: List[Dict[str, Any]] = []
    niah_passed = 0

    print(f"\n================ LONG-CONTEXT 2K EVAL: {model_path} ================", flush=True)
    for band_name, target_toks in bands:
        band_pass = 0
        # 4 probes per band: early/mid/late direct copy + needle-to-calc tool chain!
        for j, (depth_frac, kind) in enumerate([(0.15, "code"), (0.50, "ip"), (0.85, "num"), (0.55, "calc")]):
            lines = _build_unseen_haystack(rng, tok, target_toks)
            n_lines = len(lines)
            pos = max(0, min(n_lines - 1, int(n_lines * depth_frac)))
            key = f"eval_{band_name[:4]}_{j}_{rng.randint(100,999)}"
            if kind == "code":
                expected = f"QN-{rng.randint(10000,99999)}-Z"
                lines[pos] = f"RECORD {key}={expected} verified=true"
                prompt = f"Document:\n" + "\n".join(lines) + f"\n\nWhat is the value of {key}?"
                check_fn = lambda r, e=expected: _exact_match(e, r["answer"])
            elif kind == "ip":
                expected = f"10.{rng.randint(20,240)}.{rng.randint(20,240)}.{rng.randint(2,240)}:{rng.randint(5000,9000)}"
                lines[pos] = f"ENDPOINT {key} addr={expected} tls=1.3"
                prompt = f"Audit log:\n" + "\n".join(lines) + f"\n\nWhat IP and port is listed for {key}?"
                check_fn = lambda r, e=expected: _exact_match(e, r["answer"])
            elif kind == "num":
                expected = str(rng.randint(12345, 89999))
                lines[pos] = f"METRIC {key}={expected} unit=units"
                prompt = f"Report:\n" + "\n".join(lines) + f"\n\nWhat numeric value is recorded for {key}?"
                check_fn = lambda r, e=expected: _exact_match(e, r["answer"].replace(",", ""))
            else:
                base = rng.randint(210, 3900)
                mult = rng.choice([3, 4, 6, 7])
                expected = str(base * mult)
                lines[pos] = f"BUDGET {key}={base} currency=USD"
                prompt = f"Records:\n" + "\n".join(lines) + f"\n\nFind {key} above and multiply it by {mult}."
                check_fn = lambda r, e=expected: _exact_match(e, r["answer"].replace(",", "")) and "calc:" in r["trace"]

            ptoks = len(tok.encode(prompt, allow_special=True))
            res = _run_rust_single(model_path, prompt)
            ok = bool(check_fn(res))
            band_pass += int(ok)
            niah_passed += int(ok)
            niah_results.append({
                "band": band_name, "kind": kind, "depth": depth_frac, "prompt_toks": ptoks,
                "passed": ok, "expected": expected, "answer": res["answer"][:100], "model_ms": round(res["model_ms"], 1),
            })
            print(
                f"  [NIAH {band_name:8s} d={depth_frac:.2f} {kind:4s} {ptoks:4d}tok] "
                f"{'PASS' if ok else 'FAIL'} ({res['model_ms']:5.1f}ms) exp={expected} got={res['answer'][:55]!r}",
                flush=True,
            )
        print(f"  -> Band {band_name}: {band_pass}/4 ({100*band_pass/4:.1f}%)", flush=True)

    # 4 live 6-turn persistent-KV interactive chat recall sessions!
    mt_results: List[Dict[str, Any]] = []
    mt_passed = 0
    for idx in range(4):
        k = f"proj_ref_{rng.randint(10,99)}"
        v = f"VX-{rng.randint(10000,99999)}-M"
        r = _run_multiturn_chat_recall(model_path, k, v)
        mt_passed += int(r["passed"])
        mt_results.append({"key": k, "expected": v, **r})
        print(
            f"  [MultiTurn-6T #{idx+1}] {'PASS' if r['passed'] else 'FAIL'} ctx={r['ctx']} "
            f"exp={v} got={r['last_ans'][:60]!r}",
            flush=True,
        )

    tot_pass = niah_passed + mt_passed
    tot = len(niah_results) + len(mt_results)
    print(f"[LONG-CONTEXT SUMMARY] NIAH={niah_passed}/{len(niah_results)} ({100*niah_passed/len(niah_results):.1f}%) | "
          f"MultiTurn6={mt_passed}/4 ({100*mt_passed/4:.1f}%) | TOTAL={tot_pass}/{tot} ({100*tot_pass/tot:.1f}%)", flush=True)
    return {
        "model": model_path,
        "niah_passed": niah_passed,
        "niah_total": len(niah_results),
        "niah_pct": round(100 * niah_passed / len(niah_results), 1),
        "multiturn_passed": mt_passed,
        "multiturn_total": len(mt_results),
        "multiturn_pct": round(100 * mt_passed / len(mt_results), 1),
        "total_passed": tot_pass,
        "total": tot,
        "total_pct": round(100 * tot_pass / tot, 1),
        "niah_details": niah_results,
        "multiturn_details": mt_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tokenizer", type=str, default="checkpoints/v5_en/tokenizer_v5_en.json")
    ap.add_argument("--out", type=str, default="checkpoints/v5_en_ctx2k/long_context_eval.json")
    args = ap.parse_args()

    out = [evaluate_long_context(m, args.tokenizer) for m in args.models]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved long-context eval -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
