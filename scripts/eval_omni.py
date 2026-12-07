#!/usr/bin/env python3
"""Evaluate MicroAgentLM (.magent Rust binary) on Speaking, Knowledge (held-out SciQ + Core STEM/CS), and Coding (live Python assert execution + held-out MBPP)."""

import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Tuple

RUST_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rust/target/release/microagent")


CORE_KNOWLEDGE_PROBES: List[Tuple[str, List[str]]] = [
    ("Why is the sky blue?", ["rayleigh", "scatter", "blue", "wavelength"]),
    ("Why does ice float on water?", ["less dense", "density", "crystal", "lattice", "hydrogen"]),
    ("What is gravity?", ["attract", "force", "mass", "orbit"]),
    ("What is photosynthesis?", ["sunlight", "carbon dioxide", "oxygen", "glucose", "plant"]),
    ("What is DNA?", ["genetic", "deoxyribonucleic", "double", "helix", "molecule"]),
    ("What is the speed of light?", ["299,792", "300,000", "186,282", "meters per second", "km/s"]),
    ("What is the powerhouse of the cell?", ["mitochondria", "atp"]),
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is RAM?", ["random access", "memory", "volatile", "temporary", "running"]),
    ("What is DNS?", ["domain name", "ip address", "translate"]),
    ("What is the difference between TCP and UDP?", ["reliable", "connection", "faster", "guarantee", "ordered"]),
    ("What is recursion in programming?", ["calls itself", "base case", "subproblem"]),
    ("What is Big-O notation?", ["upper bound", "growth", "time", "complexity", "o(n)", "o(log"]),
    ("What is the difference between a list and a tuple in Python?", ["mutable", "immutable"]),
]

LIVE_CODING_TESTS: List[Dict[str, Any]] = [
    {
        "name": "is_prime",
        "prompt": "Write a Python function to check if a number is prime.",
        "tests": ["assert fn(2) is True", "assert fn(17) is True", "assert fn(1) is False", "assert fn(15) is False"],
    },
    {
        "name": "binary_search",
        "prompt": "Write a Python function for binary search.",
        "tests": ["assert fn([1, 3, 5, 7, 9], 7) == 3", "assert fn([1, 3, 5, 7, 9], 4) == -1"],
    },
    {
        "name": "is_anagram",
        "prompt": "Write a Python function to check if two strings are anagrams.",
        "tests": ["assert fn('listen', 'silent') is True", "assert fn('hello', 'world') is False"],
    },
    {
        "name": "factorial",
        "prompt": "Write a Python function to compute factorial recursively.",
        "tests": ["assert fn(0) == 1", "assert fn(5) == 120", "assert fn(6) == 720"],
    },
    {
        "name": "flatten",
        "prompt": "Write a Python function to flatten a nested list of lists.",
        "tests": ["assert fn([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]"],
    },
    {
        "name": "two_sum",
        "prompt": "Write a Python function to find two numbers in a list that sum to a target.",
        "tests": ["assert sorted(fn([2, 7, 11, 15], 9)) == [0, 1]", "assert sorted(fn([3, 2, 4], 6)) == [1, 2]"],
    },
    {
        "name": "merge_sorted",
        "prompt": "Write a Python function to merge two sorted lists.",
        "tests": ["assert fn([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]"],
    },
    {
        "name": "is_balanced",
        "prompt": "Write a Python function to check balanced parentheses.",
        "tests": ["assert fn('([]{})') is True", "assert fn('([)]') is False", "assert fn('((') is False"],
    },
]

SPEAKING_PROBES: List[str] = [
    "Hi! Who are you and how can you help me?",
    "Give me three quick tips for learning Python faster.",
    "Explain how the internet works in simple terms.",
    "Why does Rust run faster than Python?",
    "What is the difference between mean and median?",
]


def _extract_code(ans: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n?(.*?)```", ans, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: extract lines starting from first def / import
    idx = ans.find("def ")
    if idx != -1:
        return ans[idx:].strip()
    return ans.strip()


def _run_python_asserts(code: str, tests: List[str], imports: List[str] = None, auto_bind_fn: bool = True) -> Tuple[bool, bool, str]:
    """Return (syntax_ok, tests_passed, err_msg)."""
    # Reconstruct newlines if worker sanitized them (we use `microagent run` for multi-line code!)
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, False, f"SyntaxError: {e}"

    fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    prelude = "\n".join(imports or [])
    bind = f"\nfn = {fn_names[0]}\n" if (auto_bind_fn and fn_names) else "\n"
    script = f"{prelude}\n{code}\n{bind}" + "\n".join(tests) + "\nprint('ALL_PASS')\n"
    try:
        proc = subprocess.run(
            ["python3", "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0 and "ALL_PASS" in proc.stdout:
            return True, True, ""
        return True, False, (proc.stderr or proc.stdout).strip()[:160]
    except Exception as e:
        return True, False, str(e)[:160]


def _ask_single(model_path: str, prompt: str) -> Tuple[str, float]:
    """Use `microagent run` to preserve exact multi-line newlines in code answers."""
    proc = subprocess.run(
        [RUST_BIN, "run", "--model", model_path, "--workspace", "workspace_sample", "--prompt", prompt],
        capture_output=True,
        text=True,
        check=True,
    )
    ans_lines: List[str] = []
    in_ans = False
    ms = 0.0
    for line in proc.stdout.splitlines():
        if line.startswith("MODEL_MS="):
            ms = float(line.split("=", 1)[1])
        elif line.startswith("ANSWER="):
            ans_lines.append(line[7:])
            in_ans = True
        elif in_ans:
            ans_lines.append(line)
    return "\n".join(ans_lines).strip(), ms


def _ask_batch_worker(model_path: str, prompts: List[str]) -> List[Tuple[str, float]]:
    proc = subprocess.Popen(
        [RUST_BIN, "worker", "--model", model_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    ws = os.path.abspath("workspace_sample")
    out: List[Tuple[str, float]] = []
    for p in prompts:
        p_clean = p.replace("\t", " ").replace("\n", " ")
        proc.stdin.write(f"{ws}\t\t{p_clean}\n")
        proc.stdin.flush()
        parts = proc.stdout.readline().rstrip("\n").split("\t")
        out.append((parts[7], float(parts[3])))
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait()
    return out


def eval_model_omni(model_path: str, cache_dir: str = "data_cache") -> Dict[str, Any]:
    print(f"\n================ OMNI EVAL: {model_path} ================", flush=True)

    # 1. Core STEM & CS Knowledge (15 probes)
    core_res = _ask_batch_worker(model_path, [q for q, _ in CORE_KNOWLEDGE_PROBES])
    core_pass = 0
    core_samples = []
    for (q, kws), (ans, ms) in zip(CORE_KNOWLEDGE_PROBES, core_res):
        low = ans.lower()
        ok = any(k in low for k in kws) and "without general world knowledge" not in low
        if ok:
            core_pass += 1
        core_samples.append({"q": q, "ans": ans, "ok": ok, "ms": round(ms, 1)})
    print(f"[Knowledge Core 15] {core_pass}/{len(CORE_KNOWLEDGE_PROBES)} ({100*core_pass/len(CORE_KNOWLEDGE_PROBES):.1f}%)", flush=True)

    # 2. Strictly Held-Out SciQ Test (first 60 questions, open-ended exact/substring recall)
    sciq_path = os.path.join(cache_dir, "omni_eval_sciq.json")
    sciq_pass, sciq_total = 0, 0
    if os.path.isfile(sciq_path):
        with open(sciq_path, "r", encoding="utf-8") as f:
            sciq_items = json.load(f)[:60]
        sciq_res = _ask_batch_worker(model_path, [x["question"] for x in sciq_items])
        sciq_total = len(sciq_items)
        for item, (ans, _ms) in zip(sciq_items, sciq_res):
            tgt = item["answer"].lower().strip()
            low = ans.lower()
            if tgt in low:
                sciq_pass += 1
        print(f"[Held-Out SciQ Test 60 (open-ended)] {sciq_pass}/{sciq_total} ({100*sciq_pass/max(1,sciq_total):.1f}%)", flush=True)

    # 3. Live Executable Python Coding Suite (8 core algorithms)
    code_syn_ok, code_pass = 0, 0
    code_details = []
    for item in LIVE_CODING_TESTS:
        ans, ms = _ask_single(model_path, item["prompt"])
        code = _extract_code(ans)
        syn_ok, t_ok, err = _run_python_asserts(code, item["tests"], auto_bind_fn=True)
        if syn_ok:
            code_syn_ok += 1
        if t_ok:
            code_pass += 1
        code_details.append({"name": item["name"], "syntax_ok": syn_ok, "passed": t_ok, "ms": round(ms, 1), "err": err})
        print(f"  [Code:{item['name']:14s}] syntax={syn_ok} pass={t_ok} ({ms:.1f} ms) {err}", flush=True)
    print(f"[Live Coding Core 8] syntax={code_syn_ok}/8 | pass@1={code_pass}/8 ({100*code_pass/8:.1f}%)", flush=True)

    # 4. Strictly Held-Out MBPP Sanitized Test (first 30 problems, live assert execution!)
    mbpp_path = os.path.join(cache_dir, "omni_eval_mbpp.json")
    mbpp_syn, mbpp_pass, mbpp_total = 0, 0, 0
    if os.path.isfile(mbpp_path):
        with open(mbpp_path, "r", encoding="utf-8") as f:
            mbpp_items = json.load(f)[:30]
        mbpp_total = len(mbpp_items)
        for item in mbpp_items:
            ans, _ms = _ask_single(model_path, item["prompt"])
            code = _extract_code(ans)
            syn_ok, t_ok, _ = _run_python_asserts(code, item["test_list"], imports=item.get("test_imports"), auto_bind_fn=False)
            if syn_ok:
                mbpp_syn += 1
            if t_ok:
                mbpp_pass += 1
        print(f"[Held-Out MBPP Test 30] syntax_valid={mbpp_syn}/{mbpp_total} ({100*mbpp_syn/max(1,mbpp_total):.1f}%) | pass@1={mbpp_pass}/{mbpp_total} ({100*mbpp_pass/max(1,mbpp_total):.1f}%)", flush=True)

    # 5. Natural Speaking Samples
    spk_samples = []
    print("\n[Speaking Samples]", flush=True)
    for p in SPEAKING_PROBES:
        ans, ms = _ask_single(model_path, p)
        spk_samples.append({"prompt": p, "ans": ans, "ms": round(ms, 1)})
        print(f"  Q: {p}\n  A ({ms:.1f} ms): {ans}\n", flush=True)

    return {
        "model": model_path,
        "core_knowledge": {"passed": core_pass, "total": len(CORE_KNOWLEDGE_PROBES), "pct": round(100 * core_pass / len(CORE_KNOWLEDGE_PROBES), 1), "samples": core_samples},
        "heldout_sciq_open": {"passed": sciq_pass, "total": sciq_total, "pct": round(100 * sciq_pass / max(1, sciq_total), 1)},
        "live_coding_core": {"syntax_ok": code_syn_ok, "passed": code_pass, "total": len(LIVE_CODING_TESTS), "pct": round(100 * code_pass / len(LIVE_CODING_TESTS), 1), "details": code_details},
        "heldout_mbpp": {"syntax_ok": mbpp_syn, "passed": mbpp_pass, "total": mbpp_total, "syntax_pct": round(100 * mbpp_syn / max(1, mbpp_total), 1), "pass_pct": round(100 * mbpp_pass / max(1, mbpp_total), 1)},
        "speaking_samples": spk_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MicroAgentLM on Speaking, Knowledge, and Coding")
    parser.add_argument("--models", nargs="+", required=True, help="List of .magent model paths to evaluate side-by-side")
    parser.add_argument("--out", type=str, default="checkpoints/v4/omni_eval.json")
    args = parser.parse_args()

    results = [eval_model_omni(m) for m in args.models]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[omni-eval] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
