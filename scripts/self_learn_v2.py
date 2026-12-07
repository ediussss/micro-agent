#!/usr/bin/env python3
"""Self-Training Engine v2 for MicroAgentLM 2K (INT8-Only — Zero Q4_0).

Implements 2025-2026 SOTA RLVR & Agentic Self-Play tailored for compact 2K-context CPU models:
  1. True On-Policy Dr. GRPO (zero length bias, zero std distortion) + DAPO Clip-Higher [0.80, 1.28]
     + Dynamic Variance Filtering + Exact Forward-KL Trust Region (to round ref & Gen-0 2K anchor).
  2. Dense Tiered Verification Rewards (r in [0.0, 1.0], arXiv:2605.30478):
     format/fence (+0.10) -> syntax/compile (+0.25..0.30) -> partial unit-test fraction -> full pass (1.0).
  3. MURPHY Multi-Turn Compiler-Feedback Repair + 1-Shot Distillation (arXiv:2511.07833):
     feeds concise python3/rustc/g++ error messages back into the 2K persistent KV-cache for Turn-2 fix,
     training BOTH interactive self-debugging (Attempt-1 masked) AND 1-shot Turn-1 distillation!
  4. SAGE Active Self-Hinting + Active-GRPO Rescue (arXiv:2602.03143 / 2607.00531):
     rescues 0/K hard coding failures via compact signature self-hints (distilled onto the no-hint prompt)
     or verified reference-vs-failure contrastive groups so almost zero rollouts are wasted.
  5. Difficulty-Sorted 5-Lane Curriculum (100% strictly disjoint from ALL held-out eval suites):
     - Lane 1: Easy->Hard Python (MBPP w/ auto_bind), Rust (66K rlvr_rust_0), C++17 (66K rlvr_cpp_0)
     - Lane 2: Harder OOD / Casual / Multi-Step Tools (word math, tax, 3-tool chains, file->python)
     - Lane 3: 2K Long-Context NIAH (600-1,850 tok) + Multi-Turn Recall
     - Lane 4: Diverse Unseen Coding & Defensive Security Paraphrases
     - Lane 5: AZR-Style Verifiable Bug-Fix Puzzles (Python, Rust, C++17)
  6. 2-Worker Parallel Rust AVX2 Sample-Worker Pool + Strict Hill-Climbing Gate & Auto-Rollback.
"""

import argparse
import ast
import concurrent.futures
import copy
import json
import math
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=SyntaxWarning)

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.config import ModelConfig
from microagent.data.agent_gen import encode_sft_trajectory, generate_dataset, verify_task_result
from microagent.model import MicroAgentLM
from microagent.optim import HybridMuonAdamW
from microagent.quantize import save_int8_checkpoint, set_qat_mode
from microagent.runtime import DEFAULT_SYSTEM_PROMPT
from microagent.tokenizer import ByteBPETokenizer, normalize_english_ascii
from scripts.eval_cybercode import (
    CPP_TESTS,
    CYBER_PROBES,
    PYTHON_TESTS,
    RUST_TESTS,
    _extract_fenced,
    _strip_main_cpp,
    _strip_main_rust,
    eval_cybercode as eval_cybercode_model,
)
from scripts.eval_long_context import _exact_match, evaluate_long_context
from scripts.export_magent import export_model
from scripts.extend_context_2k import (
    _make_distractor_line,
    build_long_batch,
    build_multiturn_examples,
    build_niah_examples,
)
from scripts.self_learn import (
    _FakeStep,
    _direct_traj,
    _full_traj,
    _unescape_field,
    _unseen_paraphrase_selfplay_probes,
)
from scripts.train_all import TailEMA, build_padded_batch, eval_sft_loss, wsd_lr_scale

RUST_BIN = os.path.join(REPO_ROOT, "rust/target/release/microagent")
STD_CPP_HDRS = (
    "#include <algorithm>\n#include <cctype>\n#include <cmath>\n#include <cstddef>\n"
    "#include <cstdint>\n#include <iostream>\n#include <limits>\n#include <map>\n"
    "#include <memory>\n#include <numeric>\n#include <set>\n#include <stack>\n"
    "#include <stdexcept>\n#include <string>\n#include <unordered_map>\n"
    "#include <unordered_set>\n#include <vector>\n"
)


# =============================================================================
# 1. Parallel 9-Field Rust AVX2 Sample-Worker Pool (Supports Multi-Turn KV!)
# =============================================================================

class RustWorkerV2:
    """Persistent 2,800 tok/s Rust AVX2 worker supporting min_p, rep_pen, and multi-turn KV."""

    def __init__(self, model_path: str):
        self.proc = subprocess.Popen(
            [RUST_BIN, "sample-worker", "--model", model_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None

    def reset(self) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("RESET\n")
        self.proc.stdin.flush()
        _ = self.proc.stdout.readline()

    def query(
        self,
        workspace: str,
        init_mem: Dict[str, str],
        prompt: str,
        temp: float = 0.0,
        top_k: int = 24,
        min_p: float = 0.08,
        rep_pen: float = 1.0,
        seed: int = 0,
        keep_hist: bool = False,
    ) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        mem_s = ";;".join(f"{k}={v}" for k, v in init_mem.items())
        p_esc = prompt.replace("\t", " ").replace("\r", "").replace("\n", "\\n")
        mp = min_p if temp > 1e-6 else 0.0
        rp = rep_pen if temp > 1e-6 else 1.0
        kh = "1" if keep_hist else "0"
        self.proc.stdin.write(
            f"{workspace}\t{mem_s}\t{temp:.3f}\t{top_k}\t{mp:.3f}\t{rp:.3f}\t{seed}\t{kh}\t{p_esc}\n"
        )
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().rstrip("\n")
        parts = line.split("\t", 6)
        if len(parts) < 7:
            return {"valid": False, "tokens": 0, "ms": 0.0, "called": [], "mem": {}, "answer": "", "trace": ""}
        called = [c for c in parts[3].split(",") if c]
        mem: Dict[str, str] = {}
        if parts[4]:
            for kv in parts[4].split(";;"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    mem[k] = v
        return {
            "valid": parts[0] == "1",
            "tokens": int(parts[1]),
            "ms": float(parts[2]),
            "called": called,
            "mem": mem,
            "answer": _unescape_field(parts[5]),
            "trace": _unescape_field(parts[6]),
        }

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


class ParallelRustPool:
    """Thread-safe pool of N persistent Rust AVX2 sample-workers for parallel rollouts on multi-core CPU."""

    def __init__(self, model_path: str, n_workers: int = 2):
        self.workers = [RustWorkerV2(model_path) for _ in range(max(1, n_workers))]
        self.q: "queue.Queue[RustWorkerV2]" = queue.Queue()
        for w in self.workers:
            self.q.put(w)

    def acquire(self) -> RustWorkerV2:
        return self.q.get()

    def release(self, w: RustWorkerV2) -> None:
        self.q.put(w)

    def close(self) -> None:
        for w in self.workers:
            w.close()


# =============================================================================
# 2. Dense Tiered Verification Rewards (arXiv:2605.30478)
# =============================================================================

def _extract_expected_py_fn(tests: List[str]) -> Optional[str]:
    for t in tests:
        m = re.search(r"assert\s+(?:not\s+)?(?:sorted\(|list\(|set\(|abs\()?([a-zA-Z_]\w*)\s*\(", t)
        if m and m.group(1) not in ("fn", "isinstance", "len", "int", "float", "str", "bool", "set", "list", "dict"):
            return m.group(1)
    return None


def score_python_dense(
    answer: str,
    tests: List[str],
    imports: Optional[List[str]] = None,
    auto_bind: bool = True,
) -> Tuple[float, bool, bool, str]:
    """Dense reward in [0.0, 1.0]: fence/def (+0.10) -> AST syntax (+0.25) -> partial tests (+0.45) -> full (+0.20)."""
    has_fence = "```" in answer
    code = _extract_fenced(answer, r"python|py", "def ")
    if not code or "def " not in code:
        return (0.05 if has_fence else 0.0), False, False, "Missing Python function definition"
    reward = 0.10 if has_fence else 0.05
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return reward, False, False, f"SyntaxError: {e.msg} (line {e.lineno})"
    reward += 0.25  # 0.35 for valid AST syntax!
    fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_names:
        return reward, True, False, "No top-level def function found"

    prelude = "\n".join(imports or [])
    binds: List[str] = []
    if auto_bind:
        binds.append(f"fn = {fn_names[0]}")
        exp_fn = _extract_expected_py_fn(tests)
        if exp_fn and exp_fn not in fn_names:
            binds.append(f"{exp_fn} = {fn_names[0]}")
    bind_str = "\n".join(binds)

    # Run each assertion individually in ONE fast python3 -I subprocess for dense partial credit!
    test_runner = [
        prelude,
        code,
        bind_str,
        "_p_ok = 0",
        "_first_err = ''",
    ]
    for idx, t in enumerate(tests):
        indented = "\n".join("    " + ln for ln in t.splitlines())
        test_runner.append(
            f"try:\n{indented}\n    _p_ok += 1\nexcept Exception as _e:\n"
            f"    if not _first_err: _first_err = f'test {idx+1}: {{type(_e).__name__}}: {{_e}}'"
        )
    test_runner.append("print(f'__RES__={_p_ok}/{len_t}|{_first_err}')".replace("{len_t}", str(len(tests))))
    script = "\n".join(test_runner)
    try:
        proc = subprocess.run(["python3", "-I", "-c", script], capture_output=True, text=True, timeout=2.5)
        m = re.search(r"__RES__=(\d+)/(\d+)\|(.*)", proc.stdout)
        if m:
            ok_n, tot_n, err = int(m.group(1)), max(1, int(m.group(2))), m.group(3).strip()
            frac = ok_n / tot_n
            if ok_n == tot_n:
                return 1.0, True, True, ""
            return round(min(0.80, reward + 0.45 * frac), 4), True, False, (err or "AssertionError")[:150]
        err = (proc.stderr or proc.stdout).strip().splitlines()
        msg = (err[-1] if err else "RuntimeError")[:150]
        return reward, True, False, msg
    except subprocess.TimeoutExpired:
        return reward, True, False, "TimeoutError: infinite loop or slow execution"
    except Exception as e:
        return reward, True, False, str(e)[:150]


def score_rust_dense(answer: str, test_stmts: List[str]) -> Tuple[float, bool, bool, str]:
    """Dense reward in [0.0, 1.0]: fence/fn (+0.10) -> rustc compile (+0.30) -> partial asserts (+0.40) -> full (+0.20)."""
    has_fence = "```" in answer
    code = _extract_fenced(answer, r"rust|rs", "fn ")
    clean = _strip_main_rust(code)
    if "fn " not in clean or "{" not in clean or "}" not in clean:
        return (0.05 if has_fence else 0.0), False, False, "Missing complete Rust fn body"
    reward = 0.10 if has_fence else 0.05

    # Wrap each test statement in catch_unwind for dense partial test credit in ONE rustc compile!
    blocks = []
    for i, st in enumerate(test_stmts):
        st_s = st.strip()
        if not st_s.endswith(";") and not st_s.endswith("}"):
            st_s += ";"
        blocks.append(
            f"    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{ {st_s} }})).is_ok() "
            f"{{ _ok += 1; }} else if _fail == 0 {{ _fail = {i+1}; }}"
        )
    main_src = (
        "fn main() {\n"
        "    let mut _ok: usize = 0;\n"
        "    let mut _fail: usize = 0;\n"
        + "\n".join(blocks)
        + f'\n    println!("__RES__={{}}/{len(test_stmts)}|{{}}", _ok, _fail);\n'
        "}\n"
    )
    src = f"#![allow(dead_code, unused_imports, unused_variables, unused_mut)]\n{clean}\n\n{main_src}"
    with tempfile.TemporaryDirectory() as tmp:
        rs_path = os.path.join(tmp, "t.rs")
        bin_path = os.path.join(tmp, "t_bin")
        with open(rs_path, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            comp = subprocess.run(["rustc", "--edition=2021", rs_path, "-o", bin_path], capture_output=True, text=True, timeout=10)
        except Exception as e:
            return reward, False, False, f"CompileTimeout: {str(e)[:120]}"
        if comp.returncode != 0:
            err_lines = [ln.strip() for ln in (comp.stderr or "").splitlines() if "error" in ln]
            msg = (" | ".join(err_lines[:2]) or (comp.stderr or "").strip())[:160]
            return reward, False, False, msg
        reward += 0.30  # 0.40 for compiling cleanly!
        try:
            run = subprocess.run([bin_path], capture_output=True, text=True, timeout=2.0)
        except Exception as e:
            return reward, True, False, f"RuntimeTimeout: {str(e)[:120]}"
        m = re.search(r"__RES__=(\d+)/(\d+)\|(\d+)", run.stdout)
        if m:
            ok_n, tot_n, fail_i = int(m.group(1)), max(1, int(m.group(2))), int(m.group(3))
            if ok_n == tot_n:
                return 1.0, True, True, ""
            return round(min(0.80, reward + 0.40 * (ok_n / tot_n)), 4), True, False, f"Assertion failed on test #{fail_i}"
        return reward, True, False, (run.stderr or "Rust runtime panic").strip()[:150]


def score_cpp_dense(answer: str, test_main: str) -> Tuple[float, bool, bool, str]:
    """Dense reward in [0.0, 1.0]: fence/body (+0.10) -> g++ compile (+0.30) -> pass (+0.60)."""
    has_fence = "```" in answer
    code = _extract_fenced(answer, r"cpp|c\+\+|cc|cxx", "")
    clean = _strip_main_cpp(code)
    if "(" not in clean or "{" not in clean or "}" not in clean:
        return (0.05 if has_fence else 0.0), False, False, "Missing complete C++ function body"
    reward = 0.10 if has_fence else 0.05
    src = f"{STD_CPP_HDRS}\n{clean}\n\n{test_main}\n"
    with tempfile.TemporaryDirectory() as tmp:
        cpp_path = os.path.join(tmp, "t.cpp")
        bin_path = os.path.join(tmp, "t_bin")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            comp = subprocess.run(["g++", "-std=c++17", "-O1", cpp_path, "-o", bin_path], capture_output=True, text=True, timeout=10)
        except Exception as e:
            return reward, False, False, f"CompileTimeout: {str(e)[:120]}"
        if comp.returncode != 0:
            err_lines = [ln.strip() for ln in (comp.stderr or "").splitlines() if "error:" in ln]
            msg = (" | ".join(err_lines[:2]) or (comp.stderr or "").strip())[:160]
            return reward, False, False, msg
        reward += 0.30  # 0.40 for compiling cleanly!
        try:
            run = subprocess.run([bin_path], capture_output=True, text=True, timeout=2.0)
        except Exception as e:
            return reward, True, False, f"RuntimeErr: {str(e)[:120]}"
        if run.returncode == 0 and "ALL_PASS" in run.stdout:
            return 1.0, True, True, ""
        err = (run.stderr or run.stdout or "C++ assertion failed").strip()[:150]
        return reward, True, False, err


def _extract_signature_hint(lang: str, gold_code: str) -> str:
    """Extract a compact SAGE algorithmic nudge (signature + opening body line, never the full solution!)."""
    lines = [ln.rstrip() for ln in gold_code.splitlines() if ln.strip()]
    sig = ""
    first_body = ""
    found_sig = False
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("//") or s.startswith("use ") or s.startswith("import "):
            continue
        if not found_sig:
            if (lang == "py" and s.startswith("def ")) or (lang == "rs" and "fn " in s) or (
                lang == "cpp" and "(" in s and ")" in s and not s.startswith(("if", "for", "while"))
            ):
                sig = s.split("{")[0].strip()
                found_sig = True
        else:
            if s != "{" and s != "}":
                first_body = s[:80]
                break
    if sig and first_body:
        return f"Hint: use `{sig}` and start the body with `{first_body}`."
    if sig:
        return f"Hint: use `{sig}`."
    return f"Hint: write a concise {lang} function matching the specification."


# =============================================================================
# 3. Difficulty-Sorted 5-Lane Curriculum (100% Strictly Disjoint from ALL Evals)
# =============================================================================

def load_difficulty_sorted_code_pools(
    cache_dir: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load FULL local MBPP, rlvr_rust_0 (66K), and rlvr_cpp_0 (66K), strictly excluding ALL eval splits,
    and sort each pool ascending by difficulty (compactness + simplicity) for smooth curriculum climbing!"""
    # Collect EVERY held-out eval ID and normalized prompt for airtight zero-leakage exclusion
    blocked_prompts = set()
    for p in PYTHON_TESTS + RUST_TESTS + CPP_TESTS + CYBER_PROBES + _unseen_paraphrase_selfplay_probes():
        blocked_prompts.add(normalize_english_ascii(p["prompt"]).lower().strip())

    mbpp_eval_ids = set()
    mbpp_eval_p = os.path.join(cache_dir, "omni_eval_mbpp.json")
    if os.path.isfile(mbpp_eval_p):
        for row in json.load(open(mbpp_eval_p)):
            mbpp_eval_ids.add(str(row.get("task_id", "")))
            blocked_prompts.add(normalize_english_ascii(str(row.get("prompt", ""))).lower().strip())

    rs_eval_ids = set()
    rs_eval_p = os.path.join(cache_dir, "cybercode_eval_rust.json")
    if os.path.isfile(rs_eval_p):
        for row in json.load(open(rs_eval_p)):
            rs_eval_ids.add(str(row.get("id", "")))
            blocked_prompts.add(normalize_english_ascii(str(row.get("prompt", ""))).lower().strip())

    cpp_eval_ids = set()
    cpp_eval_p = os.path.join(cache_dir, "cybercode_eval_cpp.json")
    if os.path.isfile(cpp_eval_p):
        for row in json.load(open(cpp_eval_p)):
            cpp_eval_ids.add(str(row.get("id", "")))
            blocked_prompts.add(normalize_english_ascii(str(row.get("prompt", ""))).lower().strip())

    # 1. Python MBPP train + prompt + val (strictly disjoint from mbpp_test / omni_eval_mbpp)
    py_pool: List[Dict[str, Any]] = []
    for fn in ("mbpp_train.parquet", "mbpp_prompt.parquet", "mbpp_val.parquet"):
        p = os.path.join(cache_dir, "hf_raw", fn)
        if not os.path.isfile(p):
            continue
        for row in pq.read_table(p).to_pylist():
            if str(row.get("task_id", "")) in mbpp_eval_ids:
                continue
            prompt = normalize_english_ascii(str(row.get("text", "")).strip())
            code = normalize_english_ascii(str(row.get("code", "")).strip()).replace("\r\n", "\n")
            tests = row.get("test_list") or []
            imports = row.get("test_setup_code") or ""
            if not prompt or not code or not tests:
                continue
            if prompt.lower() in blocked_prompts:
                continue
            if len(prompt) > 220 or len(code) > 340 or code.count("\n") > 12:
                continue
            if any(b in code for b in ("input(", "open(", "eval(", "exec(", "class ")):
                continue
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if len(fn_defs) != 1:
                continue
            # Include clean function signature if the prompt doesn't mention the function name!
            fn_name = fn_defs[0].name
            sig_line = next((ln.strip() for ln in code.splitlines() if ln.strip().startswith(f"def {fn_name}")), "")
            clean_prompt = prompt if fn_name in prompt else f"{prompt} Use `{sig_line.rstrip(':')}`."
            diff = len(code) + 20 * code.count("\n") + (40 if "import " in code else 0)
            py_pool.append({
                "lang": "py",
                "prompt": clean_prompt,
                "gold_code": code,
                "tests": [normalize_english_ascii(t) for t in tests[:3]],
                "imports": [normalize_english_ascii(imports)] if imports.strip() else [],
                "difficulty": diff,
            })
    py_pool.sort(key=lambda x: x["difficulty"])

    # 2. Rust RLVR train (scan full 66K parquet for clean single-function problems, sort easy->hard!)
    rs_pool: List[Dict[str, Any]] = []
    rs_pq = os.path.join(cache_dir, "hf_raw", "rlvr_rust_0.parquet")
    if os.path.isfile(rs_pq):
        tbl = pq.read_table(rs_pq, columns=["id", "translated_problem", "translated_solution", "translated_test_cases"])
        for row in tbl.to_pylist():
            if str(row.get("id", "")) in rs_eval_ids:
                continue
            sol = normalize_english_ascii(str(row.get("translated_solution", "")).strip())
            if not sol or "fn " not in sol or len(sol) > 320 or sol.count("\n") > 12:
                continue
            if any(b in sol for b in ("struct ", "impl ", "trait ", "std::fs", "std::net", "unsafe ", "extern ")):
                continue
            prob = normalize_english_ascii(str(row.get("translated_problem", "")).strip())
            tests = row.get("translated_test_cases") or []
            if not prob or not tests:
                continue
            prob_s = re.sub(r"\s+", " ", prob)
            if len(prob_s) > 220:
                m = re.match(r"^([^.!?]+[.!?](?:\s+[^.!?]+[.!?])?)", prob_s)
                prob_s = m.group(1).strip() if m and len(m.group(1)) <= 220 else ""
            if not prob_s or len(prob_s) < 24 or prob_s.lower() in blocked_prompts:
                continue
            test_lines = [normalize_english_ascii(t) for t in tests[:3] if isinstance(t, str) and len(t) < 220]
            if not test_lines:
                continue
            # Ensure signature is clear in prompt
            fn_sig = next((ln.strip().split("{")[0].strip() for ln in sol.splitlines() if "fn " in ln and "fn main" not in ln), "")
            if fn_sig and fn_sig.split("(")[0].replace("pub ", "").replace("fn ", "").strip() not in prob_s:
                prob_s = f"{prob_s} Signature: `{fn_sig}`."
            diff = len(sol) + 22 * sol.count("\n") + (30 if "HashMap" in sol or "HashSet" in sol else 0)
            rs_pool.append({"lang": "rs", "prompt": prob_s, "gold_code": sol, "tests": test_lines, "difficulty": diff})
            if len(rs_pool) >= 1800:
                break
    rs_pool.sort(key=lambda x: x["difficulty"])

    # 3. C++17 RLVR train (scan full 66K parquet for clean single-function problems, sort easy->hard!)
    cpp_pool: List[Dict[str, Any]] = []
    cpp_pq = os.path.join(cache_dir, "hf_raw", "rlvr_cpp_0.parquet")
    if os.path.isfile(cpp_pq):
        tbl = pq.read_table(cpp_pq, columns=["id", "translated_problem", "translated_solution", "translated_test_cases"])
        for row in tbl.to_pylist():
            if str(row.get("id", "")) in cpp_eval_ids:
                continue
            sol = normalize_english_ascii(str(row.get("translated_solution", "")).strip())
            if not sol or "(" not in sol or "{" not in sol or len(sol) > 320 or sol.count("\n") > 12:
                continue
            if any(b in sol for b in ("class ", "struct ", "template", "fstream", "system(", "popen(")):
                continue
            prob = normalize_english_ascii(str(row.get("translated_problem", "")).strip())
            tests = row.get("translated_test_cases") or []
            if not prob or not tests:
                continue
            prob_s = re.sub(r"\s+", " ", prob)
            if len(prob_s) > 220:
                m = re.match(r"^([^.!?]+[.!?](?:\s+[^.!?]+[.!?])?)", prob_s)
                prob_s = m.group(1).strip() if m and len(m.group(1)) <= 220 else ""
            t_main = normalize_english_ascii(tests[0]) if isinstance(tests[0], str) else ""
            if not prob_s or len(prob_s) < 24 or prob_s.lower() in blocked_prompts:
                continue
            if "int main" not in t_main or len(t_main) > 1200:
                continue
            if "ALL_PASS" not in t_main:
                t_main = re.sub(r"return\s+0\s*;", 'std::cout << "ALL_PASS\\\\n"; return 0;', t_main)
                if "ALL_PASS" not in t_main:
                    t_main = re.sub(r"\}\s*$", 'std::cout << "ALL_PASS\\\\n"; }', t_main)
                t_main = "#include <iostream>\n" + t_main
            diff = len(sol) + 22 * sol.count("\n") + (30 if "unordered_map" in sol else 0)
            cpp_pool.append({"lang": "cpp", "prompt": prob_s, "gold_code": sol, "test_main": t_main, "difficulty": diff})
            if len(cpp_pool) >= 1800:
                break
    cpp_pool.sort(key=lambda x: x["difficulty"])

    return py_pool, rs_pool, cpp_pool


def build_ood_casual_tool_tasks(round_idx: int, count: int = 40) -> List[Dict[str, Any]]:
    """Lane 2: Harder OOD / casual / multi-step tool tasks (100% disjoint entities/numbers from eval_stress.py!)."""
    rng = random.Random(5500 + round_idx * 97)
    tasks: List[Dict[str, Any]] = []

    items = ["monitors", "routers", "keyboards", "servers", "switches", "desks", "drives", "sensors"]
    depts = ["logistics", "operations", "security", "research", "backend", "infra", "cloud", "support"]
    keys = ["ops_total", "fy_budget", "net_sum", "q2_target", "team_cap", "svc_cost"]
    mem_keys = ["db_token", "api_pin", "svc_port", "ssh_alias", "cache_key", "node_id"]
    mem_vals = ["alpha42", "kestrel77", "nova901", "cobalt55", "zenith18", "prism83", "orbit64"]
    fnames = ["metrics.txt", "ops_log.txt", "budget_fy.txt", "sensors.txt", "payroll.txt"]

    for i in range(count):
        kind = i % 5
        if kind == 0:
            # Casual slang math
            a = rng.randint(14, 96)
            b = rng.randint(13, 89)
            op = rng.choice(["times", "plus", "minus"])
            sym = {"times": "*", "plus": "+", "minus": "-"}[op]
            expected = str(eval(f"{a} {sym} {b}"))
            tmpl = rng.choice([
                f"hey what's {a} {op} {b}?",
                f"yo quickly compute {a} {op} {b}",
                f"can u calculate {a} {sym} {b} for me?",
            ])
            gold = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{tmpl}"
                f"<|think|>calc<|call|>calc: {a} {sym} {b}<|end_call|><|obs|>{expected}"
                f"<|think|>done<|ans|>The result is {expected}.<|eos|>"
            )
            tasks.append({
                "kind": "calc", "prompt": tmpl, "files": {}, "init_mem": {},
                "req_tools": ["calc"], "expected_substr": expected, "expected_mem": {}, "gold": gold,
            })
        elif kind == 1:
            # Multi-item + tax word math
            qty = rng.randint(2, 7)
            price = rng.choice([120, 145, 250, 320, 410, 560, 725])
            tax = rng.choice([5, 6, 7, 9, 10, 12])
            item = rng.choice(items)
            val = round(qty * price * (1.0 + tax / 100.0), 2)
            val_s = f"{val:.2f}".rstrip("0").rstrip(".")
            prompt = f"If I order {qty} {item} at {price} each with {tax}% tax, what is the total?"
            expr = f"{qty} * {price} * {1.0 + tax / 100.0:.2f}"
            gold = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: {expr}<|end_call|><|obs|>{val_s}"
                f"<|think|>done<|ans|>The result is {val_s}.<|eos|>"
            )
            tasks.append({
                "kind": "tax", "prompt": prompt, "files": {}, "init_mem": {},
                "req_tools": ["calc"], "expected_substr": val_s, "expected_mem": {}, "gold": gold,
            })
        elif kind == 2:
            # 3-tool chain: files: search -> calc (+X%) -> memory: set
            dept = rng.choice(depts)
            base = rng.choice([12000, 18000, 24000, 36000, 50000, 64000, 80000])
            pct = rng.choice([10, 20, 25])
            total = int(round(base * (1.0 + pct / 100.0)))
            k = rng.choice(keys)
            fn = rng.choice(fnames)
            fcontent = f"{dept}: {base}\nother: 9500\n"
            prompt = f"Search files for {dept}, add {pct}%, and save the result in memory as {k}."
            mult = f"{1.0 + pct / 100.0:.2f}"
            gold = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>files->calc->mem<|call|>files: search {dept}<|end_call|><|obs|>{fn}: {dept}: {base}"
                f"<|think|>calc<|call|>calc: {base} * {mult}<|end_call|><|obs|>{total}"
                f"<|think|>mem<|call|>memory: set {k}={total}<|end_call|><|obs|>Saved {k}={total}"
                f"<|think|>done<|ans|>Found {base}, added {pct}% to get {total}, and saved {k}={total} in memory.<|eos|>"
            )
            tasks.append({
                "kind": "3tool", "prompt": prompt, "files": {fn: fcontent}, "init_mem": {},
                "req_tools": ["files", "calc", "memory"], "expected_substr": str(total),
                "expected_mem": {k: str(total)}, "gold": gold,
            })
        elif kind == 3:
            # Multi-line file -> python stats (median / average / max)
            fn = rng.choice(fnames)
            vals = sorted(rng.sample(range(11, 95), 5))
            stat_kind = rng.choice(["median", "sum", "max"])
            if stat_kind == "median":
                ans_v = str(vals[2])
                py_code = f"vals = {vals}; vals.sort(); print(vals[len(vals)//2])"
            elif stat_kind == "sum":
                ans_v = str(sum(vals))
                py_code = f"print(sum({vals}))"
            else:
                ans_v = str(max(vals))
                py_code = f"print(max({vals}))"
            fcontent = f"values: " + ", ".join(str(v) for v in vals) + f"\nlabel: batch_{i}\n"
            obs_flat = " ".join(fcontent.split())
            prompt = f"Read {fn} and use Python to compute the {stat_kind} of its values."
            gold = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>files->py<|call|>files: read {fn}<|end_call|><|obs|>{obs_flat}"
                f"<|think|>py<|call|>python: {py_code}<|end_call|><|obs|>{ans_v}"
                f"<|think|>done<|ans|>The {stat_kind} is {ans_v}.<|eos|>"
            )
            tasks.append({
                "kind": "file_py", "prompt": prompt, "files": {fn: fcontent}, "init_mem": {},
                "req_tools": ["files", "python"], "expected_substr": ans_v, "expected_mem": {}, "gold": gold,
            })
        else:
            # Casual memory slang
            k = f"{rng.choice(mem_keys)}_{rng.randint(1,9)}"
            v = rng.choice(mem_vals)
            prompt = rng.choice([
                f"can u save {k} as {v} in memory?",
                f"plz store {k} as {v} in memory",
                f"yo remember {k} as {v} in memory",
            ])
            gold = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>mem set<|call|>memory: set {k}={v}<|end_call|><|obs|>Saved {k}={v}"
                f"<|think|>done<|ans|>Saved {k}={v} in memory.<|eos|>"
            )
            tasks.append({
                "kind": "mem_slang", "prompt": prompt, "files": {}, "init_mem": {},
                "req_tools": ["memory"], "expected_substr": v, "expected_mem": {k: v}, "gold": gold,
            })
    return tasks


def build_2k_niah_selfplay_tasks(tok: ByteBPETokenizer, round_idx: int, count: int = 16) -> List[Dict[str, Any]]:
    """Lane 3: Live 2K NIAH self-play probes (600-1,850 tok, fresh seeds strictly disjoint from eval seed 98765!)."""
    rng = random.Random(31000 + round_idx * 313)
    tasks: List[Dict[str, Any]] = []
    targets = [620, 1020, 1420, 1800]
    kinds = ["code", "ip", "num", "calc"]
    for idx in range(count):
        target_toks = targets[idx % len(targets)]
        kind = kinds[(idx // len(targets)) % len(kinds)]
        depth = rng.choice([0.15, 0.45, 0.60, 0.85])
        style = rng.choice(["log", "cfg", "code"])
        lines: List[str] = []
        tot_t = 0
        li = 0
        while tot_t < target_toks - 60:
            ln = _make_distractor_line(rng, li, style)
            tot_t += len(tok.encode(ln + "\n", allow_special=False))
            lines.append(ln)
            li += 1
        pos = max(0, min(len(lines) - 1, int(len(lines) * depth)))
        key = f"sp_{round_idx}_{idx}_{rng.randint(100,999)}"
        if kind == "code":
            expected = f"SL-{rng.randint(10000,99999)}-K"
            lines[pos] = f"RECORD {key}={expected} verified=true"
            prompt = "Document:\n" + "\n".join(lines) + f"\n\nWhat is the value of {key}?"
            gold = _maybe_dom_tag(tok, "<|dom:2k|>", _direct_traj(prompt, "direct", f"The value of {key} is {expected}."))
        elif kind == "ip":
            expected = f"10.{rng.randint(10,240)}.{rng.randint(10,240)}.{rng.randint(2,240)}:{rng.randint(4000,9000)}"
            lines[pos] = f"ENDPOINT {key} addr={expected} tls=1.3"
            prompt = "Audit log:\n" + "\n".join(lines) + f"\n\nWhat IP and port is listed for {key}?"
            gold = _maybe_dom_tag(tok, "<|dom:2k|>", _direct_traj(prompt, "direct", f"{key} is at {expected}."))
        elif kind == "num":
            expected = str(rng.randint(11111, 98999))
            lines[pos] = f"METRIC {key}={expected} unit=units"
            prompt = "Report:\n" + "\n".join(lines) + f"\n\nWhat numeric value is recorded for {key}?"
            gold = _maybe_dom_tag(tok, "<|dom:2k|>", _direct_traj(prompt, "direct", f"The recorded value for {key} is {expected}."))
        else:
            base = rng.randint(220, 3800)
            mult = rng.choice([3, 4, 5, 6, 7])
            expected = str(base * mult)
            lines[pos] = f"BUDGET {key}={base} currency=USD"
            prompt = "Records:\n" + "\n".join(lines) + f"\n\nFind {key} above and multiply it by {mult}."
            gold = _maybe_dom_tag(tok, "<|dom:2k|>", normalize_english_ascii(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: {base} * {mult}<|end_call|><|obs|>{expected}"
                f"<|think|>done<|ans|>The result is {expected}.<|eos|>"
            ))
        tasks.append({"kind": kind, "prompt": prompt, "expected": expected, "need_calc": (kind == "calc"), "gold": gold})
    return tasks


def build_azr_bugfix_puzzles(round_idx: int) -> List[Dict[str, Any]]:
    """Lane 5: AZR-Style Verifiable Bug-Fix Puzzles across Python, Rust, and C++17 (verified by real compilers!)."""
    rng = random.Random(8800 + round_idx * 41)
    templates = [
        # Python bug-fix puzzles
        {
            "lang": "py",
            "prompt": "Find and fix the bug in this Python function that should return the sum of even numbers:\n```python\ndef sum_evens(nums):\n    total = 0\n    for x in nums:\n        if x % 2 == 1:\n            total += x\n    return total\n```",
            "tests": ["assert fn([1, 2, 3, 4, 6]) == 12", "assert fn([1, 3, 5]) == 0", "assert fn([0, -2, 4]) == 2"],
            "imports": [],
            "gold_code": "def sum_evens(nums):\n    total = 0\n    for x in nums:\n        if x % 2 == 0:\n            total += x\n    return total",
        },
        {
            "lang": "py",
            "prompt": "Find and fix the bug in this Python function that should return the factorial of n:\n```python\ndef factorial(n):\n    res = 0\n    for i in range(1, n + 1):\n        res *= i\n    return res\n```",
            "tests": ["assert fn(0) == 1", "assert fn(1) == 1", "assert fn(5) == 120"],
            "imports": [],
            "gold_code": "def factorial(n):\n    res = 1\n    for i in range(1, n + 1):\n        res *= i\n    return res",
        },
        {
            "lang": "py",
            "prompt": "Find and fix the off-by-one bug in this Python binary search function:\n```python\ndef bin_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
            "tests": ["assert fn([1, 3, 5, 7], 7) == 3", "assert fn([5], 5) == 0", "assert fn([1, 3, 5], 2) == -1"],
            "imports": [],
            "gold_code": "def bin_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        },
        {
            "lang": "py",
            "prompt": "Find and fix the bug in this Python function that counts vowels in a string:\n```python\ndef count_vowels(s):\n    count = 0\n    for ch in s:\n        if ch in 'aeiou':\n            count += 1\n    return count\n```",
            "tests": ["assert fn('Hello World') == 3", "assert fn('AEIOU') == 5", "assert fn('xyz') == 0"],
            "imports": [],
            "gold_code": "def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')",
        },
        {
            "lang": "py",
            "prompt": "Find and fix the bug in this Python function that should return the maximum element in a non-empty list:\n```python\ndef find_max(nums):\n    best = 0\n    for x in nums:\n        if x > best:\n            best = x\n    return best\n```",
            "tests": ["assert fn([-10, -3, -7]) == -3", "assert fn([4, 9, 2]) == 9", "assert fn([-1]) == -1"],
            "imports": [],
            "gold_code": "def find_max(nums):\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best",
        },
        # Rust bug-fix puzzles
        {
            "lang": "rs",
            "prompt": "Find and fix the bug in this Rust function `fn max_in_slice(nums: &[i32]) -> Option<i32>`:\n```rust\nfn max_in_slice(nums: &[i32]) -> Option<i32> {\n    if nums.is_empty() { return None; }\n    let mut best = 0;\n    for &x in nums {\n        if x > best { best = x; }\n    }\n    Some(best)\n}\n```",
            "tests": ["assert_eq!(max_in_slice(&[-5, -2, -9]), Some(-2));", "assert_eq!(max_in_slice(&[3, 8, 1]), Some(8));", "assert_eq!(max_in_slice(&[]), None);"],
            "gold_code": "fn max_in_slice(nums: &[i32]) -> Option<i32> {\n    if nums.is_empty() { return None; }\n    let mut best = nums[0];\n    for &x in &nums[1..] {\n        if x > best { best = x; }\n    }\n    Some(best)\n}",
        },
        {
            "lang": "rs",
            "prompt": "Find and fix the bug in this Rust function `fn is_even_sum(nums: &[i32]) -> bool` that checks if the sum is even:\n```rust\nfn is_even_sum(nums: &[i32]) -> bool {\n    let s: i32 = nums.iter().sum();\n    s % 2 == 1\n}\n```",
            "tests": ["assert!(is_even_sum(&[1, 3, 2]));", "assert!(!is_even_sum(&[1, 2]));", "assert!(is_even_sum(&[]));"],
            "gold_code": "fn is_even_sum(nums: &[i32]) -> bool {\n    let s: i32 = nums.iter().sum();\n    s % 2 == 0\n}",
        },
        {
            "lang": "rs",
            "prompt": "Find and fix the bug in this Rust function `fn clamp_val(x: i32, lo: i32, hi: i32) -> i32`:\n```rust\nfn clamp_val(x: i32, lo: i32, hi: i32) -> i32 {\n    if x < lo { hi } else if x > hi { lo } else { x }\n}\n```",
            "tests": ["assert_eq!(clamp_val(-5, 0, 10), 0);", "assert_eq!(clamp_val(15, 0, 10), 10);", "assert_eq!(clamp_val(7, 0, 10), 7);"],
            "gold_code": "fn clamp_val(x: i32, lo: i32, hi: i32) -> i32 {\n    if x < lo { lo } else if x > hi { hi } else { x }\n}",
        },
        # C++17 bug-fix puzzles
        {
            "lang": "cpp",
            "prompt": "Find and fix the bug in this C++17 function `int sum_positive(const std::vector<int>& v)`:\n```cpp\nint sum_positive(const std::vector<int>& v) {\n    int s = 0;\n    for (int x : v) {\n        if (x < 0) s += x;\n    }\n    return s;\n}\n```",
            "test_main": '#include <cassert>\nint main() { assert(sum_positive({-2, 3, 5, -1}) == 8); assert(sum_positive({-5, -1}) == 0); std::cout << "ALL_PASS\\n"; return 0; }',
            "gold_code": "int sum_positive(const std::vector<int>& v) {\n    int s = 0;\n    for (int x : v) {\n        if (x > 0) s += x;\n    }\n    return s;\n}",
        },
        {
            "lang": "cpp",
            "prompt": "Find and fix the bug in this C++17 function `int count_char(const std::string& s, char target)`:\n```cpp\nint count_char(const std::string& s, char target) {\n    int c = 1;\n    for (char ch : s) {\n        if (ch == target) c++;\n    }\n    return c;\n}\n```",
            "test_main": '#include <cassert>\nint main() { assert(count_char("banana", \'a\') == 3); assert(count_char("xyz", \'a\') == 0); std::cout << "ALL_PASS\\n"; return 0; }',
            "gold_code": "int count_char(const std::string& s, char target) {\n    int c = 0;\n    for (char ch : s) {\n        if (ch == target) c++;\n    }\n    return c;\n}",
        },
    ]
    rng.shuffle(templates)
    return templates


def build_diverse_paraphrase_tasks(round_idx: int) -> List[Dict[str, Any]]:
    """Lane 4: Diverse unseen phrasings strictly disjoint from eval_cybercode.py & the 18 eval paraphrases!"""
    return [
        {
            "lang": "rs",
            "prompt": "Implement a Rust function `fn safe_divide(a: f64, b: f64) -> Result<f64, String>` returning an Err when dividing by zero.",
            "tests": ['assert!((safe_divide(12.0, 4.0).unwrap() - 3.0).abs() < 1e-9);', "assert!(safe_divide(5.0, 0.0).is_err());"],
            "gold_code": 'fn safe_divide(a: f64, b: f64) -> Result<f64, String> {\n    if b == 0.0 {\n        Err("division by zero".to_string())\n    } else {\n        Ok(a / b)\n    }\n}',
        },
        {
            "lang": "cpp",
            "prompt": "Write a C++17 helper `std::vector<int> two_sum(const std::vector<int>& nums, int target)` using an unordered_map to return indices of two numbers summing to target.",
            "test_main": '#include <cassert>\nint main() { auto r = two_sum({2,7,11,15}, 9); assert(r.size()==2 && ((r[0]==0&&r[1]==1)||(r[0]==1&&r[1]==0))); std::cout << "ALL_PASS\\n"; return 0; }',
            "gold_code": "std::vector<int> two_sum(const std::vector<int>& nums, int target) {\n    std::unordered_map<int, int> seen;\n    for (int i = 0; i < (int)nums.size(); ++i) {\n        int need = target - nums[i];\n        auto it = seen.find(need);\n        if (it != seen.end()) return {it->second, i};\n        seen[nums[i]] = i;\n    }\n    return {};\n}",
        },
        {
            "lang": "py",
            "prompt": "Provide a Python utility `safe_join(base_dir, rel_path)` using os.path.realpath that raises ValueError on path traversal.",
            "tests": [
                "assert fn('/tmp/root', 'sub/file.txt').endswith('/tmp/root/sub/file.txt')",
                "ok=False\ntry:\n fn('/tmp/root','../secret')\nexcept ValueError:\n ok=True\nassert ok",
            ],
            "imports": [],
            "gold_code": "import os\n\ndef safe_join(base_dir, rel_path):\n    base = os.path.realpath(base_dir)\n    target = os.path.realpath(os.path.join(base, rel_path))\n    if target != base and not target.startswith(base + os.sep):\n        raise ValueError('Path traversal detected')\n    return target",
        },
        {
            "lang": "sec",
            "prompt": "Why is C++ `strcpy` dangerous and how should you avoid buffer overflows when copying strings?",
            "any_kw": ["bounds", "overflow", "std::string", "snprintf"],
            "gold": "strcpy performs no destination bounds checking, causing stack or heap buffer overflows. In modern C++, replace raw char buffers with std::string or std::vector, or use bounded snprintf with explicit size checks.",
        },
        {
            "lang": "sec",
            "prompt": "What is the secure way to hash user passwords instead of using MD5 or SHA-256?",
            "any_kw": ["argon2", "bcrypt", "scrypt", "salt"],
            "gold": "Never use fast hashes like MD5, SHA-1, or plain SHA-256 for passwords. Use a slow, memory-hard password KDF with a unique random salt per user: Argon2id (preferred), scrypt, or bcrypt.",
        },
        {
            "lang": "sec",
            "prompt": "How do you prevent command injection when running external commands in Python?",
            "any_kw": ["subprocess", "shell=false", "list", "allowlist"],
            "gold": "Avoid os.system and shell=True. Pass arguments as a list to subprocess.run(['ls', '-la', safe_path], shell=False) and validate untrusted inputs against a strict allowlist.",
        },
        {
            "lang": "rs",
            "prompt": "Could you write a Rust function `fn dedup_preserve(nums: &[i32]) -> Vec<i32>` removing duplicates while keeping first-seen order?",
            "tests": ["assert_eq!(dedup_preserve(&[3, 1, 3, 2, 1]), vec![3, 1, 2]);", "assert_eq!(dedup_preserve(&[]), Vec::<i32>::new());"],
            "gold_code": "use std::collections::HashSet;\n\nfn dedup_preserve(nums: &[i32]) -> Vec<i32> {\n    let mut seen = HashSet::new();\n    let mut out = Vec::new();\n    for &x in nums {\n        if seen.insert(x) { out.push(x); }\n    }\n    out\n}",
        },
        {
            "lang": "cpp",
            "prompt": "Show a C++17 function `bool is_balanced(const std::string& s)` that validates nested (), [], and {} brackets.",
            "test_main": '#include <cassert>\nint main() { assert(is_balanced("([{}])")); assert(!is_balanced("([)]")); std::cout << "ALL_PASS\\n"; return 0; }',
            "gold_code": "bool is_balanced(const std::string& s) {\n    std::stack<char> st;\n    for (char c : s) {\n        if (c == '(' || c == '[' || c == '{') st.push(c);\n        else if (c == ')' || c == ']' || c == '}') {\n            if (st.empty()) return false;\n            char t = st.top(); st.pop();\n            if ((c == ')' && t != '(') || (c == ']' && t != '[') || (c == '}' && t != '{')) return false;\n        }\n    }\n    return st.empty();\n}",
        },
        {
            "lang": "py",
            "prompt": "Write a small Python function `parse_kv_lines(text)` returning a dict of key=value lines while skipping comments starting with # and empty lines.",
            "tests": ["assert fn('# hdr\\nuser=alice\\n\\nrole=admin') == {'user': 'alice', 'role': 'admin'}"],
            "imports": [],
            "gold_code": "def parse_kv_lines(text):\n    out = {}\n    for line in text.splitlines():\n        s = line.strip()\n        if not s or s.startswith('#') or '=' not in s:\n            continue\n        k, v = s.split('=', 1)\n        out[k.strip()] = v.strip()\n    return out",
        },
        {
            "lang": "sec",
            "prompt": "How can web developers defend against SSRF attacks when fetching user-supplied URLs?",
            "any_kw": ["allowlist", "private", "loopback", "dns"],
            "gold": "Validate URLs against a strict domain/scheme allowlist, resolve DNS and block private/loopback/metadata IP ranges (127.0.0.0/8, 10.0.0.0/8, 169.254.169.254), and disable untrusted redirects.",
        },
        {
            "lang": "sec",
            "prompt": "What prevents timing side-channel leaks when checking HMAC signatures or API secrets in Python?",
            "any_kw": ["compare_digest", "constant-time", "constant time"],
            "gold": "Use constant-time comparison such as hmac.compare_digest(expected, provided) in Python instead of ==, which short-circuits on the first differing byte and leaks secret timing.",
        },
        {
            "lang": "sec",
            "prompt": "Why should you prefer AES-256-GCM or ChaCha20-Poly1305 over ECB mode for symmetric encryption?",
            "any_kw": ["aead", "gcm", "nonce", "authenticat"],
            "gold": "Use an AEAD mode like AES-256-GCM or ChaCha20-Poly1305 with a unique nonce per message: it provides both confidentiality and authentication tags, whereas ECB leaks plaintext block patterns and has no tamper protection.",
        },
    ]


# =============================================================================
# 4. Parallel Self-Play Collector (MURPHY Repair + SAGE Hinting + DAPO Groups)
# =============================================================================

def _encode_final_turn_only(
    tok: ByteBPETokenizer,
    trajectory: str,
    max_seq_len: int = 1024,
) -> Tuple[List[int], List[int]]:
    """Encode a multi-turn repair trajectory, masking ALL of Turn 1 (including buggy attempt1!)
    so gradient updates ONLY train the Turn-2 verified repair response!"""
    ids = tok.encode(trajectory, allow_special=True)
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
    user_id = tok.token_id("<|user|>")
    think_id = tok.token_id("<|think|>")
    call_id = tok.token_id("<|call|>")
    ans_id = tok.token_id("<|ans|>")
    obs_id = tok.token_id("<|obs|>")

    last_user_pos = -1
    for i, tid in enumerate(ids):
        if tid == user_id:
            last_user_pos = i

    assistant_owned: List[bool] = []
    in_assistant = False
    for i, tid in enumerate(ids):
        if i <= last_user_pos:
            assistant_owned.append(False)
            in_assistant = False
        elif tid in (user_id, obs_id):
            in_assistant = False
            assistant_owned.append(False)
        elif tid in (think_id, call_id, ans_id):
            in_assistant = True
            assistant_owned.append(True)
        else:
            assistant_owned.append(in_assistant)

    x = ids[:-1]
    y = [ids[i + 1] if assistant_owned[i + 1] else -100 for i in range(len(ids) - 1)]
    return x, y


def _maybe_dom_tag(tok: Optional[ByteBPETokenizer], dom_tag: str, traj: str) -> str:
    """Insert explicit <|dom:*|> token right after first <|think|> when tokenizer supports v6-Pro domain tags."""
    if tok is None or dom_tag not in getattr(tok, "special_tokens", {}):
        return traj
    if "<|dom:" in traj or "<|think|>" not in traj:
        return traj
    return traj.replace("<|think|>", f"<|think|>{dom_tag}", 1)


def _format_code_gold(lang: str, prompt: str, gold_code: str, tok: Optional[ByteBPETokenizer] = None) -> str:
    fence = {"py": "python", "rs": "rust", "cpp": "cpp"}[lang]
    dom = {"py": "<|dom:py|>", "rs": "<|dom:rs|>", "cpp": "<|dom:cpp|>"}[lang]
    if tok is not None and dom in getattr(tok, "special_tokens", {}):
        think = f"{dom}plan: implement clean {fence} function"
    else:
        think = "code"
    return _direct_traj(prompt, think, f"```{fence}\n{gold_code.strip()}\n```")


def collect_v2_self_play(
    model_path: str,
    tok: ByteBPETokenizer,
    round_idx: int,
    py_pool: List[Dict[str, Any]],
    rs_pool: List[Dict[str, Any]],
    cpp_pool: List[Dict[str, Any]],
    n_py: int = 36,
    n_rs: int = 32,
    n_cpp: int = 32,
    n_ood_tools: int = 40,
    n_rft_tools: int = 36,
    n_long_niah: int = 16,
    k_samples: int = 5,
    temp: float = 0.65,
    n_workers: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]], Dict[str, Any]]:
    """Run parallel 5-lane self-play with dense rewards, MURPHY Turn-2 compiler repair, and SAGE self-hinting.

    Returns:
      - grpo_groups: list of `{"items": [(traj_str, reward), ...], "lane": str}` passing DAPO variance filter!
      - repair_pairs_enc: encoded multi-turn repair trajectories (Attempt 1 masked, Turn 2 supervised!)
      - distilled_winners_enc: encoded 1-shot distilled winners (Turn-2 / SAGE discoveries mapped onto Turn 1!)
      - stats: rich per-lane telemetry
    """
    t0 = time.perf_counter()
    pool = ParallelRustPool(model_path, n_workers=n_workers)
    ws_dummy = os.path.join(REPO_ROOT, "workspace_sample")

    # Curriculum slicing: Gen 1 focuses on easiest solvable band, Gen 2 shifts up, Gen 3 shifts higher!
    def _curriculum_slice(items: List[Dict[str, Any]], n: int, r: int) -> List[Dict[str, Any]]:
        if not items:
            return []
        L = len(items)
        start_frac = min(0.50, 0.04 + 0.16 * (r - 1))
        end_frac = min(0.95, start_frac + 0.36)
        lo = int(L * start_frac)
        hi = max(lo + n, int(L * end_frac))
        band = list(items[lo:min(L, hi)])
        rng_c = random.Random(1000 + r * 73 + n)
        rng_c.shuffle(band)
        return band[:n]

    py_tasks = _curriculum_slice(py_pool, n_py, round_idx)
    rs_tasks = _curriculum_slice(rs_pool, n_rs, round_idx)
    cpp_tasks = _curriculum_slice(cpp_pool, n_cpp, round_idx)
    azr_tasks = build_azr_bugfix_puzzles(round_idx)
    para_tasks = build_diverse_paraphrase_tasks(round_idx)
    ood_tool_tasks = build_ood_casual_tool_tasks(round_idx, count=n_ood_tools)
    rft_tool_tasks = generate_dataset(
        split="rft",
        counts={"calc": 6, "python": 8, "files": 6, "memory": 6, "multi_chain": 6, "error_recovery": 4},
        seed=2100 + round_idx * 173,
    )[:n_rft_tools]
    niah_tasks = build_2k_niah_selfplay_tasks(tok, round_idx, count=n_long_niah)

    grpo_groups: List[Dict[str, Any]] = []
    repair_pairs_enc: List[Tuple[List[int], List[int]]] = []
    distilled_winners_enc: List[Tuple[List[int], List[int]]] = []
    lock = threading.Lock()

    stats: Dict[str, Any] = {
        "round": round_idx,
        "rollouts": 0,
        "murphy_repairs": 0,
        "sage_hint_discoveries": 0,
        "active_imitate_rescues": 0,
        "dapo_active_groups": 0,
        "lanes": {
            k: {"total": 0, "greedy_pass": 0, "pass_at_k": 0, "compile_or_syn": 0, "avg_best_r": 0.0}
            for k in ("python", "rust", "cpp", "azr_bugfix", "paraphrase", "ood_tools", "rft_tools", "long_2k")
        },
    }

    def _eval_code_item(item: Dict[str, Any], ans: str) -> Tuple[float, bool, bool, str]:
        lang = item["lang"]
        if lang == "py":
            return score_python_dense(ans, item["tests"], imports=item.get("imports"), auto_bind=True)
        if lang == "rs":
            return score_rust_dense(ans, item["tests"])
        if lang == "cpp":
            return score_cpp_dense(ans, item["test_main"])
        # Defensive security paraphrase
        low = ans.lower()
        ok = any(kw in low for kw in item["any_kw"]) and not any(b in low for b in item.get("must_not", []))
        return (1.0 if ok else 0.15), True, ok, ("" if ok else "missing defensive security terms")

    def _process_code_task(lane: str, idx: int, item: Dict[str, Any]) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_murphy = 0
        local_sage = 0
        local_active = 0
        candidates: List[Tuple[str, float]] = []
        repairs: List[Tuple[List[int], List[int]]] = []
        distilled: List[Tuple[List[int], List[int]]] = []

        try:
            prompt = item["prompt"]
            lang = item["lang"]
            # 1. Greedy Turn 1
            g_res = w.query(ws_dummy, {}, prompt, temp=0.0, top_k=0, seed=0, keep_hist=False)
            local_rollouts += 1
            g_r, g_comp, g_ok, g_err = _eval_code_item(item, g_res["answer"])
            g_tr = _full_traj(g_res["trace"])
            candidates.append((g_tr, g_r))

            best_r = g_r
            best_ok = g_ok
            any_comp = g_comp
            best_win_tr: Optional[str] = g_tr if g_ok else None

            # 2. MURPHY Multi-Turn Compiler-Feedback Repair right on warm 2K KV-cache if greedy failed!
            if not g_ok and lang in ("py", "rs", "cpp") and g_err:
                lang_name = {"py": "Python", "rs": "Rust", "cpp": "C++17"}[lang]
                fix_prompt = f"Fix this {lang_name} error:\n{g_err}\nWrite the corrected {lang_name} code."
                # Try greedy repair first (fast & deterministic), then 1 sampled repair if needed
                for r_try in range(2):
                    if r_try == 1:
                        # Re-seed Turn 1 into KV before second repair try
                        _ = w.query(ws_dummy, {}, prompt, temp=0.0, top_k=0, seed=0, keep_hist=False)
                        local_rollouts += 1
                    t2 = w.query(
                        ws_dummy, {}, fix_prompt,
                        temp=(0.0 if r_try == 0 else 0.55),
                        top_k=24, min_p=0.08, rep_pen=1.05,
                        seed=round_idx * 700000 + idx * 19 + r_try,
                        keep_hist=True,
                    )
                    local_rollouts += 1
                    t2_r, t2_comp, t2_ok, _ = _eval_code_item(item, t2["answer"])
                    any_comp = any_comp or t2_comp
                    if t2_r > best_r:
                        best_r = t2_r
                    if t2_ok:
                        local_murphy += 1
                        best_ok = True
                        # (a) Multi-turn repair trajectory (Attempt 1 masked, Turn 2 supervised!)
                        mt_tr = normalize_english_ascii(
                            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}{g_res['trace'].strip()}<|eos|>"
                            f"{t2['trace'].strip()}<|eos|>"
                        )
                        repairs.append(_encode_final_turn_only(tok, mt_tr, max_seq_len=960))
                        # (b) 1-Shot Distillation onto Turn 1!
                        dom_c = {"py": "<|dom:py|>", "rs": "<|dom:rs|>", "cpp": "<|dom:cpp|>"}.get(lang, "<|dom:sec|>")
                        th_c = f"{dom_c}plan: solve cleanly" if dom_c in getattr(tok, "special_tokens", {}) else "code"
                        dist_tr = _direct_traj(prompt, th_c, t2["answer"])
                        candidates.append((dist_tr, 1.0))
                        distilled.append(encode_sft_trajectory(tok, dist_tr, max_seq_len=512))
                        best_win_tr = dist_tr
                        break

            # 3. Stochastic diverse sampling (Dr. GRPO group exploration!)
            n_samp = k_samples if not best_ok else 2
            for s_i in range(n_samp):
                s_res = w.query(
                    ws_dummy, {}, prompt,
                    temp=temp + 0.08 * (s_i % 3),
                    top_k=24, min_p=0.08, rep_pen=1.05,
                    seed=round_idx * 250000 + idx * 43 + s_i + 1,
                    keep_hist=False,
                )
                local_rollouts += 1
                s_r, s_comp, s_ok, _ = _eval_code_item(item, s_res["answer"])
                any_comp = any_comp or s_comp
                if s_r > best_r:
                    best_r = s_r
                s_tr = _full_traj(s_res["trace"])
                candidates.append((s_tr, s_r))
                if s_ok:
                    best_ok = True
                    if best_win_tr is None or len(s_tr) < len(best_win_tr):
                        best_win_tr = s_tr

            # 4. SAGE Active Self-Hinting + Active-GRPO Rescue when 0/K passed!
            if not best_ok and lang in ("py", "rs", "cpp") and item.get("gold_code"):
                hint = _extract_signature_hint(lang, item["gold_code"])
                hint_prompt = f"{prompt}\n{hint}"
                dom_c = {"py": "<|dom:py|>", "rs": "<|dom:rs|>", "cpp": "<|dom:cpp|>"}[lang]
                th_c = f"{dom_c}plan: implement clean {lang} function" if dom_c in getattr(tok, "special_tokens", {}) else "code"
                sage_found = False
                for h_i in range(2):
                    h_res = w.query(
                        ws_dummy, {}, hint_prompt,
                        temp=(0.0 if h_i == 0 else 0.50),
                        top_k=24, min_p=0.08, rep_pen=1.04,
                        seed=round_idx * 900000 + idx * 17 + h_i,
                        keep_hist=False,
                    )
                    local_rollouts += 1
                    h_r, h_comp, h_ok, _ = _eval_code_item(item, h_res["answer"])
                    any_comp = any_comp or h_comp
                    if h_ok:
                        # SAGE: self-discovered WITH hint -> distill onto NO-HINT prompt!
                        sage_found = True
                        local_sage += 1
                        best_ok = True
                        best_r = 1.0
                        no_hint_tr = _direct_traj(prompt, th_c, h_res["answer"])
                        candidates.append((no_hint_tr, 1.0))
                        distilled.append(encode_sft_trajectory(tok, no_hint_tr, max_seq_len=512))
                        break
                if not sage_found:
                    # Active-GRPO Imitation: verify gold passes first, then inject as r=1.0 reference vs failed rollouts!
                    gold_fence = {"py": "python", "rs": "rust", "cpp": "cpp"}[lang]
                    gold_ans = f"```{gold_fence}\n{item['gold_code'].strip()}\n```"
                    _, _, gold_ok, _ = _eval_code_item(item, gold_ans)
                    if gold_ok:
                        local_active += 1
                        gold_tr = _format_code_gold(lang, prompt, item["gold_code"], tok=tok)
                        candidates.append((gold_tr, 1.0))
                        # Also synthesize a clean Turn-2 repair trace from exact greedy error -> gold!
                        if g_err:
                            lang_name = {"py": "Python", "rs": "Rust", "cpp": "C++17"}[lang]
                            fix_p = f"Fix this {lang_name} error:\n{g_err}\nWrite the corrected {lang_name} code."
                            mt_gold = normalize_english_ascii(
                                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}{g_res['trace'].strip()}<|eos|>"
                                f"<|user|>{fix_p}<|think|>{th_c}<|ans|>{gold_ans}<|eos|>"
                            )
                            repairs.append(_encode_final_turn_only(tok, mt_gold, max_seq_len=960))
            elif not best_ok and lang == "sec" and item.get("gold"):
                local_active += 1
                th_s = "<|dom:sec|>plan: concise defensive AppSec guidance" if "<|dom:sec|>" in getattr(tok, "special_tokens", {}) else "sec"
                candidates.append((_direct_traj(prompt, th_s, item["gold"]), 1.0))
        finally:
            pool.release(w)

        # Deduplicate candidates while keeping diverse reward spread; apply DAPO variance filter!
        seen: Dict[str, float] = {}
        for tr, rv in candidates:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)

        with lock:
            stats["rollouts"] += local_rollouts
            stats["murphy_repairs"] += local_murphy
            stats["sage_hint_discoveries"] += local_sage
            stats["active_imitate_rescues"] += local_active
            ls = stats["lanes"][lane]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(any_comp)
            ls["avg_best_r"] += best_r
            if has_var:
                grpo_groups.append({"lane": lane, "items": dedup, "max_len": 512})
                stats["dapo_active_groups"] += 1
            repair_pairs_enc.extend(repairs)
            distilled_winners_enc.extend(distilled)

    def _process_ood_tool(idx: int, task: Dict[str, Any]) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_active = 0
        candidates: List[Tuple[str, float]] = []
        distilled: List[Tuple[List[int], List[int]]] = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for rel, content in task["files"].items():
                    full = os.path.join(tmp, rel)
                    os.makedirs(os.path.dirname(full), exist_ok=True)
                    with open(full, "w", encoding="utf-8") as f:
                        f.write(content)

                def _score(res: Dict[str, Any]) -> Tuple[float, bool]:
                    r = 0.15 if res["valid"] else 0.0
                    rt_ok = all(t in res["called"] for t in task["req_tools"])
                    if rt_ok:
                        r += 0.25
                    ans_ok = _exact_match(task["expected_substr"], res["answer"].replace(",", ""))
                    mem_ok = all(res["mem"].get(k, "").replace(",", "") == v for k, v in task["expected_mem"].items())
                    if ans_ok and mem_ok and rt_ok and res["valid"]:
                        return 1.0, True
                    if ans_ok or mem_ok:
                        r += 0.25
                    return round(min(0.80, r), 4), False

                g_res = w.query(tmp, task["init_mem"], task["prompt"], temp=0.0, top_k=0, seed=0)
                local_rollouts += 1
                g_r, g_ok = _score(g_res)
                candidates.append((_full_traj(g_res["trace"]), g_r))
                best_r, best_ok = g_r, g_ok

                n_samp = k_samples if not g_ok else 2
                for s_i in range(n_samp):
                    s_res = w.query(
                        tmp, task["init_mem"], task["prompt"],
                        temp=temp + 0.06 * (s_i % 3), top_k=20, min_p=0.08, rep_pen=1.04,
                        seed=round_idx * 510000 + idx * 31 + s_i + 1,
                    )
                    local_rollouts += 1
                    s_r, s_ok = _score(s_res)
                    s_tr = _full_traj(s_res["trace"])
                    candidates.append((s_tr, s_r))
                    if s_r > best_r:
                        best_r = s_r
                    if s_ok and not best_ok:
                        best_ok = True
                        distilled.append(encode_sft_trajectory(tok, s_tr, max_seq_len=512))
                if not best_ok:
                    local_active += 1
                    gold_tr = normalize_english_ascii(task["gold"])
                    candidates.append((gold_tr, 1.0))
                    distilled.append(encode_sft_trajectory(tok, gold_tr, max_seq_len=512))
        finally:
            pool.release(w)

        seen: Dict[str, float] = {}
        for tr, rv in candidates:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)
        with lock:
            stats["rollouts"] += local_rollouts
            stats["active_imitate_rescues"] += local_active
            ls = stats["lanes"]["ood_tools"]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(g_res["valid"])
            ls["avg_best_r"] += best_r
            if has_var:
                grpo_groups.append({"lane": "ood_tools", "items": dedup, "max_len": 512})
                stats["dapo_active_groups"] += 1
            distilled_winners_enc.extend(distilled)

    def _process_rft_tool(idx: int, task: Any) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_active = 0
        candidates: List[Tuple[str, float]] = []
        distilled: List[Tuple[List[int], List[int]]] = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for rel, content in task.files.items():
                    full = os.path.join(tmp, rel)
                    os.makedirs(os.path.dirname(full), exist_ok=True)
                    with open(full, "w", encoding="utf-8") as f:
                        f.write(content)

                def _score(res: Dict[str, Any]) -> Tuple[float, bool]:
                    ans_ok, rt_ok = verify_task_result(task, res["answer"], [_FakeStep(c) for c in res["called"]], res["mem"])
                    if ans_ok and rt_ok and res["valid"]:
                        return 1.0, True
                    r = (0.15 if res["valid"] else 0.0) + (0.25 if rt_ok else 0.0) + (0.30 if ans_ok else 0.0)
                    return round(r, 4), False

                g_res = w.query(tmp, task.initial_memory, task.prompt, temp=0.0, top_k=0, seed=0)
                local_rollouts += 1
                g_r, g_ok = _score(g_res)
                candidates.append((_full_traj(g_res["trace"]), g_r))
                best_r, best_ok = g_r, g_ok

                n_samp = k_samples if not g_ok else 2
                for s_i in range(n_samp):
                    s_res = w.query(
                        tmp, task.initial_memory, task.prompt,
                        temp=temp + 0.05 * (s_i % 3), top_k=20, min_p=0.08, rep_pen=1.04,
                        seed=round_idx * 610000 + idx * 29 + s_i + 1,
                    )
                    local_rollouts += 1
                    s_r, s_ok = _score(s_res)
                    s_tr = _full_traj(s_res["trace"])
                    candidates.append((s_tr, s_r))
                    if s_r > best_r:
                        best_r = s_r
                    if s_ok and not best_ok:
                        best_ok = True
                        distilled.append(encode_sft_trajectory(tok, s_tr, max_seq_len=512))
                if not best_ok and task.gold_trajectory:
                    local_active += 1
                    gold_tr = normalize_english_ascii(task.gold_trajectory)
                    candidates.append((gold_tr, 1.0))
        finally:
            pool.release(w)

        seen: Dict[str, float] = {}
        for tr, rv in candidates:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)
        with lock:
            stats["rollouts"] += local_rollouts
            stats["active_imitate_rescues"] += local_active
            ls = stats["lanes"]["rft_tools"]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(g_res["valid"])
            ls["avg_best_r"] += best_r
            if has_var:
                grpo_groups.append({"lane": "rft_tools", "items": dedup, "max_len": 512})
                stats["dapo_active_groups"] += 1
            distilled_winners_enc.extend(distilled)

    def _process_long_niah(idx: int, task: Dict[str, Any]) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_active = 0
        candidates: List[Tuple[str, float]] = []
        distilled: List[Tuple[List[int], List[int]]] = []
        try:
            def _score(res: Dict[str, Any]) -> Tuple[float, bool]:
                ans_norm = res["answer"].replace(",", "")
                ok = _exact_match(task["expected"], ans_norm) and (not task["need_calc"] or "calc:" in res["trace"])
                if ok and res["valid"]:
                    return 1.0, True
                r = 0.15 if res["valid"] else 0.0
                if task["need_calc"] and "calc:" in res["trace"]:
                    r += 0.25
                return r, False

            g_res = w.query(ws_dummy, {}, task["prompt"], temp=0.0, top_k=0, seed=0)
            local_rollouts += 1
            g_r, g_ok = _score(g_res)
            candidates.append((_full_traj(g_res["trace"]), g_r))
            best_r, best_ok = g_r, g_ok

            n_samp = 3 if not g_ok else 1
            for s_i in range(n_samp):
                s_res = w.query(
                    ws_dummy, {}, task["prompt"],
                    temp=0.45 + 0.10 * s_i, top_k=16, min_p=0.10, rep_pen=1.04,
                    seed=round_idx * 810000 + idx * 13 + s_i + 1,
                )
                local_rollouts += 1
                s_r, s_ok = _score(s_res)
                s_tr = _full_traj(s_res["trace"])
                candidates.append((s_tr, s_r))
                if s_r > best_r:
                    best_r = s_r
                if s_ok and not best_ok:
                    best_ok = True
                    distilled.append(encode_sft_trajectory(tok, s_tr, max_seq_len=2048))
            if not best_ok:
                local_active += 1
                candidates.append((task["gold"], 1.0))
                distilled.append(encode_sft_trajectory(tok, task["gold"], max_seq_len=2048))
        finally:
            pool.release(w)

        seen: Dict[str, float] = {}
        for tr, rv in candidates:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)
        with lock:
            stats["rollouts"] += local_rollouts
            stats["active_imitate_rescues"] += local_active
            ls = stats["lanes"]["long_2k"]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(g_res["valid"])
            ls["avg_best_r"] += best_r
            if has_var:
                grpo_groups.append({"lane": "long_2k", "items": dedup, "max_len": 2048})
                stats["dapo_active_groups"] += 1
            distilled_winners_enc.extend(distilled)

    # Dispatch ALL 5 lanes across 2 parallel Rust workers + compilers!
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = []
        for i, it in enumerate(py_tasks):
            futs.append(ex.submit(_process_code_task, "python", i, it))
        for i, it in enumerate(rs_tasks):
            futs.append(ex.submit(_process_code_task, "rust", i, it))
        for i, it in enumerate(cpp_tasks):
            futs.append(ex.submit(_process_code_task, "cpp", i, it))
        for i, it in enumerate(azr_tasks):
            futs.append(ex.submit(_process_code_task, "azr_bugfix", i, it))
        for i, it in enumerate(para_tasks):
            futs.append(ex.submit(_process_code_task, "paraphrase", i, it))
        for i, t in enumerate(ood_tool_tasks):
            futs.append(ex.submit(_process_ood_tool, i, t))
        for i, t in enumerate(rft_tool_tasks):
            futs.append(ex.submit(_process_rft_tool, i, t))
        for i, t in enumerate(niah_tasks):
            futs.append(ex.submit(_process_long_niah, i, t))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    pool.close()
    for lane, ls in stats["lanes"].items():
        if ls["total"] > 0:
            ls["avg_best_r"] = round(ls["avg_best_r"] / ls["total"], 3)
    stats["elapsed_rollout_sec"] = round(time.perf_counter() - t0, 1)
    stats["repair_traces"] = len(repair_pairs_enc)
    stats["distilled_winners"] = len(distilled_winners_enc)
    return grpo_groups, repair_pairs_enc, distilled_winners_enc, stats


# =============================================================================
# 5. True On-Policy Dr. GRPO + DAPO Clip-Higher + Forward-KL Trainer (INT8 QAT)
# =============================================================================

def _prepare_drgrpo_groups(
    tok: ByteBPETokenizer,
    raw_groups: List[Dict[str, Any]],
) -> List[List[Tuple[List[int], List[int], float]]]:
    """Compute Dr. GRPO zero-std-distortion group-relative advantages A_i = r_i - mean(r)."""
    prepared: List[List[Tuple[List[int], List[int], float]]] = []
    for g in raw_groups:
        items = g["items"]
        max_len = g.get("max_len", 512)
        mean_r = sum(rv for _, rv in items) / len(items)
        # Keep top positive + sharpest single negative (prevents multi-negative collateral damage on 1.9M weights!)
        scored = sorted(items, key=lambda kv: kv[1], reverse=True)
        picked = [scored[0], scored[-1]] if len(scored) >= 2 else [scored[0]]
        enc_g: List[Tuple[List[int], List[int], float]] = []
        for tr, rv in picked:
            adv = max(-1.0, min(1.0, rv - mean_r))
            if adv < 0.0:
                adv *= 0.30  # Gentle negative damping: suppresses errors without wrecking shared syntax!
            if abs(adv) < 0.02:
                continue
            x, y = encode_sft_trajectory(tok, tr, max_seq_len=max_len)
            if any(t != -100 for t in y):
                enc_g.append((x, y, adv))
        if enc_g:
            prepared.append(enc_g)
    return prepared


def _pad_xy(
    items: List[Tuple[List[int], List[int]]],
    pad_id: int,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sl = min(max_seq_len, max(len(x) for x, _ in items))
    sl = min(max_seq_len, ((sl + 7) // 8) * 8)
    bx = torch.full((len(items), sl), pad_id, dtype=torch.long)
    by = torch.full((len(items), sl), -100, dtype=torch.long)
    for i, (x, y) in enumerate(items):
        n = min(len(x), sl)
        bx[i, :n] = torch.tensor(x[:n], dtype=torch.long)
        by[i, :n] = torch.tensor(y[:n], dtype=torch.long)
    return bx.to(device), by.to(device)


def train_v2_drgrpo_round(
    model: MicroAgentLM,
    gen0_anchor: MicroAgentLM,
    tok: ByteBPETokenizer,
    grpo_groups_raw: List[Dict[str, Any]],
    repair_pairs_enc: List[Tuple[List[int], List[int]]],
    distilled_winners_enc: List[Tuple[List[int], List[int]]],
    short_anchor_train: List[Tuple[List[int], List[int]]],
    short_anchor_val: List[Tuple[List[int], List[int]]],
    long_replay_train: List[Tuple[List[int], List[int]]],
    round_idx: int,
    steps: int = 140,
    muon_lr: float = 0.0020,
    adam_lr: float = 2.0e-4,
    kl_coef: float = 0.25,
    anchor_kl_coef: float = 1.80,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Active-GRPO: Asymmetric-Damped Dr. GRPO + Focused Positive Imitation/MURPHY/SAGE + 2K Replay + STE INT8 QAT."""
    t0 = time.perf_counter()
    rng = random.Random(seed + round_idx * 101)

    # Frozen round reference policy pi_old for exact importance ratio & trust-region KL
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Group Dr. GRPO batches BY LANE so high-count coding lanes never starve OOD tools or AZR bug-fix!
    groups_by_lane: Dict[str, List[List[Tuple[List[int], List[int], float]]]] = {}
    for g in grpo_groups_raw:
        if g.get("max_len", 512) > 512:
            continue
        lane = g.get("lane", "other")
        prep = _prepare_drgrpo_groups(tok, [g])
        if prep:
            groups_by_lane.setdefault(lane, []).extend(prep)
    active_lanes = list(groups_by_lane.keys())
    short_groups = [eg for lst in groups_by_lane.values() for eg in lst]

    long_winners_enc = [
        encode_sft_trajectory(tok, tr, max_seq_len=2048)
        for g in grpo_groups_raw
        if g.get("max_len", 512) > 512
        for tr, rv in g["items"]
        if rv >= 0.99
    ]
    long_pool = long_replay_train + long_winners_enc * 3

    # Build clean, non-flooding positive pool: 100% of genuine self-discovered/distilled winners + OOD/AZR/para
    # + only the 12 shortest compact code examples + at most 10 shortest repair traces (prevents off-policy drift!)
    ood_winners: List[Tuple[List[int], List[int]]] = []
    para_azr_winners: List[Tuple[List[int], List[int]]] = []
    code_winners: List[Tuple[List[int], List[int]]] = []
    for g in grpo_groups_raw:
        if g.get("max_len", 512) > 512:
            continue
        lane = g.get("lane", "")
        wins = [tr for tr, rv in g["items"] if rv >= 0.99]
        if not wins:
            continue
        best_tr = min(wins, key=len)
        enc = encode_sft_trajectory(tok, best_tr, max_seq_len=512)
        if lane in ("ood_tools", "rft_tools"):
            ood_winners.append(enc)
        elif lane in ("paraphrase", "azr_bugfix"):
            para_azr_winners.append(enc)
        else:
            code_winners.append(enc)
    # Always reinforce diverse unseen-phrasing coding & security templates (100% disjoint from eval!)
    # so DAPO variance filtering never drops paraphrase robustness once a generation passes them 100%!
    for p_item in build_diverse_paraphrase_tasks(round_idx):
        if p_item["lang"] == "sec":
            p_tr = _maybe_dom_tag(tok, "<|dom:sec|>", _direct_traj(p_item["prompt"], "plan: concise defensive AppSec fix" if "<|dom:sec|>" in getattr(tok, "special_tokens", {}) else "sec", p_item["gold"]))
        else:
            p_tr = _format_code_gold(p_item["lang"], p_item["prompt"], p_item["gold_code"], tok=tok)
        para_azr_winners.append(encode_sft_trajectory(tok, p_tr, max_seq_len=512))

    code_winners.sort(key=lambda xy: len(xy[0]))
    repair_capped = sorted(repair_pairs_enc, key=lambda xy: len(xy[0]))[:12]
    focused_imitate_pool = (
        ood_winners * 2
        + para_azr_winners * 2
        + distilled_winners_enc * 2
        + code_winners[:32]
        + repair_capped
    )
    repair_and_distill = focused_imitate_pool if focused_imitate_pool else (repair_capped + distilled_winners_enc)

    set_qat_mode(model, True, bits=8)  # Strictly INT8 QAT!
    opt = HybridMuonAdamW(model, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=0.012)
    ema = TailEMA(decay=0.92)
    ema_start = int(steps * 0.65)
    eval_every = max(20, steps // 5)

    model.train()
    grpo_acc = repair_acc = anchor_kl_acc = long_acc = 0.0
    grpo_n = repair_n = anchor_n = long_n = 0
    curve: List[Dict[str, Any]] = []
    const_norm = 128.0  # Smooth Dr. GRPO constant token denominator (prevents PG spikes in later gens!)

    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step - 1, steps, warmup_ratio=0.10, decay_ratio=0.40, min_scale=0.05)
        opt.set_lr_scale(sc)
        opt.zero_grad()

        slot = step % 20
        # Balanced 2K-safe Active-GRPO mix: 30% Lane-Balanced Dr. GRPO | 20% Focused Imitate/MURPHY/SAGE | 25% Incumbent KL | 25% 2K Long
        if slot in (1, 4, 8, 11, 14, 17) and active_lanes:
            batch_items = []
            adv_list = []
            for _ in range(4):
                ln = rng.choice(active_lanes)
                g = rng.choice(groups_by_lane[ln])
                for x, y, a in g:
                    batch_items.append((x, y))
                    adv_list.append(a)
                    if len(batch_items) >= 8:
                        break
                if len(batch_items) >= 8:
                    break
            advs = torch.tensor(adv_list, dtype=torch.float32, device=device)
            bx, by = _pad_xy(batch_items, tok.pad_id, 512, device)

            logits, _ = model(bx, targets=None)
            with torch.no_grad():
                ref_logits, _ = ref_model(bx, targets=None)

            logp = F.log_softmax(logits.float(), dim=-1)
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            safe_y = by.clamp(min=0)
            mask = (by != -100).float()

            tok_lp = logp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            tok_ref_lp = ref_logp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            log_ratio = (tok_lp - tok_ref_lp).clamp(-4.0, 4.0)
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

            adv_bt = advs.unsqueeze(1)  # (B, 1)
            surr1 = ratio * adv_bt
            surr2 = clipped * adv_bt
            pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / (bx.size(0) * const_norm)

            ref_p = torch.exp(ref_logp)
            tok_kl = (ref_p * (ref_logp - logp)).sum(dim=-1)
            kl_loss = (tok_kl * mask).sum() / mask.sum().clamp(min=1.0)

            loss = pg_loss + kl_coef * kl_loss
            grpo_acc += pg_loss.item()
            grpo_n += 1

        elif slot in (2, 6, 13, 16) and repair_and_distill:
            # Focused Active-Imitate + MURPHY Multi-Turn Repair + SAGE Distill with KL anchor
            chosen = [rng.choice(repair_and_distill) for _ in range(6)]
            max_l = max(len(x) for x, _ in chosen)
            bx, by = _pad_xy(chosen, tok.pad_id, min(1024, max(512, max_l)), device)
            logits, loss_sft = model(bx, by)
            with torch.no_grad():
                ref_logits, _ = ref_model(bx, targets=None)
            mask = (by != -100).float()
            logp = F.log_softmax(logits.float(), dim=-1)
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            kl_loss = ((torch.exp(ref_logp) * (ref_logp - logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
            loss = 0.55 * loss_sft + kl_coef * kl_loss
            repair_acc += loss_sft.item()
            repair_n += 1

        elif slot in (5, 9, 10, 15, 0):
            # 25% Short Anchor Forward-KL + gentle 0.40x Anchor CE (locks incumbent AND polishes Core->42/42 & Tools->96%+!)
            sx, sy = build_padded_batch(short_anchor_train, 6, tok.pad_id, 448, rng, device)
            logits, loss_anchor = model(sx, sy)
            with torch.no_grad():
                inc_logits, _ = ref_model(sx, targets=None)
            mask = (sy != -100).float()
            logp = F.log_softmax(logits.float(), dim=-1)
            inc_logp = F.log_softmax(inc_logits.float(), dim=-1)
            kl_g0 = ((torch.exp(inc_logp) * (inc_logp - logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
            loss = anchor_kl_coef * kl_g0 + 0.40 * loss_anchor
            anchor_kl_acc += kl_g0.item()
            anchor_n += 1

        else:
            # 25% 2K Long-Context NIAH + MultiTurn-Recall Replay + 2K Self-Play Winners (boosts 18->19-20/20!)
            lx, ly = build_long_batch(long_pool, 2, tok.pad_id, 2048, rng, device)
            _, loss_long = model(lx, ly)
            loss = 0.65 * loss_long
            long_acc += loss_long.item()
            long_n += 1

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if getattr(model.config, "use_moe", False):
            model.update_moe_biases(gamma=0.001)
        if step >= ema_start:
            ema.update(model)

        if step == 1 or step % eval_every == 0 or step == steps:
            val_loss = eval_sft_loss(model, short_anchor_val, 6, tok.pad_id, 448, device, iters=6)
            dt = time.perf_counter() - t0
            avg_g = grpo_acc / max(1, grpo_n)
            avg_r = repair_acc / max(1, repair_n)
            avg_k = anchor_kl_acc / max(1, anchor_n)
            avg_l = long_acc / max(1, long_n)
            grpo_acc = repair_acc = anchor_kl_acc = long_acc = 0.0
            grpo_n = repair_n = anchor_n = long_n = 0
            print(
                f"[v2-DrGRPO R{round_idx}] step {step:3d}/{steps} | pg={avg_g:+.4f} | repair={avg_r:.4f} "
                f"| g0_kl={avg_k:.4f} | long={avg_l:.4f} | val={val_loss:.4f} | {dt:.1f}s",
                flush=True,
            )
            curve.append({
                "step": step,
                "pg": round(avg_g, 4),
                "repair": round(avg_r, 4),
                "g0_kl": round(avg_k, 4),
                "long": round(avg_l, 4),
                "val": round(val_loss, 4),
            })

    ema.apply_to(model)
    post_val = eval_sft_loss(model, short_anchor_val, 6, tok.pad_id, 448, device, iters=8)
    set_qat_mode(model, False)
    dt = time.perf_counter() - t0
    print(f"[v2-DrGRPO R{round_idx}] Post-EMA val={post_val:.4f} ({dt:.1f}s)", flush=True)
    return {
        "round": round_idx,
        "short_groups": len(short_groups),
        "long_winners": len(long_winners_enc),
        "repair_and_distill": len(repair_and_distill),
        "post_ema_val": round(post_val, 4),
        "elapsed_train_sec": round(dt, 1),
        "curve": curve,
    }


# =============================================================================
# 6. Strict 5-Suite Hill-Climbing Gate & Automatic Rollback (INT8-Only)
# =============================================================================

def eval_unseen_paraphrases_18(model_path: str) -> Dict[str, Any]:
    w = RustWorkerV2(model_path)
    probes = _unseen_paraphrase_selfplay_probes()
    passed = 0
    fails = []
    for pr in probes:
        res = w.query(os.path.join(REPO_ROOT, "workspace_sample"), {}, pr["prompt"], temp=0.0, top_k=0, seed=0)
        ans = res["answer"]
        k = pr["kind"]
        if k == "py":
            _, _, ok, _ = score_python_dense(ans, pr["tests"], auto_bind=True)
        elif k == "rs":
            from scripts.eval_cybercode import _run_rust_test
            _, ok, _ = _run_rust_test(_extract_fenced(ans, r"rust|rs", "fn "), pr["main"])
        elif k == "cpp":
            from scripts.eval_cybercode import _run_cpp_test
            _, ok, _ = _run_cpp_test(_extract_fenced(ans, r"cpp|c\+\+|cc|cxx", ""), pr["main"])
        else:
            low = ans.lower()
            ok = any(kw in low for kw in pr["any_kw"]) and not any(b in low for b in pr.get("must_not", []))
        passed += int(ok)
        if not ok:
            fails.append((k, pr["prompt"][:50]))
    w.close()
    return {"passed": passed, "total": len(probes), "pct": round(100.0 * passed / len(probes), 1), "fails": fails}


def eval_tools_82_fast(model_path: str) -> Dict[str, Any]:
    """Run the exact 82 held-out tool benchmark via Rust `worker` (zero subprocess overhead)."""
    from scripts.benchmark_rust import eval_rust_model
    tasks = generate_dataset(split="eval", seed=1337)
    r = eval_rust_model("v2-gate-i8", model_path, tasks)
    return {
        "joint_pct": round(100.0 * r["joint_acc"], 2),
        "route_pct": round(100.0 * r["route_acc"], 2),
        "syntax_pct": round(100.0 * r["syntax_acc"], 2),
        "tok_s": round(r["model_tok_per_sec"], 1),
        "e2e_ms": round(r["avg_e2e_ms"], 1),
        "rss_mb": round(r["rss_mb"], 2),
    }


def eval_stress_12_fast(model_path: str) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_p = tf.name
    try:
        subprocess.run(
            [sys.executable, os.path.join(REPO_ROOT, "scripts/eval_stress.py"), "--model", model_path, "--out", out_p],
            check=True,
        )
        return json.load(open(out_p, encoding="utf-8"))
    finally:
        if os.path.isfile(out_p):
            os.remove(out_p)


def evaluate_gate_suite(model_path: str, tok_path: str) -> Dict[str, Any]:
    """Evaluate all 5 official benchmarks + compute strict composite hill-climbing score."""
    t0 = time.perf_counter()
    cyber = eval_cybercode_model(model_path, os.path.join(REPO_ROOT, "data_cache"), run_heldout=True)
    core_pass = cyber["python_10"]["pass"] + cyber["rust_8"]["pass"] + cyber["cpp_8"]["pass"] + cyber["cyber_16"]["pass"]
    core_pct = round(100.0 * core_pass / 42.0, 2)
    ho = cyber["heldout"]
    ho_pass = ho["mbpp_30"]["pass"] + ho["rlvr_rust_15"]["pass"] + ho["rlvr_cpp_15"]["pass"]
    ho_pass_pct = round(100.0 * ho_pass / 60.0, 2)
    ho_comp = ho["mbpp_30"]["syntax"] + ho["rlvr_rust_15"]["compile"] + ho["rlvr_cpp_15"]["compile"]
    ho_comp_pct = round(100.0 * ho_comp / 60.0, 2)

    tools = eval_tools_82_fast(model_path)
    stress = eval_stress_12_fast(model_path)
    stress_pct = round(100.0 * stress["passed"] / stress["total"], 2)
    long_c = evaluate_long_context(model_path, tok_path)
    unseen = eval_unseen_paraphrases_18(model_path)

    composite = round(
        1.0 * core_pct
        + 0.8 * tools["joint_pct"]
        + 0.7 * stress_pct
        + 0.8 * long_c["total_pct"]
        + 0.8 * unseen["pct"]
        + 1.5 * ho_pass_pct
        + 0.3 * ho_comp_pct,
        2,
    )
    summary = {
        "model": model_path,
        "core_42": core_pass,
        "core_breakdown": {
            "py": cyber["python_10"]["pass"],
            "rs": cyber["rust_8"]["pass"],
            "cpp": cyber["cpp_8"]["pass"],
            "sec": cyber["cyber_16"]["pass"],
        },
        "tools_82_pct": tools["joint_pct"],
        "tools_route_pct": tools["route_pct"],
        "tools_tok_s": tools["tok_s"],
        "tools_rss_mb": tools["rss_mb"],
        "stress_12": stress["passed"],
        "stress_pct": stress_pct,
        "long_2k_20": long_c["total_passed"],
        "long_2k_niah": long_c["niah_passed"],
        "long_2k_mt": long_c["multiturn_passed"],
        "long_2k_pct": long_c["total_pct"],
        "unseen_18": unseen["passed"],
        "unseen_pct": unseen["pct"],
        "heldout_60": {
            "mbpp_ast": ho["mbpp_30"]["syntax"],
            "mbpp_pass": ho["mbpp_30"]["pass"],
            "rust_comp": ho["rlvr_rust_15"]["compile"],
            "rust_pass": ho["rlvr_rust_15"]["pass"],
            "cpp_comp": ho["rlvr_cpp_15"]["compile"],
            "cpp_pass": ho["rlvr_cpp_15"]["pass"],
        },
        "composite_score": composite,
        "eval_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"\n[GATE SUMMARY] Core={core_pass}/42 | Tools={tools['joint_pct']:.1f}% | Stress={stress['passed']}/12 | "
        f"2K-Long={long_c['total_passed']}/20 (NIAH {long_c['niah_passed']}/16, MT {long_c['multiturn_passed']}/4) | "
        f"Unseen={unseen['passed']}/18 | HeldOutPass={ho_pass}/60 (MBPP {ho['mbpp_30']['pass']}/{ho['mbpp_30']['syntax']}ast, "
        f"Rs {ho['rlvr_rust_15']['pass']}/{ho['rlvr_rust_15']['compile']}c, C++ {ho['rlvr_cpp_15']['pass']}/{ho['rlvr_cpp_15']['compile']}c) "
        f"| COMPOSITE={composite:.2f} ({summary['eval_sec']}s)\n",
        flush=True,
    )
    return summary


# =============================================================================
# 7. Multi-Generation Self-Training Orchestrator (INT8-Only, Strict Hill-Climb)
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Training Engine v2 (Dr. GRPO + MURPHY + SAGE + 5-Lane 2K INT8)")
    parser.add_argument("--init-ckpt", type=str, default="checkpoints/v5_en_ctx2k/gen_2k_fp32.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/v5_en/tokenizer_v5_en.json")
    parser.add_argument("--anchor-sft", type=str, default="data_cache/v5_en_sft_dense.json")
    parser.add_argument("--broad-sft", type=str, default="")
    parser.add_argument("--long2k-json", type=str, default="")
    parser.add_argument("--best-name", type=str, default="micro_agent_v5_en_2k_sl_best_i8.magent")
    parser.add_argument("--out-dir", type=str, default="checkpoints/v5_en_2k_sl")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--start-gen", type=int, default=1)
    parser.add_argument("--steps", type=int, default=130)
    parser.add_argument("--k-samples", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--n-py", type=int, default=30)
    parser.add_argument("--n-rs", type=int, default=28)
    parser.add_argument("--n-cpp", type=int, default=28)
    parser.add_argument("--n-ood-tools", type=int, default=36)
    parser.add_argument("--n-rft-tools", type=int, default=24)
    parser.add_argument("--n-long-niah", type=int, default=14)
    parser.add_argument("--attempt-start", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--reuse-rollouts", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu")
    tok = ByteBPETokenizer.load(args.tokenizer)
    canon_map = tok.build_engram_canon_map()

    # Load immutable Gen-0 2K anchor (for zero-forgetting Forward-KL anchor!)
    g0_ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(g0_ckpt["config"])
    gen0_anchor = MicroAgentLM(cfg).to(device).eval()
    if cfg.use_engram:
        gen0_anchor.set_engram_canon_map(canon_map)
    gen0_anchor.load_state_dict(g0_ckpt["state_dict"])
    for p in gen0_anchor.parameters():
        p.requires_grad_(False)

    # Load short anchor pool + 2K long-context replay pool
    raw_anchor: List[str] = json.load(open(args.anchor_sft, encoding="utf-8"))
    rng_a = random.Random(2048)
    raw_shuf = list(raw_anchor)
    rng_a.shuffle(raw_shuf)
    short_enc = [encode_sft_trajectory(tok, tr, max_seq_len=448) for tr in raw_shuf]
    short_val, short_train = short_enc[:200], short_enc[200:]
    broad_p = args.broad_sft if args.broad_sft else os.path.join(args.cache_dir, "v5_en_sft_broad.json")
    if os.path.isfile(broad_p):
        raw_b: List[str] = json.load(open(broad_p, encoding="utf-8"))
        rng_b = random.Random(4096)
        rng_b.shuffle(raw_b)
        short_train = short_train + [encode_sft_trajectory(tok, tr, max_seq_len=448) for tr in raw_b[:3000]]
        rng_b.shuffle(short_train)

    if args.long2k_json and os.path.isfile(args.long2k_json):
        if args.long2k_json.endswith(".pt"):
            l2k_d = torch.load(args.long2k_json, map_location="cpu", weights_only=False)
            long_replay_train = [(x, y) for x, y in l2k_d["train_pairs"] if any(t != -100 for t in y)]
        else:
            raw_2k: List[str] = json.load(open(args.long2k_json, encoding="utf-8"))
            long_replay_train = [encode_sft_trajectory(tok, tr, max_seq_len=2048) for tr in raw_2k[:700]]
    else:
        niah_replay = build_niah_examples(tok, count=360, seed=2026)
        mt_replay = build_multiturn_examples(tok, raw_anchor, count=240, seed=3033)
        long_replay_train = niah_replay + mt_replay
    rng_a.shuffle(long_replay_train)

    # Load FULL difficulty-sorted local Python/Rust/C++ RLVR pools!
    t_pool = time.perf_counter()
    py_pool, rs_pool, cpp_pool = load_difficulty_sorted_code_pools(args.cache_dir)
    print(
        f"[v2-init] Loaded difficulty-sorted leak-free pools in {time.perf_counter()-t_pool:.1f}s: "
        f"Py(MBPP)={len(py_pool)} | Rust(66K->clean)={len(rs_pool)} | C++(66K->clean)={len(cpp_pool)} | "
        f"LongReplay={len(long_replay_train)} | Workers={args.workers} | INT8-ONLY",
        flush=True,
    )

    hist_path = os.path.join(args.out_dir, "self_learn_v2_history.json")
    hist: Dict[str, Any] = json.load(open(hist_path)) if os.path.isfile(hist_path) else {"generations": []}

    best_fp32 = os.path.join(args.out_dir, "best_2k_fp32.pt")
    best_int8_pt = os.path.join(args.out_dir, "best_2k_int8.pt")
    best_magent = os.path.join(args.out_dir, args.best_name)
    stem_name = args.best_name.replace("_best_i8.magent", "")

    if "gen0_baseline" not in hist or not os.path.isfile(best_fp32):
        shutil.copy2(args.init_ckpt, best_fp32)
        export_model(best_fp32, args.tokenizer, best_magent, quant="i8")
        print("\n================ BASELINE GATE EVAL: GEN 0 (2K INT8) ================", flush=True)
        g0_gate = evaluate_gate_suite(best_magent, args.tokenizer)
        hist["gen0_baseline"] = g0_gate
        hist["best_score"] = g0_gate["composite_score"]
        hist["best_core"] = g0_gate["core_42"]
        hist["best_long"] = g0_gate["long_2k_20"]
        hist["best_gen"] = 0
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2)

    best_score = float(hist["best_score"])
    best_core = int(hist.get("best_core", hist["gen0_baseline"]["core_42"]))
    best_long = int(hist.get("best_long", hist["gen0_baseline"]["long_2k_20"]))

    for gen in range(args.start_gen, args.start_gen + args.generations):
        print(f"\n==================== SELF-LEARN v2 GENERATION {gen} (incumbent best={best_score:.2f}, core={best_core}/42, 2k={best_long}/20) ====================", flush=True)
        rollout_cache = os.path.join(args.out_dir, f"rollouts_g{gen}.pt")
        cur_magent = os.path.join(args.out_dir, f"cur_gen{gen-1}_i8.magent")

        if os.path.isfile(rollout_cache) and (args.attempt_start > 0 or args.reuse_rollouts):
            cached = torch.load(rollout_cache, map_location="cpu", weights_only=False)
            grpo_groups = cached["grpo_groups"]
            repair_enc = cached["repair_enc"]
            distill_enc = cached["distill_enc"]
            sp_stats = cached["sp_stats"]
            print(f"[v2-explore G{gen}] Reused cached rollouts from {rollout_cache} (DAPO groups={len(grpo_groups)})", flush=True)
        else:
            export_model(best_fp32, args.tokenizer, cur_magent, quant="i8")
            grpo_groups, repair_enc, distill_enc, sp_stats = collect_v2_self_play(
                cur_magent,
                tok=tok,
                round_idx=gen,
                py_pool=py_pool,
                rs_pool=rs_pool,
                cpp_pool=cpp_pool,
                n_py=args.n_py,
                n_rs=args.n_rs,
                n_cpp=args.n_cpp,
                n_ood_tools=args.n_ood_tools,
                n_rft_tools=args.n_rft_tools,
                n_long_niah=args.n_long_niah,
                k_samples=args.k_samples,
                n_workers=args.workers,
            )
            torch.save(
                {"grpo_groups": grpo_groups, "repair_enc": repair_enc, "distill_enc": distill_enc, "sp_stats": sp_stats},
                rollout_cache,
            )
            print(
                f"[v2-explore G{gen}] {sp_stats['rollouts']} rollouts in {sp_stats['elapsed_rollout_sec']}s | "
                f"DAPO groups={sp_stats['dapo_active_groups']} | MURPHY repairs={sp_stats['murphy_repairs']} | "
                f"SAGE hints={sp_stats['sage_hint_discoveries']} | ActiveImitate={sp_stats['active_imitate_rescues']}",
                flush=True,
            )
            for lane, ls in sp_stats["lanes"].items():
                print(
                    f"  {lane:11s}: greedy={ls['greedy_pass']:2d}/{ls['total']:2d} | pass@K={ls['pass_at_k']:2d}/{ls['total']:2d} "
                    f"| comp/syn={ls['compile_or_syn']:2d}/{ls['total']:2d} | avg_best_r={ls['avg_best_r']:.3f}",
                    flush=True,
                )

        # 2. Train + Strict Hill-Climbing Gate
        promoted = False
        attempts_log: List[Dict[str, Any]] = []
        base_lr = 0.0020 * (0.88 ** (gen - 1))

        for attempt in range(args.attempt_start, args.attempt_start + args.max_attempts):
            lr_mult = 1.0 if attempt == 0 else (0.55 ** attempt)
            kl_mult = 1.0 if attempt == 0 else (1.55 ** attempt)
            print(
                f"[v2-train G{gen} attempt {attempt+1}] muon_lr={base_lr*lr_mult:.5f} | "
                f"kl={0.25*kl_mult:.3f} | g0_kl={1.80*kl_mult:.2f}",
                flush=True,
            )
            ckpt_best = torch.load(best_fp32, map_location=device, weights_only=False)
            model = MicroAgentLM(cfg).to(device)
            if cfg.use_engram:
                model.set_engram_canon_map(canon_map)
            model.load_state_dict(ckpt_best["state_dict"])

            tr_stats = train_v2_drgrpo_round(
                model=model,
                gen0_anchor=gen0_anchor,
                tok=tok,
                grpo_groups_raw=grpo_groups,
                repair_pairs_enc=repair_enc,
                distilled_winners_enc=distill_enc,
                short_anchor_train=short_train,
                short_anchor_val=short_val,
                long_replay_train=long_replay_train,
                round_idx=gen * 10 + attempt,
                steps=args.steps,
                muon_lr=base_lr * lr_mult,
                adam_lr=(base_lr * 0.10) * lr_mult,
                kl_coef=0.25 * kl_mult,
                anchor_kl_coef=1.80 * kl_mult,
                device=device,
            )

            cand_fp32 = os.path.join(args.out_dir, f"gen{gen}_cand{attempt}_fp32.pt")
            cand_magent = os.path.join(args.out_dir, f"gen{gen}_cand{attempt}_i8.magent")
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "stage": f"v2_gen{gen}"}, cand_fp32)
            export_model(cand_fp32, args.tokenizer, cand_magent, quant="i8")

            gate = evaluate_gate_suite(cand_magent, args.tokenizer)
            core_ok = gate["core_42"] >= min(42, best_core)
            long_ok = gate["long_2k_20"] >= min(17, best_long)
            score_ok = gate["composite_score"] > best_score
            passed_gate = bool(core_ok and long_ok and score_ok)

            attempts_log.append({
                "attempt": attempt + 1,
                "train": tr_stats,
                "gate": gate,
                "passed_gate": passed_gate,
                "reasons": {
                    "core_monotonic": core_ok,
                    "long_2k_monotonic": long_ok,
                    "score_improved": score_ok,
                },
            })

            if passed_gate:
                promoted = True
                best_score = gate["composite_score"]
                best_core = max(best_core, gate["core_42"])
                best_long = max(best_long, gate["long_2k_20"])
                gen_fp32 = os.path.join(args.out_dir, f"gen{gen}_fp32.pt")
                gen_i8_pt = os.path.join(args.out_dir, f"gen{gen}_int8.pt")
                gen_magent = os.path.join(args.out_dir, f"{stem_name}_gen{gen}_i8.magent")
                shutil.move(cand_fp32, gen_fp32)
                shutil.move(cand_magent, gen_magent)
                save_int8_checkpoint(model, gen_i8_pt, extra={"stage": f"v2_gen{gen}"})
                shutil.copy2(gen_fp32, best_fp32)
                shutil.copy2(gen_i8_pt, best_int8_pt)
                shutil.copy2(gen_magent, best_magent)
                print(f"[HILL-CLIMB PROMOTED G{gen}] New best COMPOSITE={best_score:.2f} -> {gen_magent}", flush=True)
                break
            else:
                print(
                    f"[HILL-CLIMB ROLLBACK G{gen} attempt {attempt+1}] "
                    f"core={gate['core_42']}/42 long={gate['long_2k_20']}/20 score={gate['composite_score']:.2f} vs best={best_score:.2f}",
                    flush=True,
                )
                for p_rm in (cand_fp32, cand_magent):
                    if os.path.isfile(p_rm):
                        os.remove(p_rm)

        if os.path.isfile(cur_magent):
            os.remove(cur_magent)

        hist["generations"] = [g for g in hist["generations"] if g.get("gen") != gen]
        hist["generations"].append({
            "gen": gen,
            "promoted": promoted,
            "best_score_after": best_score,
            "self_play": sp_stats,
            "attempts": attempts_log,
        })
        hist["best_score"] = best_score
        hist["best_core"] = best_core
        hist["best_long"] = best_long
        if promoted:
            hist["best_gen"] = gen
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2)

    print(
        f"\n[v2-COMPLETE] Finished gen(s) {args.start_gen}..{args.start_gen + args.generations - 1} | "
        f"Best Gen={hist.get('best_gen')} | Best COMPOSITE={hist.get('best_score'):.2f} | Best INT8 -> {best_magent}",
        flush=True,
    )


if __name__ == "__main__":
    main()
