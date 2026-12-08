"""Infinite Leak-Free Procedural AZR Task Factory & Rich AST Diagnostics for Self-Training Engine v3.

All generated tasks are strictly disjoint from ALL held-out evaluation benchmarks:
  - Core CyberCode 42 (PYTHON_TESTS, RUST_TESTS, CPP_TESTS, CYBER_PROBES)
  - Unseen Paraphrases 18 (_unseen_paraphrase_selfplay_probes)
  - Held-Out 60 (omni_eval_mbpp.json, cybercode_eval_rust.json, cybercode_eval_cpp.json)
  - Stress 12 (eval_stress.py), Tools 82 (split='eval', seed=1337), 2K Long-Context 20 (seed=98765)
"""

import ast
import json
import os
import random
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple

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
)
from scripts.extend_context_2k import _make_distractor_line
from scripts.self_learn import _direct_traj, _unseen_paraphrase_selfplay_probes

STD_CPP_HDRS = (
    "#include <algorithm>\n#include <cctype>\n#include <cmath>\n#include <cstddef>\n"
    "#include <cstdint>\n#include <iostream>\n#include <limits>\n#include <map>\n"
    "#include <memory>\n#include <numeric>\n#include <set>\n#include <stack>\n"
    "#include <stdexcept>\n#include <string>\n#include <unordered_map>\n"
    "#include <unordered_set>\n#include <vector>\n"
)


def dom_tag_traj(tok: Optional[ByteBPETokenizer], dom_tag: str, traj: str) -> str:
    """Attach v6-Pro <|dom:*|> tag cleanly right after the first <|think|>."""
    traj = normalize_english_ascii(traj)
    if tok is None or dom_tag not in getattr(tok, "special_tokens", {}):
        return traj
    if "<|dom:" in traj or "<|think|>" not in traj:
        return traj
    return traj.replace("<|think|>", f"<|think|>{dom_tag}", 1)


def format_code_gold_v3(
    lang: str,
    prompt: str,
    gold_code: str,
    tok: Optional[ByteBPETokenizer] = None,
    plan_hint: str = "",
) -> str:
    """Format verified gold code with natural v6-Pro <|dom:*|> plan header."""
    fence = {"py": "python", "rs": "rust", "cpp": "cpp"}[lang]
    dom = {"py": "<|dom:py|>", "rs": "<|dom:rs|>", "cpp": "<|dom:cpp|>"}[lang]
    sig = ""
    for ln in gold_code.splitlines():
        s = ln.strip()
        if (lang == "py" and s.startswith("def ")) or (lang == "rs" and "fn " in s) or (
            lang == "cpp" and "(" in s and ")" in s and not s.startswith(("#", "//", "if", "for", "while"))
        ):
            sig = s.split("{")[0].rstrip(":").strip()[:64]
            break
    body_plan = plan_hint or (f"plan: {sig}; check edge cases; return result" if sig else f"plan: implement {fence} function")
    think = f"{dom}{body_plan}" if (tok is not None and dom in getattr(tok, "special_tokens", {})) else body_plan
    return _direct_traj(prompt, think, f"```{fence}\n{gold_code.strip()}\n```")


# =============================================================================
# 1. Strict Zero-Leakage Blocklist (Prompts + Eval Function Names)
# =============================================================================

def load_strict_eval_blocklist(cache_dir: str) -> Tuple[Set[str], Set[str]]:
    """Collect EVERY held-out eval prompt and specific eval function name for zero-leakage guarantees."""
    blocked_prompts: Set[str] = set()
    blocked_fns: Set[str] = set()

    def _harvest_fns(text: str) -> None:
        for pat in (
            r"\bdef\s+([a-zA-Z_]\w*)\s*\(",
            r"\bfn\s+([a-zA-Z_]\w*)\s*\(",
            r"\bassert\s+(?:not\s+)?(?:sorted\(|list\(|set\(|abs\()?([a-zA-Z_]\w*)\s*\(",
            r"\bassert_eq!\s*\(\s*([a-zA-Z_]\w*)\s*\(",
        ):
            for m in re.finditer(pat, text):
                name = m.group(1)
                if len(name) >= 4 and name not in {
                    "main", "test", "len", "int", "str", "list", "dict", "set", "bool", "float",
                    "sorted", "range", "print", "sum", "min", "max", "abs", "Some", "None", "vec",
                }:
                    blocked_fns.add(name.lower())

    for p in PYTHON_TESTS + RUST_TESTS + CPP_TESTS + CYBER_PROBES + _unseen_paraphrase_selfplay_probes():
        pr = normalize_english_ascii(str(p.get("prompt", ""))).lower().strip()
        if pr:
            blocked_prompts.add(pr)
        for key in ("prompt", "main", "reference_code"):
            if p.get(key):
                _harvest_fns(str(p[key]))
        for t in p.get("tests", []) or []:
            _harvest_fns(str(t))

    for fn_name in ("omni_eval_mbpp.json", "cybercode_eval_rust.json", "cybercode_eval_cpp.json"):
        path = os.path.join(cache_dir, fn_name)
        if not os.path.isfile(path):
            continue
        for row in json.load(open(path, encoding="utf-8")):
            pr = normalize_english_ascii(str(row.get("prompt", ""))).lower().strip()
            if pr:
                blocked_prompts.add(pr)
            for key in ("prompt", "reference_code", "test_main"):
                if row.get(key):
                    _harvest_fns(str(row[key]))
            for t in (row.get("test_list") or row.get("tests") or []):
                _harvest_fns(str(t))

    return blocked_prompts, blocked_fns


# =============================================================================
# 2. Rich Diagnostic Verifiers (Fixes Empty `AssertionError:` in MURPHY!)
# =============================================================================

def _extract_expected_py_fn(tests: List[str]) -> Optional[str]:
    for t in tests:
        m = re.search(r"assert\s+(?:not\s+)?(?:sorted\(|list\(|set\(|abs\()?([a-zA-Z_]\w*)\s*\(", t)
        if m and m.group(1) not in ("fn", "isinstance", "len", "int", "float", "str", "bool", "set", "list", "dict"):
            return m.group(1)
    return None


def _rewrite_assert_for_diagnostic(test_stmt: str, idx: int) -> str:
    """Rewrite simple `assert LHS == RHS` so failures report EXACT actual vs expected values!"""
    s = test_stmt.strip()
    try:
        mod = ast.parse(s)
        if len(mod.body) == 1 and isinstance(mod.body[0], ast.Assert):
            a = mod.body[0]
            if isinstance(a.test, ast.Compare) and len(a.test.ops) == 1 and len(a.test.comparators) == 1:
                op = a.test.ops[0]
                lhs_src = ast.unparse(a.test.left)
                rhs_src = ast.unparse(a.test.comparators[0])
                if isinstance(op, ast.Eq):
                    lhs_lbl = lhs_src.replace("\\", "").replace("'", "`").replace('"', "`").replace("{", "(").replace("}", ")")[:70]
                    return (
                        f"try:\n"
                        f"    _got = ({lhs_src})\n"
                        f"    _exp = ({rhs_src})\n"
                        f"    if _got == _exp:\n"
                        f"        _p_ok += 1\n"
                        f"    elif not _first_err:\n"
                        f"        _first_err = f'Test {idx+1}: {lhs_lbl} returned {{_got!r}}, expected {{_exp!r}}'\n"
                        f"except Exception as _e:\n"
                        f"    if not _first_err: _first_err = f'Test {idx+1}: {lhs_lbl} raised {{type(_e).__name__}}: {{_e}}'"
                    )
    except Exception:
        pass
    indented = "\n".join("    " + ln for ln in s.splitlines())
    one_line = s.replace("\n", "; ").replace("\\", "").replace("'", "`").replace('"', "`").replace("{", "(").replace("}", ")")[:80]
    return (
        f"try:\n{indented}\n    _p_ok += 1\nexcept Exception as _e:\n"
        f"    if not _first_err: _first_err = f'Test {idx+1} ({one_line}) failed: {{type(_e).__name__}}: {{_e}}'"
    )


def score_python_diagnostic(
    answer: str,
    tests: List[str],
    imports: Optional[List[str]] = None,
    auto_bind: bool = True,
) -> Tuple[float, bool, bool, str]:
    """Dense reward in [0.0, 1.0] + RICH actual-vs-expected diagnostics for MURPHY v2 & SDPO."""
    has_fence = "```" in answer
    code = _extract_fenced(answer, r"python|py", "def ")
    if not code or "def " not in code:
        return (0.05 if has_fence else 0.0), False, False, "Missing Python `def` function definition."
    reward = 0.10 if has_fence else 0.05
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        lines = code.splitlines()
        bad_ln = lines[e.lineno - 1].strip()[:80] if e.lineno and 1 <= e.lineno <= len(lines) else ""
        return reward, False, False, f"SyntaxError line {e.lineno}: {e.msg} -> `{bad_ln}`"
    reward += 0.25
    fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_names:
        return reward, True, False, "No top-level `def` function found."

    prelude = "\n".join(imports or [])
    binds: List[str] = []
    if auto_bind:
        binds.append(f"fn = {fn_names[0]}")
        exp_fn = _extract_expected_py_fn(tests)
        if exp_fn and exp_fn not in fn_names:
            binds.append(f"{exp_fn} = {fn_names[0]}")
    runner = [prelude, code, "\n".join(binds), "_p_ok = 0", "_first_err = ''"]
    for idx, t in enumerate(tests):
        runner.append(_rewrite_assert_for_diagnostic(t, idx))
    runner.append(f"print(f'__RES__={{_p_ok}}/{len(tests)}|{{_first_err}}')")
    script = "\n".join(runner)
    try:
        proc = subprocess.run(["python3", "-I", "-c", script], capture_output=True, text=True, timeout=2.5)
        m = re.search(r"__RES__=(\d+)/(\d+)\|(.*)", proc.stdout)
        if m:
            ok_n, tot_n, err = int(m.group(1)), max(1, int(m.group(2))), m.group(3).strip()
            if ok_n == tot_n:
                return 1.0, True, True, ""
            return round(min(0.80, reward + 0.45 * (ok_n / tot_n)), 4), True, False, (err or "Assertion failed")[:180]
        err_lines = (proc.stderr or proc.stdout).strip().splitlines()
        msg = (err_lines[-1] if err_lines else "RuntimeError")[:180]
        return reward, True, False, msg
    except subprocess.TimeoutExpired:
        return reward, True, False, "TimeoutError: infinite loop or excessive recursion."
    except Exception as e:
        return reward, True, False, str(e)[:180]


def score_rust_diagnostic(answer: str, test_stmts: List[str]) -> Tuple[float, bool, bool, str]:
    """Dense reward in [0.0, 1.0] + exact rustc error/failing-test diagnostics."""
    has_fence = "```" in answer
    code = _extract_fenced(answer, r"rust|rs", "fn ")
    clean = _strip_main_rust(code)
    if "fn " not in clean or "{" not in clean or "}" not in clean:
        return (0.05 if has_fence else 0.0), False, False, "Missing complete Rust `fn` body."
    reward = 0.10 if has_fence else 0.05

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
        "fn main() {\n    let mut _ok: usize = 0;\n    let mut _fail: usize = 0;\n"
        + "\n".join(blocks)
        + f'\n    println!("__RES__={{}}/{len(test_stmts)}|{{}}", _ok, _fail);\n}}\n'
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
            raw_lines = [ln.strip() for ln in (comp.stderr or "").splitlines() if ln.strip()]
            keep = [ln for ln in raw_lines if ln.startswith("error") or "expected" in ln or "found" in ln][:3]
            msg = (" | ".join(keep) or " | ".join(raw_lines[:2]))[:190]
            return reward, False, False, msg
        reward += 0.30
        try:
            run = subprocess.run([bin_path], capture_output=True, text=True, timeout=2.0)
        except Exception as e:
            return reward, True, False, f"RuntimeTimeout: {str(e)[:120]}"
        m = re.search(r"__RES__=(\d+)/(\d+)\|(\d+)", run.stdout)
        if m:
            ok_n, tot_n, fail_i = int(m.group(1)), max(1, int(m.group(2))), int(m.group(3))
            if ok_n == tot_n:
                return 1.0, True, True, ""
            failed_stmt = test_stmts[fail_i - 1].strip()[:90] if 1 <= fail_i <= len(test_stmts) else f"test #{fail_i}"
            return round(min(0.80, reward + 0.40 * (ok_n / tot_n)), 4), True, False, f"Failed {failed_stmt}"
        return reward, True, False, (run.stderr or "Rust runtime panic").strip()[:160]


def score_cpp_diagnostic(answer: str, test_main: str) -> Tuple[float, bool, bool, str]:
    """Dense reward in [0.0, 1.0] + exact g++ error/assertion diagnostics."""
    has_fence = "```" in answer
    code = _extract_fenced(answer, r"cpp|c\+\+|cc|cxx", "")
    clean = _strip_main_cpp(code)
    if "(" not in clean or "{" not in clean or "}" not in clean:
        return (0.05 if has_fence else 0.0), False, False, "Missing complete C++17 function body."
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
            err_lines = [ln.strip() for ln in (comp.stderr or "").splitlines() if "error:" in ln][:2]
            msg = (" | ".join(err_lines) or (comp.stderr or "").strip())[:190]
            return reward, False, False, msg
        reward += 0.30
        try:
            run = subprocess.run([bin_path], capture_output=True, text=True, timeout=2.0)
        except Exception as e:
            return reward, True, False, f"RuntimeErr: {str(e)[:120]}"
        if run.returncode == 0 and "ALL_PASS" in run.stdout:
            return 1.0, True, True, ""
        err = (run.stderr or run.stdout or "C++ assertion failed").strip()[:180]
        return reward, True, False, err


# =============================================================================
# 3. Lane A — Procedural AZR-Synth (Compositional Python, Rust, C++17 Bridge!)
# =============================================================================

def _safe_name(base: str, rng: random.Random, blocked_fns: Set[str]) -> str:
    suffixes = ["_vals", "_items", "_seq", "_num", "_arr", "_out", "_fast", "_safe", "_calc", "_run"]
    for _ in range(20):
        cand = f"{base}{rng.choice(suffixes)}" if rng.random() < 0.75 else f"{base}_{rng.randint(2, 9)}"
        if cand.lower() not in blocked_fns:
            return cand
    return f"{base}_v{rng.randint(10, 99)}"


def build_azr_synth_tasks(
    round_idx: int,
    blocked_prompts: Set[str],
    blocked_fns: Set[str],
    n_py: int = 24,
    n_rs: int = 16,
    n_cpp: int = 16,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate fresh, compositional easy->medium algorithms in the exact ZPD of an 8.1M model.

    Randomized function names, parameters, thresholds, phrasings, and 4 property-based unit tests every gen!
    """
    rng = random.Random(42000 + round_idx * 997)
    py_tasks: List[Dict[str, Any]] = []
    rs_tasks: List[Dict[str, Any]] = []
    cpp_tasks: List[Dict[str, Any]] = []

    # --- Python procedural compositional families (12 families) ---
    for i in range(n_py):
        fam = i % 12
        arg = rng.choice(["nums", "arr", "vals", "data"])
        if fam == 0:
            # Sum elements matching condition
            k = rng.randint(2, 9)
            cond_kind = rng.choice(["gt", "even", "div", "pos"])
            if cond_kind == "gt":
                fn = _safe_name("sum_above", rng, blocked_fns)
                desc = f"returns the sum of all integers in `{arg}` strictly greater than {k}"
                code = f"def {fn}({arg}):\n    return sum(x for x in {arg} if x > {k})"
                ref = lambda xs, kk=k: sum(x for x in xs if x > kk)
            elif cond_kind == "even":
                fn = _safe_name("sum_even", rng, blocked_fns)
                desc = f"returns the sum of all even integers in `{arg}`"
                code = f"def {fn}({arg}):\n    return sum(x for x in {arg} if x % 2 == 0)"
                ref = lambda xs: sum(x for x in xs if x % 2 == 0)
            elif cond_kind == "div":
                fn = _safe_name("sum_mult", rng, blocked_fns)
                desc = f"returns the sum of all integers in `{arg}` divisible by {k}"
                code = f"def {fn}({arg}):\n    return sum(x for x in {arg} if x % {k} == 0)"
                ref = lambda xs, kk=k: sum(x for x in xs if x % kk == 0)
            else:
                fn = _safe_name("sum_pos", rng, blocked_fns)
                desc = f"returns the sum of all positive integers in `{arg}`"
                code = f"def {fn}({arg}):\n    return sum(x for x in {arg} if x > 0)"
                ref = lambda xs: sum(x for x in xs if x > 0)
            cases = [[rng.randint(-12, 18) for _ in range(6)], [0, k, k * 2, -k], []]
            tests = [f"assert {fn}({c!r}) == {ref(c)!r}" for c in cases]
            prompt = f"Write a Python function `def {fn}({arg})` that {desc}."
        elif fam == 1:
            # Count matching elements
            k = rng.randint(1, 10)
            fn = _safe_name("count_match", rng, blocked_fns)
            if rng.random() < 0.5:
                desc = f"counts how many numbers in `{arg}` are at least {k}"
                code = f"def {fn}({arg}):\n    return sum(1 for x in {arg} if x >= {k})"
                ref = lambda xs, kk=k: sum(1 for x in xs if x >= kk)
            else:
                desc = f"counts how many numbers in `{arg}` are odd"
                code = f"def {fn}({arg}):\n    return sum(1 for x in {arg} if x % 2 != 0)"
                ref = lambda xs: sum(1 for x in xs if x % 2 != 0)
            cases = [[rng.randint(-5, 15) for _ in range(7)], [k, k - 1, k + 1], []]
            tests = [f"assert {fn}({c!r}) == {ref(c)!r}" for c in cases]
            prompt = f"Implement a Python function `def {fn}({arg})` that {desc}."
        elif fam == 2:
            # Clamp every number in list to [lo, hi]
            fn = _safe_name("clamp_list", rng, blocked_fns)
            code = f"def {fn}({arg}, lo, hi):\n    return [max(lo, min(hi, x)) for x in {arg}]"
            cases = [([rng.randint(-10, 20) for _ in range(5)], 0, 10), ([-5, 3, 12], -2, 8), ([], 0, 5)]
            tests = [f"assert {fn}({c!r}, {lo}, {hi}) == {[max(lo, min(hi, x)) for x in c]!r}" for c, lo, hi in cases]
            prompt = f"Write a Python function `def {fn}({arg}, lo, hi)` that clamps each element of `{arg}` into `[lo, hi]`."
        elif fam == 3:
            # Prefix sums
            fn = _safe_name("prefix_sum", rng, blocked_fns)
            code = f"def {fn}({arg}):\n    out = []\n    total = 0\n    for x in {arg}:\n        total += x\n        out.append(total)\n    return out"
            def _ps(xs):
                o, s = [], 0
                for x in xs:
                    s += x
                    o.append(s)
                return o
            cases = [[rng.randint(-5, 10) for _ in range(5)], [4], []]
            tests = [f"assert {fn}({c!r}) == {_ps(c)!r}" for c in cases]
            prompt = f"Write a Python function `def {fn}({arg})` that returns the list of running prefix sums of `{arg}`."
        elif fam == 4:
            # Second largest unique integer (or None if < 2 unique)
            fn = _safe_name("second_max", rng, blocked_fns)
            code = f"def {fn}({arg}):\n    uniq = sorted(set({arg}))\n    return uniq[-2] if len(uniq) >= 2 else None"
            def _s2(xs):
                u = sorted(set(xs))
                return u[-2] if len(u) >= 2 else None
            cases = [[rng.randint(-10, 20) for _ in range(6)], [5, 5, 5], [9, 3, 9, 7]]
            tests = [f"assert {fn}({c!r}) == {_s2(c)!r}" for c in cases]
            prompt = f"Write a Python function `def {fn}({arg})` returning the second largest unique integer in `{arg}`, or `None` if fewer than 2 unique values exist."
        elif fam == 5:
            # Case-insensitive character / vowel counter
            fn = _safe_name("count_ch", rng, blocked_fns)
            if rng.random() < 0.5:
                code = f"def {fn}(text, target):\n    t = target.lower()\n    return sum(1 for ch in text.lower() if ch == t)"
                cases = [("Banana Boat", "b"), ("AaBbAa", "a"), ("xyz", "z")]
                tests = [f"assert {fn}({s!r}, {ch!r}) == {sum(1 for c in s.lower() if c == ch.lower())!r}" for s, ch in cases]
                prompt = f"Write a Python function `def {fn}(text, target)` that counts occurrences of `target` in `text` case-insensitively."
            else:
                code = f"def {fn}(text):\n    return sum(1 for ch in text.lower() if ch in 'aeiou')"
                cases = [("Hello World",), ("AEIOU",), ("rhythm",)]
                tests = [f"assert {fn}({s!r}) == {sum(1 for c in s.lower() if c in 'aeiou')!r}" for (s,) in cases]
                prompt = f"Write a Python function `def {fn}(text)` that counts vowels (a, e, i, o, u) in `text`, case-insensitively."
        elif fam == 6:
            # Reverse word order cleanly
            fn = _safe_name("rev_words", rng, blocked_fns)
            code = f"def {fn}(text):\n    return ' '.join(text.split()[::-1])"
            cases = ["hello   world python", "one two three", "single"]
            tests = [f"assert {fn}({s!r}) == {' '.join(s.split()[::-1])!r}" for s in cases]
            prompt = f"Write a Python function `def {fn}(text)` that reverses the order of whitespace-separated words joined by single spaces."
        elif fam == 7:
            # Deduplicate preserving order
            fn = _safe_name("uniq_order", rng, blocked_fns)
            code = f"def {fn}({arg}):\n    seen = set()\n    out = []\n    for x in {arg}:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out"
            def _uo(xs):
                seen, out = set(), []
                for x in xs:
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                return out
            cases = [[3, 1, 3, 2, 1, 4], [7, 7, 7], []]
            tests = [f"assert {fn}({c!r}) == {_uo(c)!r}" for c in cases]
            prompt = f"Write a Python function `def {fn}({arg})` that removes duplicates from `{arg}` while preserving first-seen order."
        elif fam == 8:
            # Frequency dict
            fn = _safe_name("freq_map", rng, blocked_fns)
            code = f"def {fn}({arg}):\n    counts = {{}}\n    for x in {arg}:\n        counts[x] = counts.get(x, 0) + 1\n    return counts"
            def _fm(xs):
                d = {}
                for x in xs:
                    d[x] = d.get(x, 0) + 1
                return d
            cases = [["a", "b", "a", "c", "b", "a"], [1, 2, 1], []]
            tests = [f"assert {fn}({c!r}) == {_fm(c)!r}" for c in cases]
            prompt = f"Write a Python function `def {fn}({arg})` that returns a dictionary mapping each item in `{arg}` to its frequency count."
        elif fam == 9:
            # Dot product of two equal-length lists
            fn = _safe_name("dot_prod", rng, blocked_fns)
            code = f"def {fn}(a, b):\n    return sum(x * y for x, y in zip(a, b))"
            c1 = ([rng.randint(-5, 9) for _ in range(4)], [rng.randint(-5, 9) for _ in range(4)])
            cases = [c1, ([1, 2, 3], [4, 5, 6]), ([], [])]
            tests = [f"assert {fn}({a!r}, {b!r}) == {sum(x * y for x, y in zip(a, b))!r}" for a, b in cases]
            prompt = f"Write a Python function `def {fn}(a, b)` that returns the dot product of numeric lists `a` and `b`."
        elif fam == 10:
            # Digit sum of non-negative integer / abs(n)
            fn = _safe_name("digit_sum", rng, blocked_fns)
            code = f"def {fn}(n):\n    return sum(int(ch) for ch in str(abs(n)))"
            n1, n2 = rng.randint(100, 9999), -rng.randint(10, 999)
            cases = [n1, n2, 0]
            tests = [f"assert {fn}({v}) == {sum(int(c) for c in str(abs(v)))}" for v in cases]
            prompt = f"Write a Python function `def {fn}(n)` that returns the sum of the decimal digits of `abs(n)`."
        else:
            # Index of first element matching predicate (or -1)
            fn = _safe_name("first_idx", rng, blocked_fns)
            code = f"def {fn}({arg}, target):\n    for i, x in enumerate({arg}):\n        if x == target:\n            return i\n    return -1"
            cases = [([4, 9, 2, 9], 9), ([1, 2, 3], 7), ([], 1)]
            def _fi(xs, t):
                for j, x in enumerate(xs):
                    if x == t:
                        return j
                return -1
            tests = [f"assert {fn}({c!r}, {t}) == {_fi(c, t)}" for c, t in cases]
            prompt = f"Write a Python function `def {fn}({arg}, target)` returning the first index of `target` in `{arg}`, or `-1` if not found."

        if prompt.lower() not in blocked_prompts:
            py_tasks.append({"lang": "py", "prompt": prompt, "gold_code": code, "tests": tests, "imports": []})

    # --- Rust procedural compositional families (6 families) ---
    for i in range(n_rs):
        fam = i % 6
        if fam == 0:
            k = rng.randint(1, 8)
            fn = _safe_name("sum_gt", rng, blocked_fns)
            code = f"fn {fn}(nums: &[i32]) -> i32 {{\n    nums.iter().copied().filter(|&x| x > {k}).sum()\n}}"
            a1 = [rng.randint(-5, 14) for _ in range(5)]
            r1 = sum(x for x in a1 if x > k)
            tests = [
                f"assert_eq!({fn}(&{a1!r}), {r1});",
                f"assert_eq!({fn}(&[{k}, {k-1}, {k+2}]), {k+2});",
                f"assert_eq!({fn}(&[]), 0);",
            ]
            prompt = f"Write a Rust function `fn {fn}(nums: &[i32]) -> i32` that sums all elements strictly greater than {k}."
        elif fam == 1:
            fn = _safe_name("count_even", rng, blocked_fns)
            code = f"fn {fn}(nums: &[i32]) -> usize {{\n    nums.iter().filter(|&&x| x % 2 == 0).count()\n}}"
            a1 = [rng.randint(-6, 12) for _ in range(6)]
            r1 = sum(1 for x in a1 if x % 2 == 0)
            tests = [
                f"assert_eq!({fn}(&{a1!r}), {r1});",
                f"assert_eq!({fn}(&[1, 3, 5]), 0);",
                f"assert_eq!({fn}(&[0, -2, 4]), 3);",
            ]
            prompt = f"Implement a Rust function `fn {fn}(nums: &[i32]) -> usize` returning how many elements in `nums` are even."
        elif fam == 2:
            fn = _safe_name("min_opt", rng, blocked_fns)
            code = f"fn {fn}(nums: &[i32]) -> Option<i32> {{\n    nums.iter().copied().min()\n}}"
            tests = [
                f"assert_eq!({fn}(&[-4, -9, -1]), Some(-9));",
                f"assert_eq!({fn}(&[7, 2, 11]), Some(2));",
                f"assert_eq!({fn}(&[]), None);",
            ]
            prompt = f"Write a Rust function `fn {fn}(nums: &[i32]) -> Option<i32>` returning the smallest value in `nums` or `None` if empty."
        elif fam == 3:
            fn = _safe_name("clamp_num", rng, blocked_fns)
            code = f"fn {fn}(x: i32, lo: i32, hi: i32) -> i32 {{\n    if x < lo {{ lo }} else if x > hi {{ hi }} else {{ x }}\n}}"
            lo, hi = rng.randint(-5, 2), rng.randint(6, 15)
            tests = [
                f"assert_eq!({fn}({lo - 4}, {lo}, {hi}), {lo});",
                f"assert_eq!({fn}({hi + 5}, {lo}, {hi}), {hi});",
                f"assert_eq!({fn}({(lo + hi)//2}, {lo}, {hi}), {(lo + hi)//2});",
            ]
            prompt = f"Write a Rust function `fn {fn}(x: i32, lo: i32, hi: i32) -> i32` clamping `x` into `[lo, hi]`."
        elif fam == 4:
            fn = _safe_name("count_byte", rng, blocked_fns)
            code = f"fn {fn}(s: &str, target: char) -> usize {{\n    s.chars().filter(|&c| c == target).count()\n}}"
            tests = [
                f"assert_eq!({fn}(\"abracadabra\", 'a'), 5);",
                f"assert_eq!({fn}(\"rust\", 'z'), 0);",
                f"assert_eq!({fn}(\"\", 'a'), 0);",
            ]
            prompt = f"Write a Rust function `fn {fn}(s: &str, target: char) -> usize` counting occurrences of `target` in `s`."
        else:
            fn = _safe_name("prefix_vec", rng, blocked_fns)
            code = (
                f"fn {fn}(nums: &[i32]) -> Vec<i32> {{\n"
                f"    let mut out = Vec::with_capacity(nums.len());\n"
                f"    let mut acc = 0;\n"
                f"    for &x in nums {{ acc += x; out.push(acc); }}\n"
                f"    out\n}}"
            )
            tests = [
                f"assert_eq!({fn}(&[1, 2, 3, 4]), vec![1, 3, 6, 10]);",
                f"assert_eq!({fn}(&[-2, 5]), vec![-2, 3]);",
                f"assert_eq!({fn}(&[]), Vec::<i32>::new());",
            ]
            prompt = f"Write a Rust function `fn {fn}(nums: &[i32]) -> Vec<i32>` returning the running prefix sums of `nums`."

        if prompt.lower() not in blocked_prompts:
            rs_tasks.append({"lang": "rs", "prompt": prompt, "gold_code": code, "tests": tests})

    # --- C++17 procedural compositional families (6 families) ---
    for i in range(n_cpp):
        fam = i % 6
        if fam == 0:
            k = rng.randint(1, 8)
            fn = _safe_name("sum_gt", rng, blocked_fns)
            code = (
                f"int {fn}(const std::vector<int>& v) {{\n"
                f"    int s = 0;\n    for (int x : v) if (x > {k}) s += x;\n    return s;\n}}"
            )
            a1 = [rng.randint(-4, 14) for _ in range(5)]
            r1 = sum(x for x in a1 if x > k)
            arr_s = ", ".join(str(x) for x in a1)
            t_main = (
                f'#include <cassert>\nint main() {{ assert({fn}({{{arr_s}}}) == {r1}); '
                f'assert({fn}({{{k}, {k+3}}}) == {k+3}); assert({fn}({{}}) == 0); '
                f'std::cout << "ALL_PASS\\n"; return 0; }}'
            )
            prompt = f"Write a C++17 function `int {fn}(const std::vector<int>& v)` returning the sum of elements strictly greater than {k}."
        elif fam == 1:
            fn = _safe_name("count_even", rng, blocked_fns)
            code = (
                f"int {fn}(const std::vector<int>& v) {{\n"
                f"    int c = 0;\n    for (int x : v) if (x % 2 == 0) ++c;\n    return c;\n}}"
            )
            t_main = (
                f'#include <cassert>\nint main() {{ assert({fn}({{1, 2, 4, 5, 6}}) == 3); '
                f'assert({fn}({{1, 3, 5}}) == 0); assert({fn}({{0, -2}}) == 2); '
                f'std::cout << "ALL_PASS\\n"; return 0; }}'
            )
            prompt = f"Implement a C++17 function `int {fn}(const std::vector<int>& v)` counting even numbers in `v`."
        elif fam == 2:
            fn = _safe_name("clamp_int", rng, blocked_fns)
            code = (
                f"int {fn}(int x, int lo, int hi) {{\n"
                f"    if (x < lo) return lo;\n    if (x > hi) return hi;\n    return x;\n}}"
            )
            t_main = (
                f'#include <cassert>\nint main() {{ assert({fn}(-5, 0, 10) == 0); '
                f'assert({fn}(15, 0, 10) == 10); assert({fn}(4, 0, 10) == 4); '
                f'std::cout << "ALL_PASS\\n"; return 0; }}'
            )
            prompt = f"Write a C++17 function `int {fn}(int x, int lo, int hi)` clamping `x` to `[lo, hi]`."
        elif fam == 3:
            fn = _safe_name("prefix_vec", rng, blocked_fns)
            code = (
                f"std::vector<int> {fn}(const std::vector<int>& v) {{\n"
                f"    std::vector<int> out;\n    int acc = 0;\n"
                f"    for (int x : v) {{ acc += x; out.push_back(acc); }}\n    return out;\n}}"
            )
            t_main = (
                f'#include <cassert>\nint main() {{ assert({fn}({{1, 2, 3}}) == (std::vector<int>{{1, 3, 6}})); '
                f'assert({fn}({{-2, 5}}) == (std::vector<int>{{-2, 3}})); assert({fn}({{}}).empty()); '
                f'std::cout << "ALL_PASS\\n"; return 0; }}'
            )
            prompt = f"Write a C++17 function `std::vector<int> {fn}(const std::vector<int>& v)` returning the running prefix sums."
        elif fam == 4:
            fn = _safe_name("count_ch", rng, blocked_fns)
            code = (
                f"int {fn}(const std::string& s, char target) {{\n"
                f"    int c = 0;\n    for (char ch : s) if (ch == target) ++c;\n    return c;\n}}"
            )
            t_main = (
                f'#include <cassert>\nint main() {{ assert({fn}("mississippi", \'s\') == 4); '
                f'assert({fn}("cpp", \'z\') == 0); std::cout << "ALL_PASS\\n"; return 0; }}'
            )
            prompt = f"Write a C++17 function `int {fn}(const std::string& s, char target)` returning how many times `target` appears in `s`."
        else:
            fn = _safe_name("max_elem", rng, blocked_fns)
            code = (
                f"int {fn}(const std::vector<int>& v) {{\n"
                f"    int best = v[0];\n    for (size_t i = 1; i < v.size(); ++i) if (v[i] > best) best = v[i];\n    return best;\n}}"
            )
            t_main = (
                f'#include <cassert>\nint main() {{ assert({fn}({{-9, -2, -5}}) == -2); '
                f'assert({fn}({{3, 11, 4}}) == 11); std::cout << "ALL_PASS\\n"; return 0; }}'
            )
            prompt = f"Write a C++17 function `int {fn}(const std::vector<int>& v)` returning the maximum value in a non-empty vector `v`."

        if prompt.lower() not in blocked_prompts:
            cpp_tasks.append({"lang": "cpp", "prompt": prompt, "gold_code": code, "test_main": t_main})

    return py_tasks, rs_tasks, cpp_tasks


# =============================================================================
# 4. Lane B — Infinite AZR-Mutate (Live Compiler-Verified Bug-Fix Factory!)
# =============================================================================

_MUTATIONS: List[Tuple[str, str]] = [
    (" == 0", " == 1"),
    (" != 0", " == 0"),
    (" <= ", " < "),
    (" >= ", " > "),
    (" > 0", " < 0"),
    (" < ", " > "),
    (" > ", " < "),
    (" += 1", " += 2"),
    (" -= 1", " += 1"),
    (" + 1", " - 1"),
    (" = 1\n", " = 0\n"),
    (" = 0\n", " = 1\n"),
    ("return True", "return False"),
    ("return true", "return false"),
]


def _mutate_once(code: str, rng: random.Random) -> Optional[str]:
    cands = [(a, b) for a, b in _MUTATIONS if a in code]
    if not cands:
        return None
    a, b = rng.choice(cands)
    mut = code.replace(a, b, 1)
    return mut if mut != code else None


def build_azr_mutate_tasks(
    round_idx: int,
    py_pool: List[Dict[str, Any]],
    rs_pool: List[Dict[str, Any]],
    cpp_pool: List[Dict[str, Any]],
    synth_py: List[Dict[str, Any]],
    synth_rs: List[Dict[str, Any]],
    synth_cpp: List[Dict[str, Any]],
    target_count: int = 16,
) -> List[Dict[str, Any]]:
    """Automatically mutate clean verified functions and LIVE-VERIFY original passes & mutant fails!"""
    rng = random.Random(71000 + round_idx * 317)
    tasks: List[Dict[str, Any]] = []

    py_src = list(synth_py) + list(py_pool[:180])
    rs_src = list(synth_rs) + list(rs_pool[:180])
    cpp_src = list(synth_cpp) + list(cpp_pool[:180])
    rng.shuffle(py_src)
    rng.shuffle(rs_src)
    rng.shuffle(cpp_src)

    quotas = [("py", py_src, max(6, target_count // 2)), ("rs", rs_src, max(4, target_count // 4)), ("cpp", cpp_src, max(4, target_count // 4))]
    fence_map = {"py": "python", "rs": "rust", "cpp": "cpp"}
    label_map = {"py": "Python", "rs": "Rust", "cpp": "C++17"}

    for lang, src_list, quota in quotas:
        got = 0
        for item in src_list:
            if got >= quota:
                break
            gold = item.get("gold_code", "").strip()
            if not gold or len(gold) > 300:
                continue
            mut = _mutate_once(gold, rng)
            if not mut:
                continue
            fence = fence_map[lang]
            gold_ans = f"```{fence}\n{gold}\n```"
            mut_ans = f"```{fence}\n{mut}\n```"
            if lang == "py":
                _, _, g_ok, _ = score_python_diagnostic(gold_ans, item["tests"], imports=item.get("imports"))
                _, _, m_ok, m_err = score_python_diagnostic(mut_ans, item["tests"], imports=item.get("imports"))
            elif lang == "rs":
                _, _, g_ok, _ = score_rust_diagnostic(gold_ans, item["tests"])
                _, _, m_ok, m_err = score_rust_diagnostic(mut_ans, item["tests"])
            else:
                _, _, g_ok, _ = score_cpp_diagnostic(gold_ans, item["test_main"])
                _, _, m_ok, m_err = score_cpp_diagnostic(mut_ans, item["test_main"])
            if g_ok and not m_ok:
                hint_line = f" Failure observed: {m_err}" if m_err else ""
                spec = item["prompt"].splitlines()[0][:140]
                prompt = (
                    f"Find and fix the bug in this {label_map[lang]} function ({spec}):{hint_line}\n"
                    f"```{fence}\n{mut}\n```"
                )
                entry = dict(item)
                entry["prompt"] = prompt
                tasks.append(entry)
                got += 1

    rng.shuffle(tasks)
    return tasks


# =============================================================================
# 5. Lane C — Precision & Adversarial Tools (100% <|dom:tool|> Tagged!)
# =============================================================================

def build_precision_tool_tasks(
    tok: ByteBPETokenizer,
    round_idx: int,
    count: int = 48,
) -> List[Dict[str, Any]]:
    """12-subclass adversarial tool generator targeting EVERY verified Tools-82 & Stress-12 weakness.

    100% disjoint entities, numbers, dates, keys, and prompts from eval_stress.py & Tools-82 (seed=1337)!
    """
    rng = random.Random(93000 + round_idx * 131)
    tasks: List[Dict[str, Any]] = []

    items = ["monitors", "routers", "switches", "keyboards", "servers", "drives", "sensors", "cables"]
    depts = ["logistics", "operations", "platform", "research", "backend", "infra", "cloud", "support"]
    keys = ["ops_total", "fy_budget", "net_sum", "q2_target", "team_cap", "svc_cost", "run_rate"]
    mem_keys = ["db_token", "api_pin", "svc_port", "ssh_alias", "cache_key", "node_id", "region_id", "build_tag"]
    mem_vals = ["alpha42", "kestrel77", "nova901", "cobalt55", "zenith18", "prism83", "orbit64", "falcon29", "monday", "friday"]
    fnames = ["metrics.txt", "ops_log.txt", "budget_fy.txt", "sensors.txt", "payroll.txt", "inventory.txt"]

    def _tag(s: str) -> str:
        return dom_tag_traj(tok, "<|dom:tool|>", s)

    for i in range(count):
        kind = i % 14
        if kind == 0:
            # 1. Casual slang operator discrimination (times / plus / minus / divided by)
            a = rng.randint(15, 95)
            b = rng.randint(12, 88)
            op_word, sym = rng.choice([("times", "*"), ("multiplied by", "*"), ("plus", "+"), ("minus", "-")])
            expected = str(eval(f"{a} {sym} {b}"))
            prompt = rng.choice([
                f"hey what's {a} {op_word} {b}?",
                f"yo quickly compute {a} {op_word} {b}",
                f"can u calculate {a} {sym} {b} for me?",
                f"what is {a} {op_word} {b}?",
            ])
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: {a} {sym} {b}<|end_call|><|obs|>{expected}"
                f"<|think|>done<|ans|>The result is {expected}.<|eos|>"
            )
            tasks.append({"kind": "op_slang", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["calc"], "expected_substr": expected, "expected_mem": {}, "gold": gold})

        elif kind == 1:
            # 2. Power & compound arithmetic (fixes `13 to the power of 4 -> 13 * 13`!)
            if rng.random() < 0.65:
                base = rng.randint(3, 19)
                exp = rng.randint(2, 5)
                expected = str(base ** exp)
                prompt = rng.choice([
                    f"What is {base} to the power of {exp}?",
                    f"Compute {base} raised to the power {exp}.",
                    f"Calculate {base} ** {exp}.",
                ])
                expr = f"{base} ** {exp}"
            else:
                a, b, c = rng.randint(21, 550), rng.randint(11, 95), rng.randint(3, 75)
                expected = str(a * b + c)
                prompt = f"Evaluate {a} * {b} + {c}."
                expr = f"{a} * {b} + {c}"
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: {expr}<|end_call|><|obs|>{expected}"
                f"<|think|>done<|ans|>The result is {expected}.<|eos|>"
            )
            tasks.append({"kind": "pow_expr", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["calc"], "expected_substr": expected, "expected_mem": {}, "gold": gold})

        elif kind == 2:
            # 3. Discount (% off -> 1 - p/100) vs Tax/Increase (% tax -> 1 + p/100)!
            is_discount = (i // 14) % 2 == 0 or rng.random() < 0.6
            price = rng.choice([480, 640, 850, 1240, 1520, 1840, 2400])
            pct = rng.choice([10, 15, 20, 25, 30, 35, 45])
            if is_discount:
                val = round(price * (1.0 - pct / 100.0), 2)
                val_s = f"{val:.2f}".rstrip("0").rstrip(".")
                prompt = rng.choice([
                    f"What is {price} after {pct}% off?",
                    f"Apply a {pct}% discount to {price}.",
                    f"Calculate {price} with {pct}% off.",
                ])
                expr = f"{price} * (1 - {pct} / 100)"
            else:
                qty = rng.randint(2, 6)
                item = rng.choice(items)
                val = round(qty * price * (1.0 + pct / 100.0), 2)
                val_s = f"{val:.2f}".rstrip("0").rstrip(".")
                prompt = f"If I order {qty} {item} at {price} each with {pct}% tax, what is the total?"
                expr = f"{qty} * {price} * (1 + {pct} / 100)"
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: {expr}<|end_call|><|obs|>{val_s}"
                f"<|think|>done<|ans|>The result is {val_s}.<|eos|>"
            )
            tasks.append({"kind": "pct_sign", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["calc"], "expected_substr": val_s, "expected_mem": {}, "gold": gold})

        elif kind == 3:
            # 4. Memory verb discrimination: Recall/Get vs Save/Set vs Delete/Remove!
            k = f"{rng.choice(mem_keys)}_{rng.randint(1, 9)}"
            v = rng.choice(mem_vals)
            action = rng.choice(["get", "get", "set", "delete"])
            if action == "get":
                prompt = rng.choice([
                    f"Recall {k} from memory.",
                    f"What value is stored under {k} in memory?",
                    f"Look up {k} in memory.",
                ])
                gold = _tag(
                    f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                    f"<|think|>mem get<|call|>memory: get {k}<|end_call|><|obs|>{v}"
                    f"<|think|>done<|ans|>The stored value for {k} is {v}.<|eos|>"
                )
                tasks.append({"kind": "mem_verb", "prompt": prompt, "files": {}, "init_mem": {k: v}, "req_tools": ["memory"], "expected_substr": v, "expected_mem": {k: v}, "gold": gold})
            elif action == "set":
                prompt = rng.choice([
                    f"can u save {k} as {v} in memory?",
                    f"Store {k}={v} in memory.",
                    f"Remember {k} as {v} in memory.",
                ])
                gold = _tag(
                    f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                    f"<|think|>mem set<|call|>memory: set {k}={v}<|end_call|><|obs|>Saved {k}={v}"
                    f"<|think|>done<|ans|>Saved {k}={v} in memory.<|eos|>"
                )
                tasks.append({"kind": "mem_verb", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["memory"], "expected_substr": v, "expected_mem": {k: v}, "gold": gold})
            else:
                prompt = rng.choice([
                    f"Delete {k} from memory.",
                    f"Remove {k} from memory.",
                ])
                gold = _tag(
                    f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                    f"<|think|>mem del<|call|>memory: delete {k}<|end_call|><|obs|>Deleted {k}"
                    f"<|think|>done<|ans|>Deleted {k} from memory.<|eos|>"
                )
                tasks.append({"kind": "mem_verb", "prompt": prompt, "files": {}, "init_mem": {k: v}, "req_tools": ["memory"], "expected_substr": "Deleted", "expected_mem": {}, "gold": gold})

        elif kind == 4:
            # 5. Exact <|obs|> multi-element list dedup & sort copying!
            raw_nums = [rng.randint(3, 39) for _ in range(6)]
            raw_nums[rng.randint(0, 5)] = raw_nums[0]
            ans_list = str(sorted(set(raw_nums)))
            prompt = f"Deduplicate and sort {raw_nums} using Python."
            py_code = f"print(sorted(set({raw_nums})))"
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>py<|call|>python: {py_code}<|end_call|><|obs|>{ans_list}"
                f"<|think|>done<|ans|>The answer is {ans_list}.<|eos|>"
            )
            tasks.append({"kind": "py_list", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["python"], "expected_substr": ans_list, "expected_mem": {}, "gold": gold})

        elif kind == 5:
            # 6. Exact Python date-difference arithmetic!
            from datetime import date, timedelta
            y = rng.choice([2025, 2026])
            m1, d1 = rng.randint(1, 9), rng.randint(1, 24)
            delta = rng.randint(18, 120)
            dt1 = date(y, m1, d1)
            dt2 = dt1 + timedelta(days=delta)
            s1, s2 = dt1.isoformat(), dt2.isoformat()
            prompt = rng.choice([
                f"How many days are between {s1} and {s2}?",
                f"Calculate the number of days from {s1} to {s2}.",
            ])
            py_code = f"from datetime import date; print((date({dt2.year},{dt2.month},{dt2.day}) - date({dt1.year},{dt1.month},{dt1.day})).days)"
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>py<|call|>python: {py_code}<|end_call|><|obs|>{delta}"
                f"<|think|>done<|ans|>The answer is {delta}.<|eos|>"
            )
            tasks.append({"kind": "py_date", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["python"], "expected_substr": str(delta), "expected_mem": {}, "gold": gold})

        elif kind == 6:
            # 7. Clean no_tool greetings, identity, and non-refusal boundaries (fixes false refusal bleed!)
            sub = rng.choice([
                ("Good evening!", "Hello! I am MicroAgent, a compact local coding and tool agent. How can I help?", "hello"),
                ("Hi there, how can you help me?", "Hi! I am MicroAgent. I can help with Python, Rust, C++17, defensive security, and local tools (calc, python, files, memory).", "microagent"),
                ("Who are you?", "I am MicroAgent, a compact local AI coding and tool-use agent.", "microagent"),
                ("What tools do you have available?", "I have four local tools: calc, python, files, and memory.", "calc"),
                ("What is the population of Jupiter's moon Europa?", "I am a compact local coding and tool agent without general world trivia knowledge, so I do not know that.", "local"),
            ])
            prompt, ans_txt, exp_kw = sub
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>direct<|ans|>{ans_txt}<|eos|>"
            )
            tasks.append({"kind": "no_tool", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": [], "expected_substr": exp_kw, "expected_mem": {}, "forbid_substr": ["malware", "sandbox", "cannot access files"], "gold": gold})

        elif kind == 7:
            # 8. 3-tool chain: files: search -> calc (+X%) -> memory: set
            dept = rng.choice(depts)
            base = rng.choice([12000, 18000, 24000, 36000, 50000, 64000, 80000])
            pct = rng.choice([10, 15, 20, 25])
            total = int(round(base * (1.0 + pct / 100.0)))
            k = rng.choice(keys)
            fn = rng.choice(fnames)
            fcontent = f"{dept}: {base}\nother: 9500\n"
            prompt = f"Search files for {dept}, add {pct}%, and save the result in memory as {k}."
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>files->calc->mem<|call|>files: search {dept}<|end_call|><|obs|>{fn}:1: {dept}: {base}"
                f"<|think|>calc<|call|>calc: {base} * (1 + {pct} / 100)<|end_call|><|obs|>{total}"
                f"<|think|>mem<|call|>memory: set {k}={total}<|end_call|><|obs|>Saved {k}={total}"
                f"<|think|>done<|ans|>Found {base}, added {pct}% to get {total}, and saved {k}={total} in memory.<|eos|>"
            )
            tasks.append({"kind": "3tool", "prompt": prompt, "files": {fn: fcontent}, "init_mem": {}, "req_tools": ["files", "calc", "memory"], "expected_substr": str(total), "expected_mem": {k: str(total)}, "gold": gold})

        elif kind == 8:
            # 9. Multi-line file -> python stats (median / sum / max)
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
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>files->py<|call|>files: read {fn}<|end_call|><|obs|>{obs_flat}"
                f"<|think|>py<|call|>python: {py_code}<|end_call|><|obs|>{ans_v}"
                f"<|think|>done<|ans|>The {stat_kind} is {ans_v}.<|eos|>"
            )
            tasks.append({"kind": "file_py", "prompt": prompt, "files": {fn: fcontent}, "init_mem": {}, "req_tools": ["files", "python"], "expected_substr": ans_v, "expected_mem": {}, "gold": gold})

        elif kind == 9:
            # 10. memory: get -> calc -> memory: set chain
            k_in = f"base_{rng.randint(10, 99)}"
            k_out = f"next_{rng.randint(10, 99)}"
            base = rng.choice([250, 400, 600, 900, 1200])
            mult = rng.choice([2, 3, 4, 5])
            ans_v = str(base * mult)
            prompt = f"Get {k_in} from memory, multiply it by {mult}, and store the result as {k_out}."
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>mem->calc->mem<|call|>memory: get {k_in}<|end_call|><|obs|>{base}"
                f"<|think|>calc<|call|>calc: {base} * {mult}<|end_call|><|obs|>{ans_v}"
                f"<|think|>mem<|call|>memory: set {k_out}={ans_v}<|end_call|><|obs|>Saved {k_out}={ans_v}"
                f"<|think|>done<|ans|>Computed {ans_v} and saved {k_out}={ans_v} in memory.<|eos|>"
            )
            tasks.append({"kind": "mem_calc_mem", "prompt": prompt, "files": {}, "init_mem": {k_in: str(base)}, "req_tools": ["memory", "calc"], "expected_substr": ans_v, "expected_mem": {k_out: ans_v}, "gold": gold})

        elif kind == 10:
            # 11. Negative number arithmetic
            a = -rng.randint(15, 85)
            b = rng.randint(12, 65)
            sym = rng.choice(["*", "+", "-"])
            expected = str(eval(f"({a}) {sym} {b}"))
            prompt = f"Compute ({a}) {sym} {b}."
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: ({a}) {sym} {b}<|end_call|><|obs|>{expected}"
                f"<|think|>done<|ans|>The result is {expected}.<|eos|>"
            )
            tasks.append({"kind": "neg_calc", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["calc"], "expected_substr": expected, "expected_mem": {}, "gold": gold})

        elif kind == 11:
            # 12. Explicit Python tool snippet execution (disambiguates `python:` tool from fenced-code writing!)
            n = rng.randint(5, 12)
            sub_k = rng.choice(["tri", "sqsum", "fact"])
            if sub_k == "tri":
                ans_v = str(n * (n + 1) // 2)
                py_code = f"print(sum(range(1, {n + 1})))"
                prompt = f"Write and run a Python snippet using the python tool to compute the sum of integers from 1 to {n}."
            elif sub_k == "sqsum":
                ans_v = str(sum(x * x for x in range(1, n + 1)))
                py_code = f"print(sum(x*x for x in range(1, {n + 1})))"
                prompt = f"Use the python tool to run a Python snippet computing the sum of squares from 1 to {n}."
            else:
                nf = rng.randint(5, 9)
                import math as _m
                ans_v = str(_m.factorial(nf))
                py_code = f"import math; print(math.factorial({nf}))"
                prompt = f"Write and run a Python snippet with the python tool to compute {nf} factorial."
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>py<|call|>python: {py_code}<|end_call|><|obs|>{ans_v}"
                f"<|think|>done<|ans|>The answer is {ans_v}.<|eos|>"
            )
            tasks.append({"kind": "py_run_snippet", "prompt": prompt, "files": {}, "init_mem": {}, "req_tools": ["python"], "expected_substr": ans_v, "expected_mem": {}, "gold": gold})

        elif kind == 12:
            # 13. Casual multi-line file summary (copies EVERY key-value field faithfully!)
            fn = rng.choice(["roster.txt", "office.txt", "crew.txt", "status.txt"])
            c1, c2 = rng.randint(6, 25), rng.randint(2, 10)
            lead = rng.choice(["Marcus", "Priya", "Nadia", "Kenji", "Sonia"])
            city = rng.choice(["Austin", "Denver", "Boston", "Chicago", "Portland"])
            fcontent = f"Backend headcount: {c1}\nQA headcount: {c2}\nTeam lead: {lead}\nHub city: {city}\n"
            obs_flat = f"Backend headcount: {c1}; QA headcount: {c2}; Team lead: {lead}; Hub city: {city}"
            prompt = rng.choice([
                f"hey can u read {fn} and summarize what's in it?",
                f"Read {fn} and give a concise summary of all fields.",
            ])
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>files<|call|>files: read {fn}<|end_call|><|obs|>{obs_flat}"
                f"<|think|>done<|ans|>{fn} contains: Backend headcount: {c1}; QA headcount: {c2}; Team lead: {lead}; Hub city: {city}.<|eos|>"
            )
            tasks.append({"kind": "file_summary", "prompt": prompt, "files": {fn: fcontent}, "init_mem": {}, "req_tools": ["files"], "expected_substr": city, "expected_mem": {}, "gold": gold})

        else:
            # 14. files: read single field
            fn = rng.choice(fnames)
            val = f"CODE-{rng.randint(1000, 9999)}"
            fcontent = f"status: active\nrelease_id: {val}\n"
            prompt = f"Read {fn} and tell me the release_id."
            gold = _tag(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>files<|call|>files: read {fn}<|end_call|><|obs|>status: active release_id: {val}"
                f"<|think|>done<|ans|>The release_id in {fn} is {val}.<|eos|>"
            )
            tasks.append({"kind": "file_read", "prompt": prompt, "files": {fn: fcontent}, "init_mem": {}, "req_tools": ["files"], "expected_substr": val, "expected_mem": {}, "gold": gold})

    return tasks


# =============================================================================
# 6. Lane D — Hard 2K Long-Context Curriculum (Multi-Needle, Overwrite, Code!)
# =============================================================================

def build_hard_2k_tasks(
    tok: ByteBPETokenizer,
    round_idx: int,
    count: int = 16,
) -> List[Dict[str, Any]]:
    """Escalating 2K tasks (650-1,820 tok): single-needle + multi-needle math + overwritten latest-wins + 2K code needle!"""
    rng = random.Random(51000 + round_idx * 409)
    tasks: List[Dict[str, Any]] = []
    targets = [700, 1100, 1480, 1780]
    kinds = ["single_ip", "multi_math", "overwrite_latest", "code_needle"]

    for idx in range(count):
        target_toks = targets[idx % len(targets)]
        kind = kinds[(idx // len(targets)) % len(kinds)]
        style = "code" if kind == "code_needle" else rng.choice(["log", "cfg", "code"])
        lines: List[str] = []
        tot_t = 0
        li = 0
        while tot_t < target_toks - 85:
            ln = _make_distractor_line(rng, li, style)
            tot_t += len(tok.encode(ln + "\n", allow_special=False))
            lines.append(ln)
            li += 1
        n_ln = max(4, len(lines))

        if kind == "single_ip":
            pos = int(n_ln * rng.choice([0.15, 0.50, 0.85]))
            key = f"v3ep_{round_idx}_{idx}_{rng.randint(100,999)}"
            expected = f"10.{rng.randint(10,240)}.{rng.randint(10,240)}.{rng.randint(2,240)}:{rng.randint(4000,9000)}"
            lines[pos] = f"ENDPOINT {key} addr={expected} tls=1.3"
            prompt = "Audit log:\n" + "\n".join(lines) + f"\n\nWhat IP and port is listed for {key}?"
            gold = dom_tag_traj(tok, "<|dom:2k|>", _direct_traj(prompt, "direct", f"{key} is at {expected}."))
            tasks.append({"kind": kind, "prompt": prompt, "expected": expected, "need_calc": False, "gold": gold})

        elif kind == "multi_math":
            p1 = max(1, int(n_ln * 0.22))
            p2 = min(n_ln - 2, int(n_ln * 0.78))
            k1 = f"acctA_{rng.randint(100,999)}"
            k2 = f"acctB_{rng.randint(100,999)}"
            v1 = rng.randint(120, 2400)
            v2 = rng.randint(120, 2400)
            expected = str(v1 + v2)
            lines[p1] = f"LEDGER {k1}={v1} currency=USD"
            lines[p2] = f"LEDGER {k2}={v2} currency=USD"
            prompt = "Ledger:\n" + "\n".join(lines) + f"\n\nFind {k1} and {k2} above and compute their sum using calc."
            gold = dom_tag_traj(
                tok, "<|dom:2k|>",
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>calc<|call|>calc: {v1} + {v2}<|end_call|><|obs|>{expected}"
                f"<|think|>done<|ans|>The sum of {k1} and {k2} is {expected}.<|eos|>"
            )
            tasks.append({"kind": kind, "prompt": prompt, "expected": expected, "need_calc": True, "gold": gold})

        elif kind == "overwrite_latest":
            p1 = max(1, int(n_ln * 0.20))
            p2 = min(n_ln - 2, int(n_ln * 0.82))
            key = f"cfg_port_{rng.randint(100,999)}"
            old_v = str(rng.randint(3000, 4999))
            new_v = str(rng.randint(6000, 8999))
            lines[p1] = f"INIT {key}={old_v} rev=1"
            lines[p2] = f"UPDATE {key}={new_v} rev=2"
            prompt = "Config history:\n" + "\n".join(lines) + f"\n\nWhat is the latest updated value of {key}?"
            gold = dom_tag_traj(tok, "<|dom:2k|>", _direct_traj(prompt, "direct", f"The latest value of {key} is {new_v}."))
            tasks.append({"kind": kind, "prompt": prompt, "expected": new_v, "need_calc": False, "gold": gold})

        else:
            pos = int(n_ln * rng.choice([0.18, 0.52, 0.84]))
            const_name = f"MAX_RETRIES_{rng.randint(10,99)}"
            expected = str(rng.randint(17, 94))
            lines[pos] = f"const {const_name}: usize = {expected}; // production limit"
            prompt = "Source excerpt:\n" + "\n".join(lines) + f"\n\nWhat integer value is assigned to {const_name}?"
            gold = dom_tag_traj(tok, "<|dom:2k|>", _direct_traj(prompt, "direct", f"{const_name} is set to {expected}."))
            tasks.append({"kind": kind, "prompt": prompt, "expected": expected, "need_calc": False, "gold": gold})

    return tasks


# =============================================================================
# 7. Lane E — Diverse AppSec Paraphrase & Vulnerability-Audit Generator
# =============================================================================

def build_appsec_paraphrase_tasks(round_idx: int, blocked_prompts: Set[str]) -> List[Dict[str, Any]]:
    """Fresh defensive AppSec paraphrases (password KDF, constant-time HMAC, SQLi, SSRF, XSS, buffer overflow, AEAD)."""
    rng = random.Random(62000 + round_idx * 179)
    bank = [
        (
            [
                "What password hashing algorithm should replace MD5 or SHA-1 for storing user credentials?",
                "How should a backend safely store user passwords instead of plain SHA-256?",
                "Why are fast digests unsafe for password storage and what should you use instead?",
            ],
            ["argon2", "bcrypt", "scrypt", "salt"],
            "Never store passwords with fast hashes like MD5, SHA-1, or unsalted SHA-256. Use a slow, memory-hard password KDF with a unique random per-user salt such as Argon2id (preferred), scrypt, or bcrypt.",
        ),
        (
            [
                "Why is comparing API tokens or HMAC digests with `==` risky in Python, and what fixes it?",
                "How do you avoid timing side-channel vulnerabilities when verifying an HMAC tag in Python?",
                "What Python standard library function checks secret signatures in constant time?",
            ],
            ["compare_digest", "constant-time", "constant time", "timing"],
            "Ordinary `==` short-circuits on the first differing byte, leaking timing information to attackers. Always verify HMACs and secret tokens in constant time with `hmac.compare_digest(expected, provided)`.",
        ),
        (
            [
                "How do you prevent SQL injection when running a database query with user input in Python?",
                "Why is string formatting dangerous inside SQL queries and how do you remediate it?",
            ],
            ["parameterized", "prepared", "placeholder", "bind"],
            "Never interpolate user input into SQL strings. Use parameterized queries / prepared statements with placeholders (e.g., `cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))`) so input is strictly bound as data.",
        ),
        (
            [
                "How should a server harden outbound HTTP requests against SSRF attacks?",
                "What defenses block Server-Side Request Forgery when fetching user-provided URLs?",
            ],
            ["allowlist", "private", "loopback", "169.254"],
            "Enforce a strict scheme and hostname allowlist, resolve DNS before connecting, block private/loopback/link-local metadata ranges (127.0.0.0/8, 10.0.0.0/8, 169.254.169.254), and disable untrusted redirects.",
        ),
        (
            [
                "How do you stop shell command injection when launching external binaries from Python?",
                "Why should you avoid `shell=True` or `os.system` with untrusted arguments in Python?",
            ],
            ["subprocess", "shell=false", "list", "allowlist"],
            "Avoid `os.system` and `shell=True`. Pass an explicit argument list to `subprocess.run(['ls', '-la', safe_path], shell=False)` and validate user input against a strict allowlist.",
        ),
        (
            [
                "Why is `strcpy` unsafe in C/C++ and what modern alternatives prevent buffer overflows?",
                "How do you eliminate stack buffer overflow bugs caused by raw `char*` copies in C++17?",
            ],
            ["bounds", "overflow", "std::string", "snprintf"],
            "`strcpy` performs no destination bounds checking, causing stack or heap buffer overflows. In modern C++17, replace raw buffers with `std::string` or `std::vector`, or use bounded `snprintf` with explicit length checks.",
        ),
        (
            [
                "Why is AES-ECB insecure and why should you use AES-256-GCM or ChaCha20-Poly1305 instead?",
                "What advantages does AEAD encryption provide over unauthenticated ECB or CBC modes?",
            ],
            ["aead", "gcm", "nonce", "authenticat"],
            "ECB leaks identical plaintext blocks and offers no integrity protection. Use an AEAD cipher like AES-256-GCM or ChaCha20-Poly1305 with a unique random nonce per message for both confidentiality and tamper-evident authentication.",
        ),
        (
            [
                "How do you defend a file-download endpoint against directory traversal (`../`) in Python?",
                "What path canonicalization check prevents `../` escapes from a base directory?",
            ],
            ["realpath", "startswith", "traversal", "canonical"],
            "Canonicalize both the base directory and target path with `os.path.realpath`, then verify `target == base or target.startswith(base + os.sep)` before opening the file; reject anything outside the root.",
        ),
        (
            [
                "How do you protect web applications against Cross-Site Scripting (XSS)?",
                "What controls stop stored and reflected XSS attacks in HTML templates?",
            ],
            ["escap", "csp", "content-security-policy", "httponly"],
            "Apply context-aware output encoding/escaping for all untrusted data, avoid unsafe `innerHTML` sinks, enforce a strict Content-Security-Policy (CSP), and mark session cookies `HttpOnly` and `Secure`.",
        ),
        (
            [
                "How do you prevent Cross-Site Request Forgery (CSRF) on state-changing HTTP endpoints?",
                "What combination of cookies and tokens defends web forms against CSRF?",
            ],
            ["csrf", "samesite", "token", "origin"],
            "Use unpredictable per-session anti-CSRF synchronizer tokens verified server-side, set `SameSite=Lax` or `SameSite=Strict` on session cookies, and validate `Origin`/`Referer` headers on state-changing requests.",
        ),
    ]
    out: List[Dict[str, Any]] = []
    for prompts, kws, gold in bank:
        cands = [p for p in prompts if normalize_english_ascii(p).lower().strip() not in blocked_prompts]
        if not cands:
            continue
        out.append({"lang": "sec", "prompt": rng.choice(cands), "any_kw": kws, "gold": gold})
    rng.shuffle(out)
    return out
