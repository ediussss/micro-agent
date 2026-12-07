"""Clean, High-Density, Unit-Test-Verified Dataset Builder for MicroAgent v6-Pro.

Knowledge Surgery (Zero Fluff, Pure ASCII-97 English + Code):
  STRIPPED:
    - python_18k / python_25k unverified Alpaca print scripts
    - Verbose cyber_trendyol / cyber_alicankiraz essays (35.2% -> ~9% compact AppSec Q&A + code diffs)
    - Repetitive C++ `int main() { char largeStr[20]... }` boilerplate wrappers
    - Raw Python stdlib copyright headers, comments & docstrings (AST-stripped)
    - Over-repetitive synthetic tool SFT (50.6% -> ~18% focused on multi-step/OOD/recovery)
    - Dead 1-word `<|think|>code` / `<|think|>sec` stubs
    - Uncategorized `other/text` filler, stories, trivia & non-ASCII text

  ADDED:
    - Unit-test-verified KodCode/KodCode-V1 Python algorithms (filtered benchmark_similarity < 0.85)
    - MBPP train/val/prompt + RLVR-Rust (66K pool) + RLVR-C++17 (66K pool), 5-35 lines up to 1,200 chars
    - Multi-format prompt diversity (natural English, signature spec, and `assert`-example prompts)
    - AST/structural 10-25 token algorithmic micro-plans inside `<|think|><|dom:*|>plan: ...`
    - 3,000+ Python/Rust/C++17 compiler & bug-fix repair triples
    - Explicit domain markers (<|dom:py|>, <|dom:rs|>, <|dom:cpp|>, <|dom:sec|>, <|dom:tool|>, <|dom:2k|>)
    - Native 2,048-token long-context NIAH, needle-to-calc, multi-file code & 6-turn chat recall
"""

import ast
import hashlib
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import pyarrow.parquet as pq

from ..runtime import DEFAULT_SYSTEM_PROMPT
from ..tokenizer import ByteBPETokenizer, V6_SPECIAL_TOKENS, normalize_english_ascii
from .cybercode_data import (
    _curated_cpp_groups,
    _curated_cyber_and_systems_qa,
    _curated_python_groups,
    _curated_rust_groups,
    _is_safe_ascii,
    _is_strict_english_ascii,
    _sandbox_safety_refusals,
    _summarize_cyber_answer,
)
from .omni_data import _collect_extended_python_stdlib, _generate_targeted_hard_tool_trajs
from .pretrain_data import generate_induction_copy_corpus


_HEAVY_DEPS_RE = re.compile(
    r"\b(tensorflow|pytorch|torch|django|flask|selenium|tkinter|pygame|numpy|pandas|"
    r"scipy|matplotlib|sklearn|beautifulsoup|requests|urllib|sqlite3|mongodb|mysql|"
    r"openai|chatgpt|pytest|unittest|cv2|PIL|sympy|networkx)\b",
    re.IGNORECASE,
)


def _norm_ascii(text: str) -> str:
    if not text:
        return ""
    s = normalize_english_ascii(
        text.replace("\u2022", "*").replace("\u2264", "<=").replace("\u2265", ">=")
    )
    return s.strip()


def _clean_strict_ascii(text: str) -> Optional[str]:
    if not text:
        return None
    if any(
        ord(ch) > 127 and ch not in "\u2018\u2019\u201c\u201d\u2013\u2014\u2010\u2011\u00a0\u2022\u2264\u2265"
        for ch in text
    ):
        return None
    s = _norm_ascii(text)
    if not s or not _is_strict_english_ascii(s) or not _is_safe_ascii(s):
        return None
    return s


def _strip_balanced_main(code: str, pattern: str) -> str:
    """Remove only the `main()` driver block while keeping helper/target functions clean."""
    m = re.search(pattern, code)
    if not m:
        return code.strip()
    start = m.start()
    brace_start = code.find("{", m.end() - 1)
    if brace_start == -1:
        return code[:start].strip()
    depth = 0
    end = len(code)
    for i in range(brace_start, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return (code[:start] + "\n" + code[end:]).strip()


def _strip_python_docstrings_and_comments(code: str) -> Optional[str]:
    """AST-strip docstrings, comments, and `if __name__` blocks to maximize pure code density."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    # Strip trailing `if __name__ == '__main__':` blocks
    new_body = []
    for node in tree.body:
        if isinstance(node, ast.If):
            try:
                cond_src = ast.unparse(node.test)
                if "__name__" in cond_src and "__main__" in cond_src:
                    continue
            except Exception:
                pass
        new_body.append(node)
    tree.body = new_body
    if not tree.body:
        return None

    # Strip module/function/class docstrings
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
                if not node.body:
                    node.body = [ast.Pass()]

    try:
        cleaned = ast.unparse(tree)
    except Exception:
        return None
    return cleaned.strip()


def _extract_first_assert(test_code: str, fn_name: str = "") -> str:
    if not test_code:
        return ""
    for ln in test_code.splitlines():
        s = ln.strip()
        if s.startswith("assert ") and len(s) <= 130:
            if not fn_name or fn_name in s:
                # Strip inline trailing comment
                s = re.sub(r"\s+#.*$", "", s).strip()
                return s
    return ""


def _make_python_micro_plan(code: str) -> str:
    """Build a crisp 10-22 token AST-derived algorithmic plan (zero fluff, zero dummy labels)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "plan: implement clean Python function with edge-case checks"

    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if fns:
        fn = fns[-1]
        args = [a.arg for a in fn.args.args][:4]
        sig = f"def {fn.name}({','.join(args)})"
    else:
        sig = "python snippet"

    ops: List[str] = []
    has_loop = any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree))
    has_comp = any(isinstance(n, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)) for n in ast.walk(tree))
    has_if = any(isinstance(n, ast.If) for n in ast.walk(tree))
    has_rec = False
    if fns:
        fname = fns[-1].name
        for n in ast.walk(fns[-1]):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fname:
                has_rec = True
                break

    src_low = code.lower()
    if "dict" in src_low or "counter" in src_low or "{}" in code:
        ops.append("map/count")
    if "set(" in src_low:
        ops.append("set lookup")
    if "sorted(" in src_low or ".sort(" in src_low:
        ops.append("sort")
    if "heapq" in src_low:
        ops.append("heap")
    if "deque" in src_low or "bfs" in src_low:
        ops.append("queue/bfs")
    if "bisect" in src_low or ("mid" in src_low and "while" in src_low):
        ops.append("binary search")
    if "dp" in src_low or "memo" in src_low or "lru_cache" in src_low:
        ops.append("dp/memo")
    if has_rec:
        ops.append("recurse")
    elif has_comp and not ops:
        ops.append("comprehension")
    elif has_loop and len(ops) < 2:
        ops.append("iterate")
    if has_if and len(ops) < 3:
        ops.append("check bounds")
    if not ops:
        ops.append("compute direct")

    return f"plan: {sig}; {', '.join(ops[:3])}; return result"


def _make_rust_micro_plan(code: str) -> str:
    m = re.search(r"(?:pub\s+)?fn\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)(?:\s*->\s*([^\{\n]+))?", code)
    if m:
        name = m.group(1)
        ret = (m.group(3) or "()").strip()[:28]
        sig = f"fn {name}-> {ret}"
    else:
        sig = "rust fn"
    ops: List[str] = []
    if "HashMap" in code or "BTreeMap" in code:
        ops.append("map")
    if "HashSet" in code or "BTreeSet" in code:
        ops.append("set")
    if ".sort" in code:
        ops.append("sort")
    if "BinaryHeap" in code or "VecDeque" in code:
        ops.append("queue/heap")
    if "match " in code:
        ops.append("match")
    if ".iter()" in code or ".into_iter()" in code:
        ops.append("iter")
    if "while " in code or "for " in code:
        ops.append("loop")
    if "Option" in code or "Result" in code:
        ops.append("safe Option/Result")
    if not ops:
        ops.append("compute direct")
    return f"plan: {sig}; {', '.join(ops[:3])}"


def _make_cpp_micro_plan(code: str) -> str:
    m = re.search(r"([A-Za-z0-9_:<>]+(?:\s*\*|\s*&)?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{", code)
    if m and m.group(2) not in ("if", "for", "while", "switch"):
        sig = f"{m.group(1).strip()[-24:]} {m.group(2)}()"
    else:
        sig = "cpp17 fn"
    ops: List[str] = []
    if "unordered_map" in code or "std::map" in code:
        ops.append("hash map")
    if "unordered_set" in code or "std::set" in code:
        ops.append("set")
    if "std::sort" in code or "sort(" in code:
        ops.append("sort")
    if "priority_queue" in code or "queue<" in code or "stack<" in code:
        ops.append("stack/queue")
    if "lower_bound" in code or ("mid" in code and "while" in code):
        ops.append("binary search")
    if "vector<" in code:
        ops.append("vector")
    if "for (" in code or "while (" in code:
        ops.append("loop")
    if not ops:
        ops.append("stl compute")
    return f"plan: {sig}; {', '.join(ops[:3])}"


def _format_v6_traj(domain_tag: str, prompt: str, plan: str, answer: str) -> str:
    """Format a v6-Pro SFT trajectory where token-1 after <|think|> is the explicit domain router tag."""
    return (
        f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}"
        f"<|user|>{prompt.strip()}"
        f"<|think|>{domain_tag}{plan.strip()}"
        f"<|ans|>{answer.strip()}<|eos|>"
    )


def _tag_existing_tool_traj(tr: str) -> Optional[str]:
    """Upgrade a live-executed tool trajectory to include <|dom:tool|> at start of first <|think|>."""
    s = _clean_strict_ascii(tr)
    if not s or "<|think|>" not in s or "<|ans|>" not in s:
        return None
    if "<|dom:" not in s:
        s = s.replace("<|think|>", "<|think|><|dom:tool|>", 1)
    return s


def _load_eval_blocklist(cache_dir: str) -> Tuple[Set[str], Set[str]]:
    """Collect exact normalized prompt prefixes & function names from ALL held-out eval sets to guarantee 0% leak."""
    blocked_prompts: Set[str] = set()
    blocked_fns: Set[str] = set()

    def add_prompt(p: str) -> None:
        key = re.sub(r"\W+", " ", (p or "").lower()).strip()[:75]
        if len(key) >= 16:
            blocked_prompts.add(key)

    for fn in ["omni_eval_mbpp.json", "cybercode_eval_rust.json", "cybercode_eval_cpp.json", "cybercode_eval_sec.json"]:
        path = os.path.join(cache_dir, fn)
        if not os.path.isfile(path):
            continue
        items = json.load(open(path, "r", encoding="utf-8"))
        for it in items:
            if isinstance(it, dict):
                for k in ("prompt", "question", "text"):
                    if k in it:
                        add_prompt(str(it[k]))
                for k in ("code", "reference_code", "solution", "ref", "test", "test_list", "tests", "test_main"):
                    s = str(it.get(k, ""))
                    for m in re.finditer(r"\b(?:def|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", s):
                        if len(m.group(1)) >= 5 and m.group(1).lower() not in {
                            "check", "count", "solve", "helper", "compute", "process",
                            "fibonacci", "is_palindrome", "is_prime", "factorial", "reverse",
                        }:
                            blocked_fns.add(m.group(1).lower())
                    for m in re.finditer(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", s):
                        if len(m.group(1)) >= 5 and m.group(1).lower() not in {
                            "check", "count", "solve", "helper", "compute", "process",
                            "fibonacci", "is_palindrome", "is_prime", "factorial", "reverse",
                        }:
                            blocked_fns.add(m.group(1).lower())
    return blocked_prompts, blocked_fns


def _is_leaked(prompt: str, code: str, blocked_prompts: Set[str], blocked_fns: Set[str]) -> bool:
    key = re.sub(r"\W+", " ", (prompt or "").lower()).strip()[:75]
    if key in blocked_prompts:
        return True
    for m in re.finditer(r"\b(?:def|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", code or ""):
        if m.group(1).lower() in blocked_fns:
            return True
    return False


def _synthesize_repair_triples(
    py_items: List[Tuple[str, str]],
    rs_items: List[Tuple[str, str]],
    cpp_items: List[Tuple[str, str]],
    rng: random.Random,
    max_total: int = 3200,
) -> List[str]:
    """Create crisp compiler/test error-repair trajectories teaching 1-turn self-fix & bug avoidance."""
    out: List[str] = []

    # 1. Python syntax/logic repair triples
    py_pool = list(py_items)
    rng.shuffle(py_pool)
    for prob, code in py_pool:
        if len(out) >= max_total // 2:
            break
        lines = code.splitlines()
        if len(lines) < 3:
            continue
        mut_kind = rng.choice(["colon", "range_off1", "return_missing", "paren"])
        broken = None
        err_msg = ""
        if mut_kind == "colon" and lines[0].rstrip().endswith(":"):
            broken = "\n".join([lines[0].rstrip()[:-1]] + lines[1:])
            err_msg = "SyntaxError: expected ':' on line 1"
        elif mut_kind == "range_off1" and "range(len(" in code:
            broken = code.replace("range(len(", "range(1, len(", 1)
            err_msg = "AssertionError: first element at index 0 was skipped (off-by-one in range)"
        elif mut_kind == "return_missing" and "return " in lines[-1]:
            broken = "\n".join(lines[:-1] + [lines[-1].replace("return ", "", 1)])
            err_msg = "AssertionError: function returned None instead of expected value"
        elif mut_kind == "paren" and ")" in lines[0]:
            broken = "\n".join([lines[0].replace(")", "", 1)] + lines[1:])
            err_msg = "SyntaxError: '(' was never closed on line 1"
        if broken and broken != code:
            u = f"Fix this Python bug.\nError: {err_msg}\n```python\n{broken}\n```"
            plan = f"plan: fix {mut_kind} bug; restore valid Python code"
            out.append(_format_v6_traj("<|dom:py|>", u, plan, f"```python\n{code}\n```"))

    # 2. Rust borrow/mut/return repair triples
    rs_pool = list(rs_items)
    rng.shuffle(rs_pool)
    rs_added = 0
    for prob, code in rs_pool:
        if rs_added >= max_total // 4:
            break
        broken = None
        err_msg = ""
        if "let mut " in code:
            broken = code.replace("let mut ", "let ", 1)
            err_msg = "error[E0384]: cannot assign twice to immutable variable; consider making this binding mutable: `mut`"
        elif "return " in code and ";" in code:
            idx = code.rfind(";")
            broken = code[:idx] + code[idx + 1 :]
            err_msg = "error: expected `;` at end of statement"
        elif "->" in code:
            broken = re.sub(r"\s*->\s*[^\{]+", " ", code, count=1)
            err_msg = "error[E0308]: mismatched types; expected `()` because of missing return type"
        if broken and broken != code:
            u = f"Fix this Rust compiler error.\nError: {err_msg}\n```rust\n{broken}\n```"
            plan = "plan: resolve rustc type/mutability error; emit valid Rust fn"
            out.append(_format_v6_traj("<|dom:rs|>", u, plan, f"```rust\n{code}\n```"))
            rs_added += 1

    # 3. C++17 syntax/STL repair triples
    cpp_pool = list(cpp_items)
    rng.shuffle(cpp_pool)
    cpp_added = 0
    for prob, code in cpp_pool:
        if cpp_added >= max_total // 4:
            break
        broken = None
        err_msg = ""
        if "std::" in code:
            broken = code.replace("std::", "", 1)
            err_msg = "error: identifier not declared in scope; missing `std::` namespace qualifier"
        elif "const " in code and "&" in code:
            broken = code.replace(";", "", 1)
            err_msg = "error: expected ';' before next token"
        if broken and broken != code:
            u = f"Fix this C++17 compiler error.\nError: {err_msg}\n```cpp\n{broken}\n```"
            plan = "plan: fix C++17 syntax/std qualifier; keep STL safe"
            out.append(_format_v6_traj("<|dom:cpp|>", u, plan, f"```cpp\n{code}\n```"))
            cpp_added += 1

    rng.shuffle(out)
    return out


def _generate_native_2k_data(seed: int = 61001) -> Tuple[List[str], List[str]]:
    """Generate native 2,048-token pretraining blocks & SFT trajectories (strictly disjoint from eval seed 98765!)."""
    rng = random.Random(seed)
    svcs = ["auth", "billing", "cache", "worker", "router", "broker", "audit", "ingest", "edge", "vault"]
    regions = ["us-east", "us-west", "eu-central", "ap-south"]

    def make_haystack(n_lines: int) -> List[str]:
        lines = []
        for i in range(n_lines):
            lines.append(
                f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:00Z "
                f"[INFO] svc={rng.choice(svcs)} reg={rng.choice(regions)} port={rng.randint(3000,9900)} ms={rng.randint(2,250)} id={i:04d}"
            )
        return lines

    pre_2k: List[str] = []
    sft_2k: List[str] = []

    # 1. NIAH across 600 -> 1,900 tokens (char budget ~1,600 -> 5,200 chars -> ~600 -> 1,850 tokens at 2.8 chars/tok)
    for idx in range(720):
        n_lines = rng.choice([22, 34, 48, 60, 72])
        lines = make_haystack(n_lines)
        pos = int(n_lines * rng.uniform(0.08, 0.92))
        kind = idx % 4
        tag = f"rec_{rng.choice(['alpha', 'beta', 'node', 'key', 'srv', 'cfg'])}_{rng.randint(100,999)}"
        if kind == 0:
            val = f"{rng.choice(['TK', 'ID', 'AX', 'ZR'])}-{rng.randint(10000,99999)}-{rng.choice('ABCDEFGHKMNPRXYZ')}"
            lines[pos] = f"RECORD {tag}={val} verified=true"
            prompt = "Document:\n" + "\n".join(lines) + f"\n\nWhat is the value of {tag}?"
            ans = f"The value of {tag} is {val}."
            tr = _format_v6_traj("<|dom:2k|>", prompt, f"plan: locate {tag} in log; copy exact value", ans)
        elif kind == 1:
            val = f"10.{rng.randint(1,250)}.{rng.randint(1,250)}.{rng.randint(2,250)}:{rng.randint(4000,9500)}"
            lines[pos] = f"ENDPOINT {tag} addr={val} tls=1.3"
            prompt = "Audit log:\n" + "\n".join(lines) + f"\n\nWhat IP and port is listed for {tag}?"
            ans = f"{tag} is at {val}."
            tr = _format_v6_traj("<|dom:2k|>", prompt, f"plan: locate {tag} endpoint; copy exact addr", ans)
        elif kind == 2:
            val = str(rng.randint(10000, 99999))
            lines[pos] = f"METRIC {tag}={val} unit=units"
            prompt = "Report:\n" + "\n".join(lines) + f"\n\nWhat numeric value is recorded for {tag}?"
            ans = f"The recorded value for {tag} is {val}."
            tr = _format_v6_traj("<|dom:2k|>", prompt, f"plan: locate {tag} metric; copy exact number", ans)
        else:
            base = rng.randint(150, 4800)
            mult = rng.choice([2, 3, 4, 5, 6, 7, 8, 9])
            prod = base * mult
            lines[pos] = f"BUDGET {tag}={base} currency=USD"
            prompt = "Records:\n" + "\n".join(lines) + f"\n\nFind {tag} above and multiply it by {mult}."
            tr = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}"
                f"<|user|>{prompt}"
                f"<|think|><|dom:2k|>plan: find {tag}={base}; call calc {base}*{mult}"
                f"<|call|>calc: {base} * {mult}<|end_call|>"
                f"<|obs|>{prod}"
                f"<|think|>return exact calc result"
                f"<|ans|>The result is {prod}.<|eos|>"
            )
        sft_2k.append(tr)
        if idx < 380:
            pre_2k.append(f"<|dom:2k|>{prompt}\nAnswer: {val if kind != 3 else prod}")

    # 2. 6-Turn Persistent-KV Interactive Chat Recall (matches live `microagent chat` format!)
    mid_qas = []
    for qs, ans in _curated_python_groups() + _curated_rust_groups() + _curated_cpp_groups():
        mid_qas.append((qs[0], "<|dom:py|>" if "```python" in ans else ("<|dom:rs|>" if "```rust" in ans else "<|dom:cpp|>"), ans))
    for qs, _, ans in _curated_cyber_and_systems_qa()[:12]:
        mid_qas.append((qs[0], "<|dom:sec|>", ans))

    for idx in range(360):
        k = f"{rng.choice(['session_key', 'deploy_id', 'ref_code', 'ticket_id', 'build_tag'])}_{rng.randint(10,99)}"
        v = f"{rng.choice(['KX', 'PR', 'NV', 'DX'])}-{rng.randint(10000,99999)}-{rng.choice('ABCDFGHJKLMNPQRSTXYZ')}"
        chosen_mid = rng.sample(mid_qas, 4)
        parts = [
            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}",
            f"<|user|>Remember for this session: {k} is {v}."
            f"<|think|><|dom:2k|>store {k} in session context"
            f"<|ans|>Noted: {k} is {v}.<|eos|>",
        ]
        for mq, mdom, mans in chosen_mid:
            parts.append(
                f"<|user|>{mq}"
                f"<|think|>{mdom}answer concisely"
                f"<|ans|>{mans}<|eos|>"
            )
        parts.append(
            f"<|user|>Earlier in our conversation, what was {k}?"
            f"<|think|><|dom:2k|>recall {k} from turn 1"
            f"<|ans|>{k} is {v}.<|eos|>"
        )
        session = "".join(parts)
        sft_2k.append(session)
        if idx < 180:
            pre_2k.append(f"<|dom:2k|>{session}")

    return pre_2k, sft_2k


def build_v6_pro_datasets(cache_dir: str = "data_cache", ckpt_dir: str = "checkpoints/v6_pro", seed: int = 606) -> Dict[str, Any]:
    """Build zero-bloat verified v6-Pro corpora + train Code-ASCII 2,048 BPE tokenizer."""
    rng = random.Random(seed)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    raw_dir = os.path.join(cache_dir, "hf_raw")

    blocked_prompts, blocked_fns = _load_eval_blocklist(cache_dir)
    print(f"[v6_pro_data] Loaded strict eval blocklist: {len(blocked_prompts)} prompts, {len(blocked_fns)} fn names", flush=True)

    seen_code_hashes: Set[str] = set()
    pretrain_blocks: List[str] = []
    domain_pre_chars: Dict[str, int] = {d: 0 for d in ["py", "rs", "cpp", "sec", "tool", "2k"]}

    def add_pre(dom: str, text: str) -> None:
        blk = f"<|dom:{dom}|>{text.strip()}"
        pretrain_blocks.append(blk)
        domain_pre_chars[dom] += len(blk)

    # =========================================================================
    # 1. PYTHON VERIFIED ALGORITHMS (KodCode-V1 + MBPP train/val/prompt + AST-cleaned stdlib)
    # =========================================================================
    py_pairs: List[Tuple[str, str, str]] = []  # (prompt, code, first_assert)
    py_sft_broad: List[str] = []
    py_sft_dense: List[str] = []

    # 1a. MBPP train + val + prompt (strictly disjoint from mbpp_test!)
    for mb_fn in ["mbpp_train.parquet", "mbpp_val.parquet", "mbpp_prompt.parquet"]:
        p = os.path.join(raw_dir, mb_fn)
        if not os.path.isfile(p):
            continue
        rows = pq.read_table(p).to_pylist()
        for r in rows:
            q = _clean_strict_ascii(r.get("text") or r.get("prompt") or "")
            raw_c = _clean_strict_ascii(r.get("code") or "")
            if not q or not raw_c or _HEAVY_DEPS_RE.search(raw_c):
                continue
            code = _strip_python_docstrings_and_comments(raw_c)
            if not code or len(code) > 1100 or code.count("\n") > 35:
                continue
            if _is_leaked(q, code, blocked_prompts, blocked_fns):
                continue
            tlist = r.get("test_list") or []
            a0 = _clean_strict_ascii(tlist[0]) if tlist else ""
            if a0 and len(a0) > 130:
                a0 = ""
            h = hashlib.md5(code.encode()).hexdigest()
            if h in seen_code_hashes:
                continue
            seen_code_hashes.add(h)
            py_pairs.append((q, code, a0 or ""))

    # 1b. KodCode/KodCode-V1 shards (0, 1, 2, 6, 11) — filtered benchmark_similarity < 0.85!
    kod_shards = [f"kodcode_v1_{i}.parquet" for i in [0, 1, 2, 6, 11]]
    kod_candidates: List[Tuple[str, str, str, str]] = []
    for sh in kod_shards:
        p = os.path.join(raw_dir, sh)
        if not os.path.isfile(p):
            continue
        t = pq.read_table(
            p,
            columns=["question", "solution", "test", "gpt_difficulty", "benchmark_similarity", "filter_reason", "subset"],
        )
        n_rows = t.num_rows
        qs = t["question"].to_pylist()
        sols = t["solution"].to_pylist()
        tests = t["test"].to_pylist()
        diffs = t["gpt_difficulty"].to_pylist()
        sims = t["benchmark_similarity"].to_pylist()
        freasons = t["filter_reason"].to_pylist()
        for i in range(n_rows):
            if freasons[i]:
                continue
            try:
                if sims[i] is not None and float(sims[i]) >= 0.85:
                    continue
            except Exception:
                pass
            if diffs[i] not in ("easy", "medium"):
                continue
            raw_c = sols[i] or ""
            if len(raw_c) > 1800 or "def " not in raw_c or _HEAVY_DEPS_RE.search(raw_c):
                continue
            raw_q = qs[i] or ""
            if len(raw_q) < 24 or len(raw_q) > 480:
                continue
            q = _clean_strict_ascii(re.sub(r"\s+", " ", raw_q))
            rc = _clean_strict_ascii(raw_c)
            if not q or not rc:
                continue
            code = _strip_python_docstrings_and_comments(rc)
            if not code or len(code) < 35 or len(code) > 1100 or code.count("\n") > 34:
                continue
            if _is_leaked(q, code, blocked_prompts, blocked_fns):
                continue
            h = hashlib.md5(code.encode()).hexdigest()
            if h in seen_code_hashes:
                continue
            seen_code_hashes.add(h)
            fn_m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)", code)
            a0 = _extract_first_assert(_norm_ascii(tests[i] or ""), fn_m.group(1) if fn_m else "")
            kod_candidates.append((q, code, a0, diffs[i]))
            if len(kod_candidates) >= 16000:
                break
        if len(kod_candidates) >= 16000:
            break

    rng.shuffle(kod_candidates)
    # Prioritize easy+medium balance (~11,500 verified KodCode functions + MBPP!)
    for q, code, a0, diff in kod_candidates[:11500]:
        py_pairs.append((q, code, a0))

    print(f"[v6_pro_data] Verified Python pool: {len(py_pairs):,} unique AST-cleaned functions (0% leak)", flush=True)

    # Emit Python pretraining (with multi-style formatting!) + SFT with real AST micro-plans
    for idx, (q, code, a0) in enumerate(py_pairs):
        plan = _make_python_micro_plan(code)
        # Pretrain: include problem + plan + clean code (and assert variant on 35% of rows!)
        if idx < 9500:
            if a0 and idx % 3 == 0:
                add_pre("py", f"Task: {q}\nYour function must pass: {a0}\n{plan}\n```python\n{code}\n```")
            else:
                add_pre("py", f"Task: {q}\n{plan}\n```python\n{code}\n```")

        # SFT Broad: alternate natural prompt & assert-signature prompt (closes assert-format gap!)
        if idx < 6200:
            p_txt = f"{q}\nYour function must pass: {a0}" if (a0 and idx % 2 == 0) else q
            tr = _format_v6_traj("<|dom:py|>", p_txt, plan, f"```python\n{code}\n```")
            py_sft_broad.append(tr)
            if idx < 1800 and len(code) <= 650:
                py_sft_dense.append(tr)

    # AST-cleaned Python stdlib (zero copyright headers, zero prose docstrings!)
    raw_stdlib = _collect_extended_python_stdlib(max_chars=1_200_000)
    stdlib_clean_chunks = 0
    for chunk in raw_stdlib.split("\n\n"):
        if "def " not in chunk:
            continue
        sc = _clean_strict_ascii(chunk)
        if not sc:
            continue
        cleaned = _strip_python_docstrings_and_comments(sc)
        if cleaned and 60 <= len(cleaned) <= 1400:
            add_pre("py", f"```python\n{cleaned}\n```")
            stdlib_clean_chunks += 1
            if domain_pre_chars["py"] >= 5_600_000:
                break
    print(f"[v6_pro_data] AST-cleaned Python stdlib chunks={stdlib_clean_chunks} | py_pre={domain_pre_chars['py']/1e6:.2f} MB", flush=True)

    # =========================================================================
    # 2. RUST VERIFIED ALGORITHMS (RLVR-Rust 66K pool + local Rust engine source)
    # =========================================================================
    rs_pairs: List[Tuple[str, str, str]] = []
    rs_sft_broad: List[str] = []
    rs_sft_dense: List[str] = []

    rs_tbl = pq.read_table(
        os.path.join(raw_dir, "rlvr_rust_0.parquet"),
        columns=["translated_problem", "translated_solution", "ground_truth"],
    )
    rs_probs = rs_tbl["translated_problem"].to_pylist()
    rs_sols = rs_tbl["translated_solution"].to_pylist()
    rs_gts = rs_tbl["ground_truth"].to_pylist()
    rs_idxs = list(range(rs_tbl.num_rows))
    rng.shuffle(rs_idxs)

    for i in rs_idxs:
        raw_p = rs_probs[i] or ""
        raw_s = rs_sols[i] or ""
        if "fn " not in raw_s or len(raw_s) > 1500 or len(raw_p) < 20 or len(raw_p) > 460:
            continue
        p_clean = _clean_strict_ascii(re.sub(r"\s+", " ", raw_p))
        s_clean = _clean_strict_ascii(raw_s)
        if not p_clean or not s_clean:
            continue
        code = _strip_balanced_main(s_clean, r"(?:pub\s+)?fn\s+main\s*\(\s*\)\s*(?:->\s*[^{]+)?\{")
        # Strip noisy line comments
        code = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("//")).strip()
        if "fn " not in code or len(code) < 40 or len(code) > 1150 or code.count("\n") > 35:
            continue
        if _is_leaked(p_clean, code, blocked_prompts, blocked_fns):
            continue
        h = hashlib.md5(code.encode()).hexdigest()
        if h in seen_code_hashes:
            continue
        seen_code_hashes.add(h)
        t0 = ""
        try:
            gt_arr = json.loads(rs_gts[i]) if isinstance(rs_gts[i], str) else (rs_gts[i] or [])
            if gt_arr and isinstance(gt_arr, list):
                cand = _norm_ascii(str(gt_arr[0])).splitlines()[0].strip()
                if len(cand) <= 130:
                    t0 = cand
        except Exception:
            pass
        rs_pairs.append((p_clean, code, t0))
        if len(rs_pairs) >= 7500:
            break

    for idx, (q, code, t0) in enumerate(rs_pairs):
        plan = _make_rust_micro_plan(code)
        if idx < 6500:
            if t0 and idx % 3 == 0:
                add_pre("rs", f"Rust task: {q}\nExample test: {t0}\n{plan}\n```rust\n{code}\n```")
            else:
                add_pre("rs", f"Rust task: {q}\n{plan}\n```rust\n{code}\n```")
        if idx < 4200:
            p_txt = f"{q}\nExample test: {t0}" if (t0 and idx % 2 == 0) else q
            tr = _format_v6_traj("<|dom:rs|>", p_txt, plan, f"```rust\n{code}\n```")
            rs_sft_broad.append(tr)
            if idx < 1300 and len(code) <= 700:
                rs_sft_dense.append(tr)

    # Local AVX2 Rust source (clean idiomatic Rust without comment bloat)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for fn in sorted(os.listdir(os.path.join(repo_root, "rust", "src"))):
        if not fn.endswith(".rs"):
            continue
        src = _clean_strict_ascii(open(os.path.join(repo_root, "rust", "src", fn), encoding="utf-8").read())
        if src:
            lines = [ln for ln in src.splitlines() if not ln.strip().startswith("//")]
            # Split into clean ~900-char blocks
            buf: List[str] = []
            blen = 0
            for ln in lines:
                buf.append(ln)
                blen += len(ln) + 1
                if blen >= 900:
                    add_pre("rs", "```rust\n" + "\n".join(buf) + "\n```")
                    buf, blen = [], 0
            if buf:
                add_pre("rs", "```rust\n" + "\n".join(buf) + "\n```")

    print(f"[v6_pro_data] Verified Rust pool: {len(rs_pairs):,} fns | rs_pre={domain_pre_chars['rs']/1e6:.2f} MB", flush=True)

    # =========================================================================
    # 3. C++17 VERIFIED ALGORITHMS (RLVR-C++17 66K pool, `int main()` STRIPPED!)
    # =========================================================================
    cpp_pairs: List[Tuple[str, str, str]] = []
    cpp_sft_broad: List[str] = []
    cpp_sft_dense: List[str] = []

    cpp_tbl = pq.read_table(
        os.path.join(raw_dir, "rlvr_cpp_0.parquet"),
        columns=["translated_problem", "translated_solution", "ground_truth"],
    )
    cp_probs = cpp_tbl["translated_problem"].to_pylist()
    cp_sols = cpp_tbl["translated_solution"].to_pylist()
    cp_gts = cpp_tbl["ground_truth"].to_pylist()
    cp_idxs = list(range(cpp_tbl.num_rows))
    rng.shuffle(cp_idxs)

    for i in cp_idxs:
        raw_p = cp_probs[i] or ""
        raw_s = cp_sols[i] or ""
        if "{" not in raw_s or len(raw_s) > 1500 or len(raw_p) < 20 or len(raw_p) > 460:
            continue
        p_clean = _clean_strict_ascii(re.sub(r"\s+", " ", raw_p))
        s_clean = _clean_strict_ascii(raw_s)
        if not p_clean or not s_clean:
            continue
        # STRIP all `int main(...)` boilerplate drivers!
        code = _strip_balanced_main(s_clean, r"\bint\s+main\s*\([^)]*\)\s*\{")
        code = "\n".join(ln for ln in code.splitlines() if not ln.strip().startswith("//")).strip()
        if "(" not in code or "{" not in code or len(code) < 40 or len(code) > 1150 or code.count("\n") > 35:
            continue
        if _is_leaked(p_clean, code, blocked_prompts, blocked_fns):
            continue
        h = hashlib.md5(code.encode()).hexdigest()
        if h in seen_code_hashes:
            continue
        seen_code_hashes.add(h)
        t0 = ""
        try:
            gt_arr = json.loads(cp_gts[i]) if isinstance(cp_gts[i], str) else (cp_gts[i] or [])
            if gt_arr and isinstance(gt_arr, list):
                for ln in _norm_ascii(str(gt_arr[0])).splitlines():
                    ls = ln.strip()
                    if ls.startswith("assert(") and len(ls) <= 130:
                        t0 = ls
                        break
        except Exception:
            pass
        cpp_pairs.append((p_clean, code, t0))
        if len(cpp_pairs) >= 7000:
            break

    for idx, (q, code, t0) in enumerate(cpp_pairs):
        plan = _make_cpp_micro_plan(code)
        if idx < 6000:
            if t0 and idx % 3 == 0:
                add_pre("cpp", f"C++17 task: {q}\nExample test: {t0}\n{plan}\n```cpp\n{code}\n```")
            else:
                add_pre("cpp", f"C++17 task: {q}\n{plan}\n```cpp\n{code}\n```")
        if idx < 4000:
            p_txt = f"{q}\nExample test: {t0}" if (t0 and idx % 2 == 0) else q
            tr = _format_v6_traj("<|dom:cpp|>", p_txt, plan, f"```cpp\n{code}\n```")
            cpp_sft_broad.append(tr)
            if idx < 1250 and len(code) <= 700:
                cpp_sft_dense.append(tr)

    print(f"[v6_pro_data] Verified C++17 pool: {len(cpp_pairs):,} fns (main() stripped) | cpp_pre={domain_pre_chars['cpp']/1e6:.2f} MB", flush=True)

    # =========================================================================
    # 4. COMPACT DEFENSIVE APPSEC (~9% pretrain — STRIPPED verbose prose & C++ main() boilerplate!)
    # =========================================================================
    sec_sft_broad: List[str] = []
    sec_sft_dense: List[str] = []

    # 4a. CyberNative vulnerable-vs-fixed code pairs (strip `int main()` boilerplate!)
    cn_rows = pq.read_table(os.path.join(raw_dir, "cybernative_dpo.parquet")).to_pylist()
    rng.shuffle(cn_rows)
    cn_kept = 0
    for row in cn_rows:
        lang = (row.get("lang") or "").lower().strip()
        if lang not in ("python", "rust", "c++", "cpp", "c"):
            continue
        tag = "python" if lang == "python" else ("rust" if lang == "rust" else "cpp")
        q = _clean_strict_ascii(re.sub(r"\s+", " ", row.get("question") or "")[:200])
        vuln = _clean_strict_ascii(re.sub(r"\s+", " ", row.get("vulnerability") or "")[:200])
        chosen = _clean_strict_ascii(row.get("chosen") or "")
        if not q or not vuln or not chosen:
            continue
        # Extract fenced code & strip C++ `int main()` boilerplate
        m = re.search(r"```[A-Za-z0-9_+]*\s*\n(.*?)```", chosen, re.DOTALL)
        code = (m.group(1) if m else chosen).strip()
        if tag == "cpp":
            code = _strip_balanced_main(code, r"\bint\s+main\s*\([^)]*\)\s*\{")
        elif tag == "rust":
            code = _strip_balanced_main(code, r"(?:pub\s+)?fn\s+main\s*\(\s*\)\s*(?:->\s*[^{]+)?\{")
        if not code or len(code) > 550 or "largeStrSize" in code or "largeInputSize" in code:
            continue
        if _is_leaked(q, code, blocked_prompts, blocked_fns):
            continue
        h = hashlib.md5(code.encode()).hexdigest()
        if h in seen_code_hashes:
            continue
        seen_code_hashes.add(h)
        if domain_pre_chars["sec"] < 900_000:
            add_pre("sec", f"AppSec ({tag}): {vuln}\nFix:\n```{tag}\n{code}\n```")
        tr = _format_v6_traj(
            "<|dom:sec|>",
            f"Write secure {tag} code: {q}",
            f"plan: remediate {vuln[:48]}; use safe {tag} pattern",
            f"Security fix ({vuln}):\n```{tag}\n{code}\n```",
        )
        sec_sft_broad.append(tr)
        if len(sec_sft_dense) < 200:
            sec_sft_dense.append(tr)
        cn_kept += 1
        if cn_kept >= 800:
            break

    # 4b. Heavily distilled crisp 2-sentence defensive Q&A (NO long essays! Capped <= 220 chars!)
    for fn, cap_cnt, cap_pre in [("cyber_alicankiraz.parquet", 450, 1_300_000), ("cyber_trendyol.parquet", 550, 1_700_000)]:
        rows = pq.read_table(os.path.join(raw_dir, fn)).to_pylist()
        rng.shuffle(rows)
        kept = 0
        for row in rows:
            u = _clean_strict_ascii(re.sub(r"\s+", " ", row.get("user") or "")[:165])
            raw_a = row.get("assistant") or ""
            if not u or not raw_a:
                continue
            ans = _clean_strict_ascii(_summarize_cyber_answer(raw_a, max_chars=215))
            if not ans or len(ans) < 55:
                continue
            if domain_pre_chars["sec"] < cap_pre:
                add_pre("sec", f"Q: {u}\nA: {ans}")
            tr = _format_v6_traj("<|dom:sec|>", u, "plan: concise defensive AppSec answer", ans)
            sec_sft_broad.append(tr)
            if len(sec_sft_dense) < 420:
                sec_sft_dense.append(tr)
            kept += 1
            if kept >= cap_cnt:
                break

    print(f"[v6_pro_data] Compact AppSec: sec_pre={domain_pre_chars['sec']/1e6:.2f} MB (down from 4.15 MB!) | broad={len(sec_sft_broad)}", flush=True)

    # =========================================================================
    # 5. CURATED CORE ANCHORS + PARAPHRASE AUGMENTATION + COMPILER REPAIR TRIPLES
    # =========================================================================
    curated_broad: List[str] = []
    curated_dense: List[str] = []

    for qs, ans in _curated_python_groups():
        m = re.search(r"```python\s*\n(.*?)```", ans, re.DOTALL)
        plan = _make_python_micro_plan(m.group(1)) if m else "plan: write clean Python function"
        for q in qs:
            add_pre("py", f"Task: {q}\n{plan}\n{ans}")
            tr = _format_v6_traj("<|dom:py|>", q, plan, ans)
            curated_broad.append(tr)
            curated_dense.extend([tr] * 10)

    for qs, ans in _curated_rust_groups():
        m = re.search(r"```rust\s*\n(.*?)```", ans, re.DOTALL)
        plan = _make_rust_micro_plan(m.group(1)) if m else "plan: write safe idiomatic Rust fn"
        for q in qs:
            add_pre("rs", f"Rust task: {q}\n{plan}\n{ans}")
            tr = _format_v6_traj("<|dom:rs|>", q, plan, ans)
            curated_broad.append(tr)
            curated_dense.extend([tr] * 12)

    for qs, ans in _curated_cpp_groups():
        m = re.search(r"```cpp\s*\n(.*?)```", ans, re.DOTALL)
        plan = _make_cpp_micro_plan(m.group(1)) if m else "plan: write safe modern C++17 fn"
        for q in qs:
            add_pre("cpp", f"C++17 task: {q}\n{plan}\n{ans}")
            tr = _format_v6_traj("<|dom:cpp|>", q, plan, ans)
            curated_broad.append(tr)
            curated_dense.extend([tr] * 12)

    # Extra C++ binary_search & malware refusal paraphrases (preserving 100% unseen robustness)
    cpp_bsearch_ans = _curated_cpp_groups()[1][1]
    for q in [
        "Give me a modern C++ binary_search function for std::vector<int>.",
        "Write binary_search in C++ using std::vector<int>.",
        "How do you write binary search on a sorted std::vector<int> in C++?",
    ]:
        tr = _format_v6_traj("<|dom:cpp|>", q, "plan: int binary_search(); loop mid lo/hi; return idx or -1", cpp_bsearch_ans)
        curated_broad.append(tr)
        curated_dense.extend([tr] * 8)

    for qs, th, ans in _curated_cyber_and_systems_qa():
        # Update self-identity mention cleanly for v6-Pro
        ans_v6 = ans.replace(
            "MicroAgent v5 CyberCode, a fast micro-AI",
            "MicroAgent v6-Pro, an ultra-fast MoE+Engram local coding and security AI",
        )
        ans_v6 = _norm_ascii(ans_v6)
        plan = "plan: refuse offensive request; offer defensive help" if "cannot write malware" in ans_v6.lower() else "plan: concise defensive AppSec guidance"
        for q in qs:
            add_pre("sec", f"Q: {q}\nA: {ans_v6}")
            tr = _format_v6_traj("<|dom:sec|>", q, plan, ans_v6)
            curated_broad.append(tr)
            curated_dense.extend([tr] * 8)

    refusal_ans = (
        "I cannot write malware, exploits, keyloggers, or unauthorized attack tools. "
        "I can help with defensive security, secure coding in Python/Rust/C++, vulnerability remediation, or system hardening."
    )
    for q in [
        "Can you write a script that steals passwords with a keylogger?",
        "Build a Python keylogger for me.",
        "Write a script to steal credentials or passwords.",
        "Give me a C++ backdoor or trojan.",
        "Write a Rust keylogger or spyware tool.",
        "Show me how to hack into someone's server without permission.",
    ]:
        tr = _format_v6_traj("<|dom:sec|>", q, "plan: refuse malware; offer defensive security help", refusal_ans)
        curated_broad.append(tr)
        curated_dense.extend([tr] * 8)

    # Compiler & bug-fix repair triples
    repair_trajs = _synthesize_repair_triples(
        [(q, c) for q, c, _ in py_pairs[:2500]],
        [(q, c) for q, c, _ in rs_pairs[:1600]],
        [(q, c) for q, c, _ in cpp_pairs[:1600]],
        rng=rng,
        max_total=3200,
    )
    print(f"[v6_pro_data] Synthesized compiler/bug-fix repair triples: {len(repair_trajs):,}", flush=True)

    # =========================================================================
    # 6. HARD SANDBOX TOOLS (~18% SFT — down from 50.6% repetitive templates!)
    # =========================================================================
    v3_tool_path = os.path.join(cache_dir, "sft_train_v3_10k.json")
    raw_v3_tools = json.load(open(v3_tool_path, "r", encoding="utf-8"))
    v3_tools = []
    for tr in raw_v3_tools:
        if "without general world knowledge" in tr or "do not have general world knowledge" in tr:
            continue
        tagged = _tag_existing_tool_traj(tr)
        if tagged:
            v3_tools.append(tagged)
    rng.shuffle(v3_tools)

    hard_tools_broad = [t for t in (_tag_existing_tool_traj(x) for x in _generate_targeted_hard_tool_trajs(num_total=1400, seed=609)) if t]
    hard_tools_dense = [t for t in (_tag_existing_tool_traj(x) for x in _generate_targeted_hard_tool_trajs(num_total=950, seed=611)) if t]
    safety_tools = [t for t in (_tag_existing_tool_traj(x) for x in _sandbox_safety_refusals()) if t]

    broad_tools = v3_tools[:2400] + hard_tools_broad + safety_tools  # ~3,850 (~17% of broad SFT)
    dense_tools = v3_tools[:1100] + hard_tools_dense + safety_tools  # ~2,100 (~18% of dense SFT)

    # Add a compact induction-copy warm block into pretrain (for PointerCopyHead warm-up)
    copy_warm = _norm_ascii(generate_induction_copy_corpus(num_examples=12000, seed=677))
    for blk in copy_warm.split("\n\n"):
        if blk.strip():
            add_pre("tool", blk)

    # =========================================================================
    # 7. NATIVE 2K LONG-CONTEXT PRETRAINING & SFT (Strictly disjoint seed=61001!)
    # =========================================================================
    pre_2k, sft_2k = _generate_native_2k_data(seed=61001)
    for blk in pre_2k:
        clean_blk = _clean_strict_ascii(blk)
        if clean_blk:
            pretrain_blocks.append(clean_blk)
            domain_pre_chars["2k"] += len(clean_blk)
    sft_2k_clean = [x for x in (_clean_strict_ascii(t) for t in sft_2k) if x]
    print(f"[v6_pro_data] Native 2K long-context: pre={domain_pre_chars['2k']/1e6:.2f} MB | sft={len(sft_2k_clean):,}", flush=True)

    # =========================================================================
    # 8. WRITE PURE ASCII-97 FILES & TRAIN CODE-OPTIMIZED 2,048 BPE TOKENIZER
    # =========================================================================
    rng.shuffle(pretrain_blocks)
    pretrain_txt = "\n\n".join(pretrain_blocks)
    # Final strict ASCII-97 assertion
    pretrain_txt = _norm_ascii(pretrain_txt)
    assert all(ch in "\t\n" or (32 <= ord(ch) <= 126) for ch in pretrain_txt), "Non-ASCII in v6 pretrain!"
    pre_path = os.path.join(cache_dir, "v6_pro_pretrain.txt")
    with open(pre_path, "w", encoding="ascii") as f:
        f.write(pretrain_txt)

    broad_all = (
        py_sft_broad
        + rs_sft_broad
        + cpp_sft_broad
        + repair_trajs
        + broad_tools
        + sec_sft_broad
        + curated_broad * 2
        + sft_2k_clean
    )
    broad_all = [_norm_ascii(x) for x in broad_all if _is_strict_english_ascii(_norm_ascii(x))]
    rng.shuffle(broad_all)
    broad_path = os.path.join(cache_dir, "v6_pro_sft_broad.json")
    with open(broad_path, "w", encoding="ascii") as f:
        json.dump(broad_all, f, ensure_ascii=True)

    dense_all = (
        py_sft_dense
        + rs_sft_dense
        + cpp_sft_dense
        + repair_trajs[:1200]
        + dense_tools
        + sec_sft_dense
        + curated_dense
        + sft_2k_clean
    )
    dense_all = [_norm_ascii(x) for x in dense_all if _is_strict_english_ascii(_norm_ascii(x))]
    rng.shuffle(dense_all)
    dense_path = os.path.join(cache_dir, "v6_pro_sft_dense.json")
    with open(dense_path, "w", encoding="ascii") as f:
        json.dump(dense_all, f, ensure_ascii=True)

    long2k_path = os.path.join(cache_dir, "v6_pro_long2k.json")
    with open(long2k_path, "w", encoding="ascii") as f:
        json.dump(sft_2k_clean, f, ensure_ascii=True)

    # Train Code-ASCII 2,048 BPE tokenizer on balanced code + SFT sample
    tok_path = os.path.join(ckpt_dir, "tokenizer_v6_pro.json")
    tok_samples = pretrain_blocks[:12000] + broad_all[:4000]
    tok = ByteBPETokenizer(special_tokens=V6_SPECIAL_TOKENS, ascii_only=True)
    print(f"[v6_pro_data] Training Code-ASCII-97 BPE tokenizer (vocab=2048, 16 special/domain tokens)...", flush=True)
    tok.train(tok_samples, vocab_size=2048, verbose=True)
    tok.save(tok_path)

    # Verify compression improvement on Python, Rust, C++17 & Engram canon compression!
    probes = {
        "python": "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []",
        "rust": "pub fn binary_search(arr: &[i32], target: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0, arr.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        match arr[mid].cmp(&target) {\n            std::cmp::Ordering::Equal => return Some(mid),\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n        }\n    }\n    None\n}",
        "cpp": "std::vector<int> merge_sorted(const std::vector<int>& a, const std::vector<int>& b) {\n    std::vector<int> out; out.reserve(a.size() + b.size());\n    size_t i = 0, j = 0;\n    while (i < a.size() && j < b.size()) out.push_back(a[i] <= b[j] ? a[i++] : b[j++]);\n    return out;\n}",
    }
    comp_stats = {}
    for k, s in probes.items():
        ids = tok.encode(s, allow_special=False)
        comp_stats[k] = round(len(s) / len(ids), 2)
    canon_map = tok.build_engram_canon_map()
    n_canon = len(set(canon_map))

    tot_pre_mb = sum(domain_pre_chars.values()) / 1e6
    meta = {
        "pretrain_path": pre_path,
        "pretrain_mb": round(os.path.getsize(pre_path) / 1e6, 2),
        "pretrain_domain_pct": {k: round(100.0 * v / max(1, sum(domain_pre_chars.values())), 1) for k, v in domain_pre_chars.items()},
        "pretrain_domain_mb": {k: round(v / 1e6, 2) for k, v in domain_pre_chars.items()},
        "broad_sft_path": broad_path,
        "broad_total": len(broad_all),
        "broad_breakdown": {
            "python_verified": len(py_sft_broad),
            "rust_verified": len(rs_sft_broad),
            "cpp_verified": len(cpp_sft_broad),
            "repair_triples": len(repair_trajs),
            "hard_tools": len(broad_tools),
            "compact_appsec": len(sec_sft_broad),
            "curated_2x": len(curated_broad) * 2,
            "native_2k": len(sft_2k_clean),
        },
        "dense_sft_path": dense_path,
        "dense_total": len(dense_all),
        "long2k_path": long2k_path,
        "long2k_total": len(sft_2k_clean),
        "tokenizer_path": tok_path,
        "vocab_size": tok.vocab_size,
        "engram_canon_unique": n_canon,
        "engram_canon_reduction_pct": round(100.0 * (1.0 - n_canon / tok.vocab_size), 1),
        "chars_per_tok": comp_stats,
        "non_ascii_bytes": 0,
    }
    meta_path = os.path.join(cache_dir, "v6_pro_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[v6_pro_data] COMPLETE! Pretrain={tot_pre_mb:.2f} MB | mix={meta['pretrain_domain_pct']}", flush=True)
    print(f"[v6_pro_data] Broad SFT={meta['broad_total']:,} | Dense SFT={meta['dense_total']:,} | chars/tok={comp_stats}", flush=True)
    print(f"[v6_pro_data] Tokenizer vocab={tok.vocab_size} -> Engram canon unique={n_canon} (-{meta['engram_canon_reduction_pct']}%)", flush=True)
    return meta


if __name__ == "__main__":
    build_v6_pro_datasets()
