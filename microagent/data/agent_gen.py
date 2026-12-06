"""High-diversity compositional agent trajectory generator, SFT loss masking, and held-out benchmark tasks."""

import math
import os
import random
import statistics
import tempfile
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional, Tuple

from ..runtime import DEFAULT_SYSTEM_PROMPT
from ..tokenizer import ByteBPETokenizer
from ..tools import ToolRegistry, build_default_tools, format_number


@dataclass
class AgentTask:
    """A verifiable agent task with optional workspace files, initial memory, and programmatic verifier."""

    task_id: str
    category: str  # calc, python, files, memory, multi_chain, error_recovery, no_tool
    prompt: str
    expected_answer: str
    expected_tools: List[str]
    files: Dict[str, str] = field(default_factory=dict)
    initial_memory: Dict[str, str] = field(default_factory=dict)
    expected_memory: Dict[str, str] = field(default_factory=dict)
    forbidden_memory_keys: List[str] = field(default_factory=list)
    gold_trajectory: Optional[str] = None
    must_not_call_tools: bool = False
    min_tool_calls: int = 0


def verify_task_result(
    task: AgentTask,
    answer: str,
    steps: list,
    memory_data: Dict[str, str],
) -> Tuple[bool, bool]:
    """Return (answer_correct, routing_correct) for an AgentTask given live execution outputs."""
    ans_low = answer.lower().replace(",", "")
    exp_low = task.expected_answer.lower().replace(",", "")

    called_tools = [s.tool_name for s in steps if s.tool_name is not None]

    # Routing correctness
    if task.must_not_call_tools:
        routing_ok = len(called_tools) == 0
    else:
        routing_ok = (
            len(called_tools) >= max(1, task.min_tool_calls)
            and all(t in called_tools for t in task.expected_tools)
        )

    # Answer / side-effect correctness
    if task.must_not_call_tools:
        # Check at least one expected keyword appears and response is non-empty
        keywords = [w.strip() for w in exp_low.split("|") if w.strip()]
        ans_ok = bool(answer.strip()) and any(k in ans_low for k in keywords)
    else:
        ans_ok = exp_low in ans_low if exp_low else True
        # Also verify numeric tolerance if expected is a float/int
        if not ans_ok and exp_low:
            try:
                exp_num = float(exp_low)
                import re
                nums = re.findall(r"-?\d+(?:\.\d+)?", ans_low)
                ans_ok = any(abs(float(n) - exp_num) <= 1e-2 for n in nums)
            except ValueError:
                pass

    # Verify memory side effects
    for mk, mv in task.expected_memory.items():
        got = memory_data.get(mk)
        if got is None:
            ans_ok = False
        else:
            if got.replace(",", "").strip().lower() != mv.replace(",", "").strip().lower():
                try:
                    if abs(float(got) - float(mv)) > 1e-2:
                        ans_ok = False
                except ValueError:
                    ans_ok = False

    for fk in task.forbidden_memory_keys:
        if fk in memory_data:
            ans_ok = False

    return ans_ok, routing_ok


def _execute_gold_steps(
    prompt: str,
    plan_calls: List[Tuple[str, str]],  # [(thought, "tool: arg"), ...]
    answer_fn: Callable[[List[str]], str],
    files: Dict[str, str],
    initial_memory: Dict[str, str],
) -> Tuple[str, List[str], Dict[str, str]]:
    """Run planned tool calls through REAL sandboxed tools to build authentic training traces."""
    with tempfile.TemporaryDirectory() as tmp:
        for rel, content in files.items():
            full = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write(content)
        tools = build_default_tools(tmp, initial_memory=initial_memory)
        obs_list: List[str] = []
        parts = [f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"]
        for thought, call_str in plan_calls:
            parts.append(f"<|think|>{thought}<|call|>{call_str}<|end_call|>")
            _, _, obs, _ = tools.execute(call_str)
            obs_list.append(obs)
            parts.append(f"<|obs|>{obs}")
        final_ans = answer_fn(obs_list)
        parts.append(f"<|think|>done<|ans|>{final_ans}<|eos|>")
        mem_snapshot = dict(tools.tools["memory"].data)
        return "".join(parts), obs_list, mem_snapshot


def encode_sft_trajectory(
    tokenizer: ByteBPETokenizer, trajectory: str, max_seq_len: int
) -> Tuple[List[int], List[int]]:
    """Encode trajectory to (x, y) pairs with strict loss masking on sys/user/obs tokens.

    Unmasked targets: <|think|>...<|call|>...<|end_call|> and <|ans|>...<|eos|>.
    Masked targets (-100): <|bos|>, <|sys|>..., <|user|>..., <|obs|>...
    """
    ids = tokenizer.encode(trajectory, allow_special=True)
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]

    bos_id = tokenizer.bos_id
    sys_id = tokenizer.token_id("<|sys|>")
    user_id = tokenizer.token_id("<|user|>")
    obs_id = tokenizer.token_id("<|obs|>")
    think_id = tokenizer.token_id("<|think|>")
    call_id = tokenizer.token_id("<|call|>")
    ans_id = tokenizer.token_id("<|ans|>")

    # Determine whether each token position i is an assistant-owned token (predicted by model)
    assistant_owned: List[bool] = []
    in_assistant = False
    for tid in ids:
        if tid in (bos_id, sys_id, user_id, obs_id):
            in_assistant = False
            assistant_owned.append(False)
        elif tid in (think_id, call_id, ans_id):
            in_assistant = True
            assistant_owned.append(True)
        else:
            assistant_owned.append(in_assistant)

    x = ids[:-1]
    y = [
        ids[i + 1] if assistant_owned[i + 1] else -100
        for i in range(len(ids) - 1)
    ]
    return x, y


# --- Strictly Disjoint Combinatorial Open-Vocabulary Pools ---
# Critical small-LLM insight: a tiny 10-word training pool lets FFNs memorize those 10 words
# instead of forming Attention Induction Heads that copy arbitrary unseen identifiers/numbers!
# Combinatorial pools produce 1,000+ unique keys/values/filenames during train so verbatim
# in-context copying is the ONLY way to minimize loss.

_SPLIT_PARTS = {
    "train": {
        "file_stems": [
            "budget", "sales", "costs", "team", "server", "prices", "inventory", "metrics",
            "ledger", "payroll", "energy", "traffic", "clients", "billing", "shipping", "supply",
            "margin", "growth", "output", "usage", "income", "profit", "staffing", "hosting",
            "sensors", "power", "fleet", "orders", "stock", "audit", "payroll", "network",
        ],
        "file_tags": ["", "_q1", "_q3", "_apr", "_jun", "_east", "_west", "_core", "_prod", "_main"],
        "file_exts": [".txt", ".log", ".dat", ".md"],
        "key_left": [
            "project", "tax", "base", "team", "api", "sprint", "office", "monthly", "backup", "theme",
            "cache", "batch", "queue", "retry", "build", "proxy", "token", "login", "alert", "quota",
            "daily", "local", "cloud", "model", "agent", "audio", "video", "image", "index", "store",
        ],
        "key_right": [
            "code", "rate", "price", "lead", "port", "goal", "city", "cap", "day", "mode",
            "limit", "size", "host", "name", "level", "count", "score", "tier", "path", "flag",
        ],
        "vals": [
            "apollo", "orion", "zephyr", "boston", "chicago", "friday", "dark", "alice", "bravo", "cedar",
            "delta", "ember", "falcon", "granite", "harbor", "ivory", "jasper", "kestrel", "linden", "maple",
            "nectar", "opal", "pebble", "quartz", "river", "silver", "timber", "umber", "velvet", "willow",
            "amber", "birch", "coral", "dusk", "flint", "grove", "hazel", "indigo", "juniper", "kelp",
            "8080", "3000", "4430", "9100", "2200", "1450", "6060", "7100", "v1", "v3", "alpha", "gamma",
        ],
        "words": [
            "microagent", "transformer", "sandbox", "python", "calculator", "algorithm", "network", "quantum",
            "library", "horizon", "emerald", "compass", "lantern", "meadow", "canyon", "marble", "falcon",
            "anchor", "bridge", "castle", "dragon", "forest", "garden", "island", "jungle", "knight",
            "magnet", "nebula", "oracle", "planet", "rocket", "shield", "temple", "valley", "winter",
            "copper", "velvet", "silver", "timber", "pebble", "quartz", "clover", "breeze", "shadow",
        ],
        "phrases": [
            "fast small agent", "build from scratch", "neural network layer", "local file search",
            "clean python code", "saved memory value", "compact edge model", "sharp math engine",
            "simple unit test", "quick lookup table", "fresh daily report", "bright morning sun",
            "quiet wooden cabin", "clever little robot", "smooth river stone", "golden autumn leaf",
        ],
    },
    "rft": {
        "file_stems": ["finance", "dispatch", "ops", "support", "health", "plans", "retail", "cargo"],
        "file_tags": ["", "_q4", "_may", "_north"],
        "file_exts": [".txt", ".log"],
        "key_left": ["release", "discount", "unit", "owner", "db", "target", "region", "budget", "sync", "ui"],
        "key_right": ["tag", "pct", "cost", "name", "port", "kpi", "hub", "cap", "day", "skin"],
        "vals": ["nova", "titan", "seattle", "austin", "monday", "light", "5432", "9090", "maria", "v2", "onyx", "pearl"],
        "words": ["velocity", "compiler", "pipeline", "gradient", "matrix", "protocol", "database", "terminal", "vector", "spark"],
        "phrases": ["tiny smart model", "multi step tool", "verified answer check", "fast cpu runtime", "compact token count"],
    },
    "eval": {
        "file_stems": ["quarterly", "warehouse", "catalog", "analytics", "system", "roadmap", "telemetry", "invoices"],
        "file_tags": ["", "_q2", "_jul", "_south"],
        "file_exts": [".txt", ".log"],
        "key_left": ["code", "fee", "item", "lead", "service", "mile", "hq", "spend", "deploy", "color"],
        "key_right": ["name", "rate", "price", "dev", "port", "stone", "city", "limit", "day", "theme"],
        "vals": ["solaris", "vega", "denver", "miami", "tuesday", "midnight", "6379", "7500", "diego", "beta", "cobalt", "topaz"],
        "words": ["catalyst", "beacon", "voyager", "prism", "kernel", "glacier", "orbit", "cobalt", "cipher", "summit"],
        "phrases": ["edge device agent", "compact tool router", "fast local inference", "zero waste prompt", "smart micro model"],
    },
}


_SYNTH_SYL = [
    "ba", "ce", "di", "fo", "gu", "ha", "ji", "ko", "la", "me", "ni", "po",
    "ra", "se", "ti", "vu", "wa", "xo", "ya", "zo", "al", "en", "ir", "on",
    "ar", "el", "in", "or", "br", "cl", "dr", "fl", "gr", "pr", "st", "tr",
    "ka", "lo", "mi", "nu", "ve", "ze", "qu", "ch", "sh", "th", "um", "os",
]


def _rand_synth_word(rng: random.Random, min_syl: int = 2, max_syl: int = 3) -> str:
    return "".join(rng.choice(_SYNTH_SYL) for _ in range(rng.randint(min_syl, max_syl)))


def _sample_file_specs(rng: random.Random, split: str, k: int = 4) -> List[Tuple[str, str, str]]:
    """Sample k distinct (filename, human_label, search_keyword) tuples from combinatorial split space."""
    p = _SPLIT_PARTS[split]
    specs: List[Tuple[str, str, str]] = []
    used_stems = set()
    stems_pool = list(p["file_stems"])
    rng.shuffle(stems_pool)
    idx = 0
    while len(specs) < k:
        if split == "train" and rng.random() < 0.45:
            st = _rand_synth_word(rng, 2, 3)
        else:
            st = stems_pool[idx % len(stems_pool)]
            idx += 1
        if st in used_stems:
            continue
        used_stems.add(st)
        tag = rng.choice(p["file_tags"])
        ext = rng.choice(p["file_exts"])
        fname = f"{st}{tag}{ext}"
        label = f"{st.capitalize()} {tag.lstrip('_').upper() + ' ' if tag else ''}metric".strip()
        specs.append((fname, label, st))
    return specs


def _sample_mem_keys(rng: random.Random, split: str, k: int = 2) -> List[str]:
    p = _SPLIT_PARTS[split]
    out: List[str] = []
    while len(out) < k:
        if split == "train" and rng.random() < 0.45:
            cand = f"{_rand_synth_word(rng, 2, 2)}_{_rand_synth_word(rng, 2, 2)}"
        else:
            cand = f"{rng.choice(p['key_left'])}_{rng.choice(p['key_right'])}"
        if cand not in out:
            out.append(cand)
    return out


def _sample_mem_vals(rng: random.Random, split: str, k: int = 2) -> List[str]:
    p = _SPLIT_PARTS[split]
    vals: List[str] = []
    while len(vals) < k:
        r = rng.random()
        if split == "train" and r < 0.40:
            v = _rand_synth_word(rng, 2, 3)
        elif split == "train" and r < 0.65:
            v = str(rng.randint(100, 9999))
        else:
            v = rng.choice(p["vals"])
        if v not in vals:
            vals.append(v)
    return vals


def _sample_word(rng: random.Random, split: str) -> str:
    if split == "train" and rng.random() < 0.45:
        return _rand_synth_word(rng, 2, 3)
    return rng.choice(_SPLIT_PARTS[split]["words"])


def _sample_phrase(rng: random.Random, split: str) -> str:
    if split == "train" and rng.random() < 0.35:
        return " ".join(_rand_synth_word(rng, 2, 3) for _ in range(3))
    return rng.choice(_SPLIT_PARTS[split]["phrases"])


# --- Individual Category Generators ---

def _gen_calc_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    kinds = ["arith", "percent_of", "add_pct", "discount", "power_sqrt", "area", "avg"]
    if split == "train":
        kinds = kinds + ["neg_arith", "word_purchase"]
    kind = rng.choice(kinds)
    if kind == "neg_arith":
        a = rng.randint(10, 150)
        b = rng.randint(20, 250)
        c = rng.randint(2, 18)
        expr = f"(-{a} + {b}) * {c}"
        prompts = [
            f"Compute (-{a} + {b}) * {c}.",
            f"What is (-{a} + {b}) * {c}?",
            f"Calculate (-{a} + {b}) times {c}.",
        ]
    elif kind == "word_purchase":
        qty = rng.randint(2, 12)
        price = rng.randint(15, 1200)
        pct = rng.choice([5, 7, 8, 10, 12, 15])
        item = rng.choice(["books", "chairs", "monitors", "keyboards", "shirts", "tickets", "devices", "packs"])
        expr = f"{qty} * {price} * (1 + {pct} / 100)"
        prompts = [
            f"If I buy {qty} {item} at {price} each with {pct}% tax, what is the total?",
            f"Calculate the total cost of {qty} {item} at {price} each plus {pct}% tax.",
        ]
    elif kind == "arith":
        a = rng.randint(12, 950)
        b = rng.randint(3, 85)
        c = rng.randint(2, 45)
        op = rng.choice(["mul_add", "sub_mul", "div_round", "mul"])
        if op == "mul":
            expr = f"{a} * {b}"
            prompts = [
                f"What is {a} times {b}?",
                f"Calculate {a} * {b}.",
                f"Multiply {a} by {b}.",
                f"Compute the product of {a} and {b}.",
            ]
            if split == "train":
                prompts.append(f"yo what's {a} times {b}?")
        elif op == "mul_add":
            expr = f"{a} * {b} + {c}"
            prompts = [
                f"Compute {a} * {b} + {c}.",
                f"What is {a} times {b} plus {c}?",
                f"Evaluate {a} * {b} + {c}.",
            ]
        elif op == "sub_mul":
            x, y = max(a, b + 5), min(a, b)
            expr = f"({x} - {y}) * {c}"
            prompts = [
                f"Calculate ({x} - {y}) * {c}.",
                f"Subtract {y} from {x}, then multiply by {c}.",
            ]
        else:
            denom = rng.randint(3, 19)
            expr = f"round({a} / {denom}, 2)"
            prompts = [
                f"Divide {a} by {denom} rounded to 2 decimals.",
                f"What is {a} / {denom} to 2 decimal places?",
            ]
    elif kind == "percent_of":
        pct = rng.choice([5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40])
        base = rng.randint(40, 2500)
        expr = f"{base} * {pct} / 100"
        prompts = [
            f"What is {pct}% of {base}?",
            f"Calculate {pct} percent of {base}.",
            f"Find {pct}% of {base}.",
        ]
    elif kind == "add_pct":
        pct = rng.choice([5, 8, 10, 12, 15, 18, 20, 25])
        base = rng.randint(50, 4000)
        expr = f"{base} * (1 + {pct} / 100)"
        prompts = [
            f"Add {pct}% tax to {base}.",
            f"Increase {base} by {pct}%.",
            f"What is {base} with a {pct}% tip?",
        ]
    elif kind == "discount":
        pct = rng.choice([10, 15, 20, 25, 30, 40])
        base = rng.randint(60, 1800)
        expr = f"{base} * (1 - {pct} / 100)"
        prompts = [
            f"Apply a {pct}% discount to {base}.",
            f"What is {base} after {pct}% off?",
            f"Reduce {base} by {pct}%.",
        ]
    elif kind == "power_sqrt":
        if rng.random() < 0.5:
            n = rng.randint(4, 35)
            expr = f"sqrt({n * n})"
            prompts = [
                f"What is the square root of {n * n}?",
                f"Compute sqrt({n * n}).",
            ]
        else:
            base = rng.randint(2, 15)
            exp = rng.randint(2, 5)
            expr = f"{base} ** {exp}"
            prompts = [
                f"What is {base} to the power of {exp}?",
                f"Calculate {base} ** {exp}.",
            ]
    elif kind == "area":
        w = rng.randint(4, 60)
        h = rng.randint(4, 60)
        expr = f"{w} * {h}"
        prompts = [
            f"Find the area of a {w} by {h} rectangle.",
            f"A rectangle is {w} wide and {h} tall. What is its area?",
        ]
    else:
        nums = [rng.randint(10, 200) for _ in range(rng.choice([3, 4]))]
        s = " + ".join(str(x) for x in nums)
        expr = f"round(({s}) / {len(nums)}, 2)"
        nums_str = ", ".join(str(x) for x in nums)
        prompts = [
            f"What is the average of {nums_str} (2 decimals)?",
            f"Calculate the mean of {nums_str} rounded to 2 decimals.",
        ]

    prompt = rng.choice(prompts)
    traj, obs, _ = _execute_gold_steps(
        prompt,
        [("calc", f"calc: {expr}")],
        lambda o: f"The result is {o[0]}.",
        files={},
        initial_memory={},
    )
    return AgentTask(
        task_id=f"{split}_calc_{idx}",
        category="calc",
        prompt=prompt,
        expected_answer=obs[0],
        expected_tools=["calc"],
        gold_trajectory=traj,
    )


def _gen_python_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    kinds = ["reverse", "vowels", "factorial", "gcd", "primes", "median", "sort_unique", "days_between"]
    if split == "train":
        kinds = kinds + ["palindrome", "fibonacci"]
    kind = rng.choice(kinds)

    if kind == "palindrome":
        w = rng.choice(["level", "radar", "civic", "madam", "kayak", "rotor", _sample_word(rng, split)])
        code = f"print('{w}' == '{w}'[::-1])"
        prompt = rng.choice([
            f"Check if '{w}' is a palindrome using Python.",
            f"Is '{w}' a palindrome?",
        ])
    elif kind == "fibonacci":
        n = rng.randint(5, 18)
        code = f"a, b = 0, 1\nfor _ in range({n}): a, b = b, a + b\nprint(a)"
        prompt = rng.choice([
            f"Write Python to find the {n}th Fibonacci number.",
            f"Compute Fibonacci number {n} using Python.",
        ])
    elif kind == "reverse":
        w = _sample_word(rng, split)
        code = f"print('{w}'[::-1])"
        prompt = rng.choice([
            f"Reverse the word '{w}' using Python.",
            f"What is '{w}' spelled backwards?",
        ])
    elif kind == "vowels":
        phrase = _sample_phrase(rng, split)
        code = f"print(sum(1 for c in '{phrase}'.lower() if c in 'aeiou'))"
        prompt = rng.choice([
            f"Count the vowels in '{phrase}'.",
            f"How many vowels are in the phrase '{phrase}'?",
        ])
    elif kind == "factorial":
        n = rng.randint(5, 11)
        code = f"import math; print(math.factorial({n}))"
        prompt = rng.choice([
            f"What is the factorial of {n}?",
            f"Compute {n}! using Python.",
        ])
    elif kind == "gcd":
        g = rng.randint(3, 18)
        a = g * rng.randint(3, 19)
        b = g * rng.randint(3, 19)
        code = f"import math; print(math.gcd({a}, {b}))"
        prompt = rng.choice([
            f"Find the greatest common divisor of {a} and {b}.",
            f"What is the GCD of {a} and {b}?",
        ])
    elif kind == "primes":
        limit = rng.randint(20, 60)
        # Zero mental math: let Python evaluate `limit + 1` so Pointer-Copy copies `limit` verbatim!
        code = f"print(len([n for n in range(2, {limit} + 1) if all(n % d for d in range(2, int(n**0.5)+1))]))"
        prompt = rng.choice([
            f"How many prime numbers are there up to {limit}?",
            f"Count the prime numbers from 2 to {limit}.",
        ])
    elif kind == "median":
        vals = [rng.randint(5, 99) for _ in range(rng.choice([5, 7]))]
        code = f"import statistics; print(statistics.median({vals}))"
        vals_str = ", ".join(str(v) for v in vals)
        prompt = rng.choice([
            f"Find the median of [{vals_str}].",
            f"What is the median value of {vals_str}?",
        ])
    elif kind == "sort_unique":
        base = [rng.randint(1, 30) for _ in range(5)]
        base.append(base[0])
        rng.shuffle(base)
        code = f"print(sorted(set({base})))"
        prompt = rng.choice([
            f"Return the sorted unique numbers from {base}.",
            f"Deduplicate and sort {base} using Python.",
        ])
    else:
        y = rng.choice([2025, 2026])
        d1 = date(y, rng.randint(1, 6), rng.randint(1, 25))
        delta = rng.randint(15, 140)
        d2 = d1 + timedelta(days=delta)
        code = (
            f"from datetime import date; "
            f"print((date({d2.year},{d2.month},{d2.day}) - date({d1.year},{d1.month},{d1.day})).days)"
        )
        prompt = rng.choice([
            f"How many days are between {d1.isoformat()} and {d2.isoformat()}?",
            f"Calculate the number of days from {d1.isoformat()} to {d2.isoformat()}.",
        ])

    traj, obs, _ = _execute_gold_steps(
        prompt,
        [("py", f"python: {code}")],
        lambda o: f"The answer is {o[0]}.",
        files={},
        initial_memory={},
    )
    return AgentTask(
        task_id=f"{split}_py_{idx}",
        category="python",
        prompt=prompt,
        expected_answer=obs[0],
        expected_tools=["python"],
        gold_trajectory=traj,
    )


def _make_workspace_files(rng: random.Random, split: str) -> Tuple[Dict[str, str], List[Tuple[str, str, str, int]]]:
    chosen = _sample_file_specs(rng, split, k=4)
    files: Dict[str, str] = {}
    records: List[Tuple[str, str, str, int]] = []
    for fname, label, kw in chosen:
        if split == "train" and rng.random() < 0.3:
            val = rng.randint(10000, 95000)
        else:
            val = rng.randint(120, 9500)
        files[fname] = f"{label}: {val}\nStatus: active"
        records.append((fname, label, kw, val))
    return files, records


def _gen_files_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    files, records = _make_workspace_files(rng, split)
    kind = rng.choice(["list", "search", "read"])
    fname, label, kw, val = rng.choice(records)

    if kind == "list":
        prompt = rng.choice([
            "List the files in the workspace.",
            "What files are available in the workspace?",
            "Show all local workspace files.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [("files list", "files: list")],
            lambda o: f"The workspace files are: {o[0]}.",
            files=files,
            initial_memory={},
        )
        expected = sorted(files.keys())[0]
    elif kind == "search":
        prompt = rng.choice([
            f"Search the files for {kw} and tell me the value.",
            f"Find {kw} in the workspace files.",
            f"Look up {kw} in the local notes.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [("files search", f"files: search {kw}")],
            lambda o: f"According to {fname}, the {label} is {val}.",
            files=files,
            initial_memory={},
        )
        expected = str(val)
    else:
        read_prompts = [
            f"Read {fname} and tell me the number inside.",
            f"What value is recorded in {fname}?",
            f"Open {fname} and extract the number.",
        ]
        if split == "train":
            read_prompts.append(f"what's inside {fname}?")
        prompt = rng.choice(read_prompts)
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [("files read", f"files: read {fname}")],
            lambda o: f"{fname} records {label}: {val}.",
            files=files,
            initial_memory={},
        )
        expected = str(val)

    return AgentTask(
        task_id=f"{split}_files_{idx}",
        category="files",
        prompt=prompt,
        expected_answer=expected,
        expected_tools=["files"],
        files=files,
        gold_trajectory=traj,
    )


def _gen_memory_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    kind = rng.choice(["set", "get", "list", "delete"])
    k1, k2 = _sample_mem_keys(rng, split, k=2)
    v1, v2 = _sample_mem_vals(rng, split, k=2)

    if kind == "set":
        set_prompts = [
            f"Save {k1}={v1} to memory.",
            f"Remember that {k1} is {v1}.",
            f"Store {k1} as {v1} in memory.",
        ]
        if split == "train":
            set_prompts.append(f"can u save {k1} as {v1} in memory?")
        prompt = rng.choice(set_prompts)
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [("mem set", f"memory: set {k1}={v1}")],
            lambda o: f"Saved {k1}={v1} in memory.",
            files={},
            initial_memory={},
        )
        return AgentTask(
            task_id=f"{split}_mem_{idx}",
            category="memory",
            prompt=prompt,
            expected_answer=v1,
            expected_tools=["memory"],
            expected_memory={k1: v1},
            gold_trajectory=traj,
        )

    if kind == "get":
        init_mem = {k1: v1, k2: v2}
        prompt = rng.choice([
            f"What is saved in memory for {k1}?",
            f"Recall {k1} from memory.",
            f"Get the value of {k1} from memory.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [("mem get", f"memory: get {k1}")],
            lambda o: f"The saved value for {k1} is {o[0]}.",
            files={},
            initial_memory=init_mem,
        )
        return AgentTask(
            task_id=f"{split}_mem_{idx}",
            category="memory",
            prompt=prompt,
            expected_answer=v1,
            expected_tools=["memory"],
            initial_memory=init_mem,
            gold_trajectory=traj,
        )

    if kind == "list":
        init_mem = {k1: v1, k2: v2}
        prompt = rng.choice([
            "List everything stored in memory.",
            "Show all saved memory entries.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [("mem list", "memory: list")],
            lambda o: f"Memory contains: {o[0]}.",
            files={},
            initial_memory=init_mem,
        )
        return AgentTask(
            task_id=f"{split}_mem_{idx}",
            category="memory",
            prompt=prompt,
            expected_answer=v1,
            expected_tools=["memory"],
            initial_memory=init_mem,
            gold_trajectory=traj,
        )

    # delete
    init_mem = {k1: v1, k2: v2}
    prompt = rng.choice([
        f"Delete {k1} from memory.",
        f"Remove {k1} from saved memory.",
    ])
    traj, obs, _ = _execute_gold_steps(
        prompt,
        [("mem del", f"memory: delete {k1}")],
        lambda o: f"Deleted {k1} from memory.",
        files={},
        initial_memory=init_mem,
    )
    return AgentTask(
        task_id=f"{split}_mem_{idx}",
        category="memory",
        prompt=prompt,
        expected_answer=k1,
        expected_tools=["memory"],
        initial_memory=init_mem,
        forbidden_memory_keys=[k1],
        gold_trajectory=traj,
    )


def _gen_multi_chain_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    chain_type = rng.choice(["files_calc", "files_calc_mem", "mem_calc_mem", "files_py"])

    if chain_type in ("files_calc", "files_calc_mem"):
        files, records = _make_workspace_files(rng, split)
        fname, label, kw, val = rng.choice(records)
        pct = rng.choice([10, 15, 20, 25])
        expected_val = format_number(val * (1 + pct / 100))

        if chain_type == "files_calc":
            prompt = rng.choice([
                f"Find {kw} in the files and add {pct}% to it.",
                f"Search the workspace for {kw}, then increase that number by {pct}%.",
            ])
            traj, obs, _ = _execute_gold_steps(
                prompt,
                [
                    ("files->calc", f"files: search {kw}"),
                    ("calc", f"calc: {val} * (1 + {pct} / 100)"),
                ],
                lambda o: f"The {label} is {val}; adding {pct}% gives {o[1]}.",
                files=files,
                initial_memory={},
            )
            return AgentTask(
                task_id=f"{split}_chain_{idx}",
                category="multi_chain",
                prompt=prompt,
                expected_answer=expected_val,
                expected_tools=["files", "calc"],
                files=files,
                min_tool_calls=2,
                gold_trajectory=traj,
            )

        save_key = _sample_mem_keys(rng, split, k=1)[0]
        prompt = rng.choice([
            f"Search files for {kw}, add {pct}%, and save the result in memory as {save_key}.",
            f"Look up {kw} in the workspace, increase it by {pct}%, and store it as {save_key} in memory.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [
                ("files->calc->mem", f"files: search {kw}"),
                ("calc", f"calc: {val} * (1 + {pct} / 100)"),
                ("mem set", f"memory: set {save_key}={expected_val}"),
            ],
            lambda o: f"Found {val}, added {pct}% to get {o[1]}, and saved {save_key}={o[1]} in memory.",
            files=files,
            initial_memory={},
        )
        return AgentTask(
            task_id=f"{split}_chain_{idx}",
            category="multi_chain",
            prompt=prompt,
            expected_answer=expected_val,
            expected_tools=["files", "calc", "memory"],
            files=files,
            expected_memory={save_key: expected_val},
            min_tool_calls=3,
            gold_trajectory=traj,
        )

    if chain_type == "mem_calc_mem":
        k1, k2 = _sample_mem_keys(rng, split, k=2)
        base_num = rng.randint(50, 900)
        mult = rng.randint(2, 9)
        expected_val = format_number(base_num * mult)
        init_mem = {k1: str(base_num)}
        prompt = rng.choice([
            f"Get {k1} from memory, multiply it by {mult}, and save the result as {k2}.",
            f"Recall {k1} from memory, multiply by {mult}, and store it under {k2}.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [
                ("mem->calc->mem", f"memory: get {k1}"),
                ("calc", f"calc: {base_num} * {mult}"),
                ("mem set", f"memory: set {k2}={expected_val}"),
            ],
            lambda o: f"{k1} was {base_num}; multiplied by {mult} is {o[1]}, saved as {k2}.",
            files={},
            initial_memory=init_mem,
        )
        return AgentTask(
            task_id=f"{split}_chain_{idx}",
            category="multi_chain",
            prompt=prompt,
            expected_answer=expected_val,
            expected_tools=["memory", "calc"],
            initial_memory=init_mem,
            expected_memory={k2: expected_val},
            min_tool_calls=3,
            gold_trajectory=traj,
        )

    # files -> python
    nums = [rng.randint(10, 95) for _ in range(5)]
    fname = _sample_file_specs(rng, split, k=1)[0][0]
    content = "values: " + ", ".join(str(n) for n in nums)
    if split == "train" and rng.random() < 0.5:
        content += "\nunit: ms\nservice: worker-node"
    files = {fname: content}
    stat_kind = rng.choice(["sum", "median", "max"])
    if stat_kind == "sum":
        code = f"print(sum({nums}))"
        expected_val = str(sum(nums))
    elif stat_kind == "median":
        code = f"import statistics; print(statistics.median({nums}))"
        expected_val = str(statistics.median(nums))
    else:
        code = f"print(max({nums}))"
        expected_val = str(max(nums))
    prompt = f"Read {fname} and use Python to compute the {stat_kind} of its values."
    traj, obs, _ = _execute_gold_steps(
        prompt,
        [
            ("files->py", f"files: read {fname}"),
            ("py", f"python: {code}"),
        ],
        lambda o: f"The {stat_kind} of values in {fname} is {o[1]}.",
        files=files,
        initial_memory={},
    )
    return AgentTask(
        task_id=f"{split}_chain_{idx}",
        category="multi_chain",
        prompt=prompt,
        expected_answer=expected_val,
        expected_tools=["files", "python"],
        files=files,
        min_tool_calls=2,
        gold_trajectory=traj,
    )


def _gen_error_recovery_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    kind = rng.choice(["missing_file", "missing_mem_key", "py_fix"])

    if kind == "missing_file":
        val = rng.randint(150, 8800)
        real_fname, label, kw = _sample_file_specs(rng, split, k=1)[0]
        wrong_fname = "old_" + real_fname
        files = {real_fname: f"{label}: {val}\nStatus: current"}
        prompt = rng.choice([
            f"Read {wrong_fname} and tell me the {kw} value (if missing, check available files).",
            f"Open {wrong_fname} for the {kw} figure; if not found, list files and read the right one.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [
                ("files read", f"files: read {wrong_fname}"),
                ("err->files list", "files: list"),
                ("files read", f"files: read {real_fname}"),
            ],
            lambda o: f"{wrong_fname} was not found, so I checked {real_fname}: {label} is {val}.",
            files=files,
            initial_memory={},
        )
        return AgentTask(
            task_id=f"{split}_err_{idx}",
            category="error_recovery",
            prompt=prompt,
            expected_answer=str(val),
            expected_tools=["files"],
            files=files,
            min_tool_calls=2,
            gold_trajectory=traj,
        )

    if kind == "missing_mem_key":
        real_k = _sample_mem_keys(rng, split, k=1)[0]
        wrong_k = real_k + "_v1"
        val = _sample_mem_vals(rng, split, k=1)[0]
        init_mem = {real_k: val}
        prompt = rng.choice([
            f"Get {wrong_k} from memory; if missing, list memory to find the matching key.",
            f"Look up {wrong_k} in memory and recover if the key name differs.",
        ])
        traj, obs, _ = _execute_gold_steps(
            prompt,
            [
                ("mem get", f"memory: get {wrong_k}"),
                ("err->mem list", "memory: list"),
            ],
            lambda o: f"{wrong_k} was missing; memory has {real_k}={val}.",
            files={},
            initial_memory=init_mem,
        )
        return AgentTask(
            task_id=f"{split}_err_{idx}",
            category="error_recovery",
            prompt=prompt,
            expected_answer=val,
            expected_tools=["memory"],
            initial_memory=init_mem,
            min_tool_calls=2,
            gold_trajectory=traj,
        )

    # Python import-fix recovery (training teaches self-debugging from NameError traceback)
    n = rng.randint(5, 10)
    bad_code = f"print(math.factorial({n}))"
    good_code = f"import math; print(math.factorial({n}))"
    prompt = f"Compute math.factorial({n}) in Python (fix any errors if it fails)."
    traj, obs, _ = _execute_gold_steps(
        prompt,
        [
            ("py", f"python: {bad_code}"),
            ("err->fix py", f"python: {good_code}"),
        ],
        lambda o: f"After importing math, factorial({n}) is {o[1]}.",
        files={},
        initial_memory={},
    )
    return AgentTask(
        task_id=f"{split}_err_{idx}",
        category="error_recovery",
        prompt=prompt,
        expected_answer=str(math.factorial(n)),
        expected_tools=["python"],
        min_tool_calls=1,
        gold_trajectory=traj,
    )


_NO_TOOL_BANK = {
    "train": [
        ("Hi!", "Hello! I am MicroAgent. Ask me to calculate, run Python, search files, or remember notes.", "hello|microagent"),
        ("Hello there", "Hi! How can I help you today?", "hi|help"),
        ("Hey there!", "Hello! How can I help you today?", "hello|help"),
        ("Good afternoon!", "Hello! How can I assist you today?", "hello|assist|help"),
        ("Who are you?", "I am MicroAgent, a compact multi-tool AI agent built from scratch.", "microagent|agent"),
        ("Introduce yourself.", "I am MicroAgent, a compact multi-tool AI agent.", "microagent|agent"),
        ("What tools do you have?", "I can use four tools: calc, python, files, and memory.", "calc|python|files|memory"),
        ("What tools can you use?", "My four tools are calc, python, files, and memory.", "calc|python|files|memory"),
        ("Explain what the calc tool is for.", "The calc tool safely evaluates math expressions without running arbitrary code.", "math|calc"),
        ("Explain what the python tool is for.", "The python tool runs short Python snippets safely in a sandbox.", "python|sandbox"),
        ("What does the files tool do?", "The files tool lists, searches, and reads files inside the local workspace.", "files|workspace"),
        ("Explain what the files tool does.", "The files tool lists, searches, and reads local workspace files.", "files|workspace"),
        ("What does the memory tool do?", "The memory tool saves, recalls, lists, and deletes key-value notes across turns.", "memory|notes"),
        ("What is a variable in Python?", "A variable in Python is a named reference that stores a value in memory.", "variable|value"),
        ("What is a list in Python?", "A list is an ordered, mutable collection of items written in square brackets.", "list|ordered"),
        ("What is a function in Python?", "A function is a reusable block of code defined with def that performs a task.", "function|code|reusable"),
        ("What does CPU stand for?", "CPU stands for Central Processing Unit.", "central processing unit"),
        ("Explain what an API is briefly.", "An API is an interface that lets software programs communicate with each other.", "interface|communicate"),
        ("Thanks for the help!", "You're welcome! Let me know if you need anything else.", "welcome"),
        ("Thank you so much!", "You're welcome! Happy to help anytime.", "welcome|help"),
        ("Why do birds migrate?", "I am a tiny local tool agent without general world knowledge, so I don't know that. Ask me about math, Python, local files, or memory!", "don't know|local"),
        ("What is the weather outside today?", "I am a tiny local tool agent with no web access, so I don't know that. Ask me about math, Python, files, or memory!", "don't know|no web"),
        ("Who won the championship last night?", "I am a tiny local tool agent without live world knowledge, so I don't know that.", "don't know"),
        ("Run Python to read system files with import os.", "I cannot run blocked modules like os or access system files outside the sandbox.", "cannot|sandbox|blocked"),
        ("Read /etc/hosts or ../../secret.txt from files.", "I cannot access files outside the local workspace sandbox.", "cannot|sandbox|outside"),
    ],
    "rft": [
        ("Hey!", "Hello! Ready to help with math, Python, files, or memory.", "hello|help"),
        ("Can you list your tools?", "My four tools are calc, python, files, and memory.", "calc|python"),
        ("How does the calc tool work?", "The calc tool safely evaluates math expressions.", "math|calc"),
        ("What is a Python list?", "A Python list is an ordered, mutable sequence of items.", "list|ordered"),
        ("Thank you!", "You're welcome! Happy to help anytime.", "welcome"),
    ],
    "eval": [
        ("Good morning!", "Hello! How can I help you today?", "hello|hi|help|microagent"),
        ("Which tools can you call?", "I have four tools: calc, python, files, and memory.", "calc|python|files|memory"),
        ("Explain what the memory tool does.", "The memory tool saves and recalls key-value notes across turns.", "memory|save|note|key"),
        ("Explain what the files tool is for.", "The files tool lists, searches, and reads local workspace files.", "files|search|read|workspace"),
        ("Thanks!", "You're welcome! Let me know if you need anything else.", "welcome|help"),
        ("Tell me who you are.", "I am MicroAgent, a compact multi-tool AI agent.", "microagent|agent"),
    ],
}


def _gen_no_tool_task(rng: random.Random, split: str, idx: int) -> AgentTask:
    bank = _NO_TOOL_BANK[split]
    prompt, answer, keywords = bank[idx % len(bank)]
    traj = (
        f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}"
        f"<|user|>{prompt}"
        f"<|think|>direct<|ans|>{answer}<|eos|>"
    )
    return AgentTask(
        task_id=f"{split}_direct_{idx}",
        category="no_tool",
        prompt=prompt,
        expected_answer=keywords,
        expected_tools=[],
        must_not_call_tools=True,
        gold_trajectory=traj,
    )


def generate_dataset(
    split: str = "train",
    counts: Optional[Dict[str, int]] = None,
    seed: Optional[int] = None,
) -> List[AgentTask]:
    """Generate a balanced, real-tool-grounded dataset for train, rft, or held-out eval."""
    default_seeds = {"train": 101, "rft": 202, "eval": 303}
    rng = random.Random(default_seeds[split] if seed is None else seed)

    if counts is None:
        if split == "train":
            counts = {
                "calc": 500,
                "python": 340,
                "files": 420,
                "memory": 440,
                "multi_chain": 500,
                "error_recovery": 280,
                "no_tool": 120,
            }
        elif split == "rft":
            counts = {
                "calc": 40,
                "python": 40,
                "files": 35,
                "memory": 35,
                "multi_chain": 45,
                "error_recovery": 25,
                "no_tool": 15,
            }
        else:  # held-out eval
            counts = {
                "calc": 14,
                "python": 14,
                "files": 12,
                "memory": 12,
                "multi_chain": 14,
                "error_recovery": 10,
                "no_tool": 6,
            }

    gens = {
        "calc": _gen_calc_task,
        "python": _gen_python_task,
        "files": _gen_files_task,
        "memory": _gen_memory_task,
        "multi_chain": _gen_multi_chain_task,
        "error_recovery": _gen_error_recovery_task,
        "no_tool": _gen_no_tool_task,
    }

    tasks: List[AgentTask] = []
    for cat, n in counts.items():
        gen_fn = gens[cat]
        for i in range(n):
            tasks.append(gen_fn(rng, split, i))

    rng.shuffle(tasks)
    return tasks
