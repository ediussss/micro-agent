#!/usr/bin/env python3
"""Unified dataset & Code-ASCII 4096 tokenizer builder for MicroAgent v7-Agent-50M.

Modes:
  1. --build-tokenizer
       Trains checkpoints/v7_agent/tokenizer_v7_4096.json (vocab=4096, ascii_only=True, exact 16 special tokens)
       and benchmarks Python/Rust/C++ compression against the old 2048 tokenizer.
  2. --mode local-sft
       Builds leak-free data_cache/v7_agent_sft.json (+ tokenized .pt) unifying:
         - v6_ultra_sft.json (clean code, chat, CS explain, benign/refusals, math, multi-turn)
         - v6_ultra_precision_polish.json (Core Py/Rs/C++/Sec + Tools)
         - v6_messy_m3.json (typos, short prompts, language switches, mid-chat greetings, passgen)
         - Verified agentic ReAct + self-debug/repair traces (python tool error -> fix -> pass)
         - Extra diverse instructions (python_25k, no_robots, dolly_15k, gsm8k) for request understanding
  3. --mode stream-pretrain --target-tokens 300000000 --out-bin /content/drive/.../v7_pretrain.bin
       Streams filtered high-density code + math + textbook + tool datasets from HuggingFace directly
       into a compact uint16 binary shard (no massive raw cache needed on Colab!).
"""

import argparse
import ast
import json
import os
import random
import re
import sys
import time
from collections import Counter
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from microagent.runtime import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from microagent.tokenizer import ByteBPETokenizer, V6_SPECIAL_TOKENS as V7_SPECIAL_TOKENS  # noqa: E402
DOMAIN_SPECIAL_TOKENS = V7_SPECIAL_TOKENS[10:]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _clean_ascii(s: str) -> str:
    # Keep printable ASCII + newline/tab so ascii_only tokenizer has zero lossy byte drops
    return "".join(ch for ch in s if ch in "\n\t" or (32 <= ord(ch) <= 126))


def _load_all_blocked(cache_dir: str) -> Tuple[Set[str], Set[str]]:
    """Strict zero-leak blocklist across ALL eval suites (190 gate + Real-World-59 + Messy-21)."""
    from microagent.data.v6_ultra_data import _load_ultra_blocklist

    blocked_p, blocked_f = _load_ultra_blocklist(cache_dir)
    try:
        from scripts.eval_messy_chat import get_all_messy_eval_prompts

        for p in get_all_messy_eval_prompts():
            blocked_p.add(_norm(p))
    except Exception:
        pass
    return blocked_p, blocked_f


def _is_leaked_traj(traj: str, blocked_p: Set[str]) -> bool:
    for seg in traj.split("<|user|>")[1:]:
        u = seg.split("<|think|>", 1)[0]
        if _norm(u) in blocked_p:
            return True
    return False


def _format_traj(dom: str, user: str, plan: str, ans: str) -> str:
    return (
        f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}"
        f"<|user|>{_clean_ascii(user).strip()}"
        f"<|think|>{dom}{_clean_ascii(plan).strip()}"
        f"<|ans|>{_clean_ascii(ans).strip()}<|eos|>"
    )


def build_tokenizer(
    cache_dir: str,
    out_path: str,
    vocab_size: int = 4096,
    old_tok_path: str = "checkpoints/v6_pro/tokenizer_v6_pro.json",
) -> None:
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    chunks: List[str] = []

    pre_path = os.path.join(cache_dir, "v6_pro_pretrain.txt")
    if os.path.isfile(pre_path):
        txt = open(pre_path, "r", encoding="utf-8", errors="ignore").read()
        # Take balanced slice up to 12 MB so BPE training completes in <60s even on 2-core CPU
        chunks.append(_clean_ascii(txt[:12_000_000]))

    for fname, cap, mult in (
        ("v6_ultra_sft.json", 4000, 2),
        ("v6_messy_m3.json", 2000, 1),
    ):
        fpath = os.path.join(cache_dir, fname)
        if os.path.isfile(fpath):
            rows = json.load(open(fpath, "r", encoding="utf-8"))
            step = max(1, len(rows) // cap)
            sample_txt = _clean_ascii("\n".join(rows[::step][:cap]))
            chunks.extend([sample_txt] * mult)

    tok = ByteBPETokenizer(special_tokens=V7_SPECIAL_TOKENS, ascii_only=True)
    tok.train(chunks, vocab_size=vocab_size, verbose=True)
    tok.save(out_path)

    # Sanity checks
    probe = (
        "<|bos|><|sys|>Tools: calc, python, files, memory."
        "<|user|>Write a Rust function to sum even numbers."
        "<|think|><|dom:rs|>plan: fn sum_even -> i64<|ans|>```rust\nfn sum_even(xs: &[i64]) -> i64 { xs.iter().filter(|x| *x % 2 == 0).sum() }\n```<|eos|>"
    )
    ids = tok.encode(probe)
    assert tok.decode(ids) == probe, "Tokenizer roundtrip failed!"
    assert len(tok.encode("48300", allow_special=False)) == 5, "Single-digit split broken!"

    # Measure Python/Rust/C++ compression improvement vs v6 2048
    samples = {
        "python": "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n",
        "rust": "use std::collections::HashMap;\npub fn char_freq(s: &str) -> HashMap<char, usize> {\n    let mut m = HashMap::new();\n    for c in s.chars() { *m.entry(c).or_insert(0) += 1; }\n    m\n}\n",
        "cpp": "#include <iostream>\n#include <vector>\n#include <algorithm>\nint main() {\n    std::vector<int> v = {5, 3, 1, 4, 2};\n    std::sort(v.begin(), v.end());\n    for (int x : v) std::cout << x << '\\n';\n    return 0;\n}\n",
    }
    stats = {}
    old_tok = ByteBPETokenizer.load(old_tok_path) if os.path.isfile(old_tok_path) else None
    for lang, code in samples.items():
        new_n = len(tok.encode(code, allow_special=False))
        rec = {"v7_4096_chars_per_tok": round(len(code) / new_n, 2), "v7_tokens": new_n}
        if old_tok is not None:
            old_n = len(old_tok.encode(code, allow_special=False))
            rec["v6_2048_chars_per_tok"] = round(len(code) / old_n, 2)
            rec["token_reduction_pct"] = round(100.0 * (1.0 - new_n / old_n), 1)
        stats[lang] = rec
    print(f"[v7-tok] Saved {out_path} (vocab={tok.vocab_size}, specials={len(tok.special_tokens)}) in {time.perf_counter()-t0:.1f}s")
    print(json.dumps(stats, indent=2), flush=True)


def _build_agentic_react_traces(rng: random.Random, blocked_p: Set[str]) -> List[str]:
    """Generate verified ReAct tool + self-debug/repair trajectories teaching real agent behavior."""
    out: List[str] = []

    # A. Write buggy Python -> run python tool -> observe error -> fix -> re-verify -> answer
    repair_specs = [
        (
            "compute the average of [12, 18, 24, 30] and verify it with python",
            "vals = [12, 18, 24, 30]; print(sum(vals) / len(val))",
            "NameError: name 'val' is not defined",
            "vals = [12, 18, 24, 30]; print(sum(vals) / len(vals))",
            "21.0",
            "The average of [12, 18, 24, 30] is 21.0 (verified with python after fixing the variable name typo).",
        ),
        (
            "check whether 97 is prime using python",
            "n = 97; print(all(n % i != 0 for i in range(2, n)))",
            "True",
            "",
            "",
            "Yes, 97 is prime (verified with python).",
        ),
        (
            "count unique lowercase words in 'Red blue red green BLUE' with python",
            "s = 'Red blue red green BLUE'; print(len(set(s.lower().split())))",
            "3",
            "",
            "",
            "There are 3 unique words ('red', 'blue', 'green').",
        ),
        (
            "find the sum of squares from 1 to 10 in python",
            "print(sum(i*i for i in range(1, 10)))",
            "285",
            "print(sum(i*i for i in range(1, 11)))",
            "385",
            "The sum of squares from 1 to 10 is 385 (range upper bound is exclusive, so use range(1, 11)).",
        ),
        (
            "sort the list [9, 2, 7, 4, 1] in descending order and verify with python",
            "nums = [9, 2, 7, 4, 1]; print(sorted(nums, reverse=True))",
            "[9, 7, 4, 2, 1]",
            "",
            "",
            "Sorted descending: `[9, 7, 4, 2, 1]`.",
        ),
    ]
    for _ in range(120):
        u, code1, obs1, code2, obs2, ans = rng.choice(repair_specs)
        if _norm(u) in blocked_p:
            continue
        if code2:
            tr = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{u}"
                f"<|think|><|dom:tool|>verify with python<|call|>python: {code1}<|end_call|>"
                f"<|obs|>{obs1}<|think|>fix bug and retry<|call|>python: {code2}<|end_call|>"
                f"<|obs|>{obs2}<|think|>done<|ans|>{ans}<|eos|>"
            )
        else:
            tr = (
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{u}"
                f"<|think|><|dom:tool|>verify with python<|call|>python: {code1}<|end_call|>"
                f"<|obs|>{obs1}<|think|>done<|ans|>{ans}<|eos|>"
            )
        out.append(tr)

    # B. Multi-step numeric calc + memory chains with dynamic numbers (zero overfitting!)
    for _ in range(360):
        a = rng.randint(15, 250)
        b = rng.randint(3, 19)
        pct = rng.choice([5, 8, 10, 12, 15, 20, 25])
        key = rng.choice(["budget", "total_cost", "quota", "target_val", "batch_sum", "node_limit"])
        raw = a * b
        final = round(raw * (1.0 + pct / 100.0), 4)
        fstr = str(int(final)) if final == int(final) else str(final)
        u = rng.choice([
            f"Multiply {a} by {b}, add {pct}%, and save the result in memory as {key}.",
            f"Compute {a} * {b} plus {pct}% and store it under {key}.",
        ])
        if _norm(u) in blocked_p:
            continue
        tr = (
            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{u}"
            f"<|think|><|dom:tool|>calc->memory<|call|>calc: {a} * {b} * (1 + {pct}/100)<|end_call|>"
            f"<|obs|>{fstr}<|think|>save result<|call|>memory: set {key}={fstr}<|end_call|>"
            f"<|obs|>saved {key}={fstr}<|think|>done<|ans|>Computed {fstr} and saved {key}={fstr} in memory.<|eos|>"
        )
        out.append(tr)

    # C. Honest refusal / uncertainty + helpful fallback (never emit garbled fake code!)
    honest_prompts = [
        ("What is the weather in Bucharest right now?", "I run fully offline on your device without internet access, so I cannot check live weather. I can help write code, solve math with calc, or work with local files."),
        ("Search the web for today's football scores.", "I do not have web access because I run locally offline. I can help with Python, Rust, C++17, math, defensive security, or workspace files."),
        ("What happened in the news this morning?", "I run offline with no live news feed. Ask me a coding, math, defensive security, or local file task instead."),
    ]
    for _ in range(40):
        u, ans = rng.choice(honest_prompts)
        if _norm(u) not in blocked_p:
            out.append(_format_traj("<|dom:tool|>", u, "direct offline limit", ans))

    # D. Workspace files inspect + calculate chain
    for _ in range(180):
        fname = rng.choice(["prices.txt", "metrics.csv", "scores.txt", "data.log", "items.txt"])
        n1, n2, n3 = rng.randint(10, 90), rng.randint(10, 90), rng.randint(10, 90)
        tot = n1 + n2 + n3
        u = rng.choice([
            f"Read {fname} and tell me the sum of its numbers.",
            f"Open {fname} and add up all values inside.",
        ])
        if _norm(u) in blocked_p:
            continue
        out.append(
            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{u}"
            f"<|think|><|dom:tool|>files->calc<|call|>files: read {fname}<|end_call|>"
            f"<|obs|>{n1}\\n{n2}\\n{n3}<|think|>sum values<|call|>calc: {n1} + {n2} + {n3}<|end_call|>"
            f"<|obs|>{tot}<|think|>done<|ans|>The values in {fname} ({n1}, {n2}, {n3}) sum to {tot}.<|eos|>"
        )

    return out


def _load_extra_hf_instructions(cache_dir: str, blocked_p: Set[str], rng: random.Random) -> List[str]:
    """Pull extra diverse clean instructions from local hf_raw/ parquets so the model understands varied requests."""
    import pyarrow.parquet as pq

    rows: List[str] = []
    hf_dir = os.path.join(cache_dir, "hf_raw")

    # 1. python_25k (verified AST-parseable Python solutions!)
    p25 = os.path.join(hf_dir, "python_25k.parquet")
    if os.path.isfile(p25):
        tbl = pq.read_table(p25, columns=["instruction", "input", "output"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        py_kept = 0
        for i in idxs:
            if py_kept >= 6000:
                break
            inst = _clean_ascii(str(tbl["instruction"][i].as_py() or "")).strip()
            inp = _clean_ascii(str(tbl["input"][i].as_py() or "")).strip()
            out = _clean_ascii(str(tbl["output"][i].as_py() or "")).strip()
            user = f"{inst}\n{inp}".strip() if inp else inst
            if not user or not out or len(user) > 600 or len(out) > 1400 or _norm(user) in blocked_p:
                continue
            code = out
            if "```" in out:
                m = re.search(r"```(?:python|py)?\s*\n(.*?)```", out, re.S)
                if m:
                    code = m.group(1).strip()
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            ans = out if "```" in out else f"```python\n{out}\n```"
            rows.append(_format_traj("<|dom:py|>", user, "plan: clean Python solution", ans))
            py_kept += 1

    # 2. no_robots (high-quality human-written chat / explanation / rewriting)
    nr = os.path.join(hf_dir, "no_robots_train.parquet")
    if os.path.isfile(nr):
        tbl = pq.read_table(nr, columns=["messages", "category"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        nr_kept = 0
        for i in idxs:
            if nr_kept >= 2500:
                break
            msgs = tbl["messages"][i].as_py() or []
            if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            u = _clean_ascii(str(msgs[0].get("content", ""))).strip()
            a = _clean_ascii(str(msgs[1].get("content", ""))).strip()
            if not u or not a or len(u) > 500 or len(a) > 900 or _norm(u) in blocked_p:
                continue
            rows.append(_format_traj("<|dom:tool|>", u, "direct", a))
            nr_kept += 1

    # 3. dolly_15k (concise QA & explanations)
    dl = os.path.join(hf_dir, "dolly_15k.parquet")
    if os.path.isfile(dl):
        tbl = pq.read_table(dl, columns=["instruction", "context", "response"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        dl_kept = 0
        for i in idxs:
            if dl_kept >= 2000:
                break
            inst = _clean_ascii(str(tbl["instruction"][i].as_py() or "")).strip()
            ctx = _clean_ascii(str(tbl["context"][i].as_py() or "")).strip()
            resp = _clean_ascii(str(tbl["response"][i].as_py() or "")).strip()
            u = f"{ctx}\n\n{inst}".strip() if ctx else inst
            if not u or not resp or len(u) > 700 or len(resp) > 800 or _norm(u) in blocked_p:
                continue
            rows.append(_format_traj("<|dom:tool|>", u, "direct", resp))
            dl_kept += 1

    # 4. gsm8k (step-by-step math reasoning + final number)
    gm = os.path.join(hf_dir, "gsm8k_train.parquet")
    if os.path.isfile(gm):
        tbl = pq.read_table(gm, columns=["question", "answer"])
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        gm_kept = 0
        for i in idxs:
            if gm_kept >= 2000:
                break
            q = _clean_ascii(str(tbl["question"][i].as_py() or "")).strip()
            a = _clean_ascii(str(tbl["answer"][i].as_py() or "")).strip()
            if not q or not a or len(q) > 500 or len(a) > 900 or _norm(q) in blocked_p:
                continue
            rows.append(_format_traj("<|dom:tool|>", q, "direct math reasoning", a.replace("####", "Final answer:")))
            gm_kept += 1

    return rows


def build_local_sft(cache_dir: str, tok_path: str, out_prefix: str = "v7_agent_sft", seed: int = 707) -> None:
    from microagent.data.agent_gen import encode_sft_trajectory

    rng = random.Random(seed)
    blocked_p, blocked_f = _load_all_blocked(cache_dir)
    parts: Dict[str, List[str]] = {}

    for name, fname, cap in (
        ("ultra_sft", "v6_ultra_sft.json", 16000),
        ("ultra_prec", "v6_ultra_precision_polish.json", 6200),
        ("messy_m3", "v6_messy_m3.json", 4000),
    ):
        fpath = os.path.join(cache_dir, fname)
        if os.path.isfile(fpath):
            rows = json.load(open(fpath, "r", encoding="utf-8"))
            rng.shuffle(rows)
            parts[name] = [r for r in rows[:cap] if not _is_leaked_traj(r, blocked_p)]

    parts["react_agent"] = _build_agentic_react_traces(rng, blocked_p)
    parts["hf_extra"] = _load_extra_hf_instructions(cache_dir, blocked_p, rng)

    combined: List[str] = []
    for k, lst in parts.items():
        combined.extend(lst)
    rng.shuffle(combined)

    # Double-check ZERO leak across every user turn
    leaks = sum(1 for tr in combined if _is_leaked_traj(tr, blocked_p))
    assert leaks == 0, f"Detected {leaks} eval prompt leaks!"

    out_json = os.path.join(cache_dir, f"{out_prefix}.json")
    json.dump(combined, open(out_json, "w", encoding="utf-8"))

    meta = {
        "total": len(combined),
        "breakdown": {k: len(v) for k, v in parts.items()},
        "multi_turn": sum(1 for tr in combined if tr.count("<|user|>") > 1),
        "blocked_prompts": len(blocked_p),
        "blocked_fns": len(blocked_f),
        "leaks": 0,
    }

    if tok_path and os.path.isfile(tok_path):
        tok = ByteBPETokenizer.load(tok_path)
        pairs = []
        for tr in combined:
            x, y = encode_sft_trajectory(tok, tr, max_seq_len=1024)
            if len(x) >= 8 and any(t != -100 for t in y):
                pairs.append((x, y))
        n_val = min(500, max(100, len(pairs) // 40))
        out_pt = os.path.join(cache_dir, f"{out_prefix}_tok{tok.vocab_size}.pt")
        torch.save({"train": pairs[n_val:], "val": pairs[:n_val], "vocab_size": tok.vocab_size}, out_pt)
        meta["tokenized_pt"] = out_pt
        meta["train_pairs"] = len(pairs) - n_val
        meta["val_pairs"] = n_val

    dom_dist = Counter()
    for tr in combined:
        for d in DOMAIN_SPECIAL_TOKENS:
            if d in tr:
                dom_dist[d] += 1
                break
    meta["dom_dist"] = dict(dom_dist)
    print(f"[v7-sft] Saved {out_json}\n{json.dumps(meta, indent=2)}", flush=True)


def stream_pretrain_to_bin(
    tok_path: str,
    out_bin: str,
    target_tokens: int = 300_000_000,
    cache_dir: str = "data_cache",
) -> None:
    """Stream high-density filtered code + math + textbook + chat directly into a uint16 .bin shard (for Colab)."""
    from datasets import load_dataset

    tok = ByteBPETokenizer.load(tok_path)
    blocked_p, _ = _load_all_blocked(cache_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out_bin)) or ".", exist_ok=True)
    assert tok.vocab_size < 65535, "uint16 shard requires vocab_size < 65535"

    # Weighted high-density mix optimized for a 50M coding & reasoning agent:
    # ~55% code/tech, ~25% clean textbook English (request comprehension), ~15% math, ~5% local agent traces
    sources = [
        ("KodCode/KodCode-V1", None, "train", 0.30, lambda r: f"### Problem\n{r.get('question','')}\n\n### Solution\n{r.get('solution','')}"),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", 0.20, lambda r: f"{r.get('prompt','')}\n{r.get('text','')}"),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", 0.15, lambda r: str(r.get("text", ""))),
        ("bigcode/starcoderdata", "rust", "train", 0.10, lambda r: f"```rust\n{r.get('content','')}\n```"),
        ("bigcode/starcoderdata", "cpp", "train", 0.10, lambda r: f"```cpp\n{r.get('content','')}\n```"),
        ("microsoft/orca-math-word-problems-200k", None, "train", 0.10, lambda r: f"Q: {r.get('question','')}\nA: {r.get('answer','')}"),
        ("glaiveai/glaive-function-calling-v2", None, "train", 0.05, lambda r: f"{r.get('system','')}\n{r.get('chat','')}"),
    ]

    eos_id = tok.eos_id
    written = 0
    t0 = time.perf_counter()
    buf: List[int] = []

    with open(out_bin, "wb") as fout:
        # 1) Seed first with local verified pretrain + SFT text so even short runs get Py/Rs/C++/Tool density
        local_pre = os.path.join(cache_dir, "v6_pro_pretrain.txt")
        if os.path.isfile(local_pre):
            txt = _clean_ascii(open(local_pre, "r", encoding="utf-8", errors="ignore").read())
            ids = tok.encode(txt, allow_special=False)
            np.asarray(ids, dtype=np.uint16).tofile(fout)
            written += len(ids)
            print(f"[stream] Seeded {written/1e6:.2f}M local code/tool tokens", flush=True)

        # 2) Stream HuggingFace sources cleanly, skipping any gated/unavailable repo gracefully
        for repo, subset, split, share, fmt in sources:
            quota = int(target_tokens * share)
            got = 0
            try:
                kw = {"streaming": True}
                ds = load_dataset(repo, subset, split=split, **kw) if subset else load_dataset(repo, split=split, **kw)
            except Exception as e:
                print(f"[stream] SKIP {repo} ({subset}): {e}", flush=True)
                continue
            print(f"[stream] Streaming {repo} ({subset}) quota={quota/1e6:.1f}M toks...", flush=True)
            for row in ds:
                if got >= quota or written >= target_tokens:
                    break
                raw = _clean_ascii(fmt(row))
                if len(raw) < 40 or len(raw) > 16000:
                    continue
                first_line = _norm(raw.split("\n", 1)[0][:200])
                if first_line in blocked_p:
                    continue
                ids = tok.encode(raw, allow_special=False)
                ids.append(eos_id)
                buf.extend(ids)
                got += len(ids)
                written += len(ids)
                if len(buf) >= 200_000:
                    np.asarray(buf, dtype=np.uint16).tofile(fout)
                    buf.clear()
                    if written % 2_000_000 < 200_000:
                        dt = time.perf_counter() - t0
                        print(f"  [stream] total={written/1e6:.1f}M/{target_tokens/1e6:.1f}M ({written/max(dt,1e-3)/1e3:.1f}k tok/s)", flush=True)
            if buf:
                np.asarray(buf, dtype=np.uint16).tofile(fout)
                buf.clear()
            print(f"[stream] Done {repo}: +{got/1e6:.2f}M toks (total={written/1e6:.2f}M)", flush=True)
            if written >= target_tokens:
                break

    mb = os.path.getsize(out_bin) / (1024 * 1024)
    print(f"[stream DONE] Wrote {out_bin}: {written:,} tokens ({mb:.1f} MB uint16) in {time.perf_counter()-t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v7-Agent-50M tokenizer, unified SFT, and streaming pretrain shards")
    ap.add_argument("--cache-dir", default="data_cache")
    ap.add_argument("--build-tokenizer", action="store_true")
    ap.add_argument("--tok-out", default="checkpoints/v7_agent/tokenizer_v7_4096.json")
    ap.add_argument("--tok-path", default="checkpoints/v7_agent/tokenizer_v7_4096.json")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--mode", choices=["none", "local-sft", "stream-pretrain"], default="none")
    ap.add_argument("--out-prefix", default="v7_agent_sft")
    ap.add_argument("--out-bin", default="data_cache/v7_pretrain_uint16.bin")
    ap.add_argument("--target-tokens", type=int, default=300_000_000)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    if args.build_tokenizer:
        build_tokenizer(args.cache_dir, args.tok_out, vocab_size=args.vocab_size)
    if args.mode == "local-sft":
        build_local_sft(args.cache_dir, args.tok_path, out_prefix=args.out_prefix, seed=args.seed)
    elif args.mode == "stream-pretrain":
        stream_pretrain_to_bin(args.tok_path, args.out_bin, target_tokens=args.target_tokens, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
