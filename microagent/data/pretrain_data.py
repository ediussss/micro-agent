"""Fetches and prepares a compact, high-signal pretraining corpus (TinyStories + Python + Induction-Copy Warmup)."""

import inspect
import os
import random
import string
import urllib.request
from typing import List


TINYSTORIES_VALID_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
)


def fetch_tinystories_slice(cache_dir: str, max_bytes: int = 2_200_000) -> str:
    """Download a clean ~2.2 MB slice of TinyStoriesV2-GPT4-valid for fast CPU pretraining."""
    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, "tinystories_slice.txt")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 100_000:
        with open(out_path, "r", encoding="utf-8") as f:
            return f.read()

    print(f"[pretrain_data] Downloading {max_bytes / 1e6:.1f} MB slice of TinyStories...", flush=True)
    chunks: List[bytes] = []
    downloaded = 0
    try:
        req = urllib.request.Request(
            TINYSTORIES_VALID_URL, headers={"User-Agent": "micro-agent/1.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            while downloaded < max_bytes:
                buf = resp.read(min(65536, max_bytes - downloaded))
                if not buf:
                    break
                chunks.append(buf)
                downloaded += len(buf)
        raw = b"".join(chunks).decode("utf-8", errors="ignore")
        cutoff = raw.rfind("<|endoftext|>")
        if cutoff > 100_000:
            raw = raw[:cutoff]
        raw = raw.replace("<|endoftext|>", "\n\n").strip()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(raw)
        print(f"[pretrain_data] Saved {len(raw) / 1e6:.2f} MB to {out_path}", flush=True)
        return raw
    except Exception as exc:
        print(f"[pretrain_data] Warning: TinyStories fetch failed ({exc}); using fallback text.", flush=True)
        return _fallback_english_corpus()


def collect_clean_python_corpus(max_chars: int = 750_000) -> str:
    """Collect clean, readable Python standard library modules for code/syntax pretraining."""
    import bisect
    import collections
    import csv
    import dataclasses
    import datetime
    import difflib
    import fractions
    import functools
    import heapq
    import json
    import pathlib
    import statistics
    import string as string_mod
    import textwrap

    modules = [
        bisect,
        heapq,
        statistics,
        fractions,
        textwrap,
        csv,
        dataclasses,
        functools,
        collections,
        json,
        difflib,
        datetime,
        pathlib,
        string_mod,
    ]
    pieces: List[str] = []
    total = 0
    for mod in modules:
        try:
            src = inspect.getsource(mod)
        except Exception:
            continue
        if total + len(src) > max_chars:
            src = src[: max_chars - total]
        pieces.append(src)
        total += len(src)
        if total >= max_chars:
            break
    return "\n\n".join(pieces)


def generate_induction_copy_corpus(num_examples: int = 22000, seed: int = 77) -> str:
    """Generate high-entropy in-context copy, multi-subword recall, and multi-line KV extraction warmup sequences.

    Drives Canon-A/C local n-gram mixing, Attention Induction Heads, and Pointer-Copy Gate to lock onto
    100% verbatim copying across unseen compound words, alphanumeric tokens, 5-8 number lists, and multi-line files.
    """
    rng = random.Random(seed)
    syllables = [
        "ba", "ce", "di", "fo", "gu", "ha", "ji", "ko", "la", "me", "ni", "po",
        "ra", "se", "ti", "vu", "wa", "xo", "ya", "zo", "al", "en", "ir", "on",
        "um", "ar", "el", "in", "or", "us", "br", "cl", "dr", "fl", "gr", "pr",
        "st", "tr", "ch", "sh", "th", "qu", "ve", "ze", "ka", "lo", "mi", "nu",
        "day", "is", "ton", "ver", "ris", "tic", "log", "key", "val", "net",
    ]
    exts = [".txt", ".log", ".csv", ".cfg", ".md", ".dat"]

    def rand_word(min_syl: int = 2, max_syl: int = 4) -> str:
        w = "".join(rng.choice(syllables) for _ in range(rng.randint(min_syl, max_syl)))
        if rng.random() < 0.2:
            w += str(rng.randint(1, 99))
        return w

    def rand_ident() -> str:
        return f"{rand_word(1, 2)}_{rand_word(1, 2)}"

    def rand_num() -> str:
        if rng.random() < 0.25:
            return f"{rng.randint(1, 9999)}.{rng.randint(1, 99)}"
        return str(rng.randint(1, 999999))

    lines: List[str] = []
    modes = [
        "kv_extract", "num_copy", "file_list", "expr_copy",
        "word_copy", "list_copy", "multiline_kv", "noisy_values", "phrase_copy",
    ]
    for _ in range(num_examples):
        mode = rng.choice(modes)
        if mode == "kv_extract":
            pairs = [(rand_ident(), rand_word(2, 4) if rng.random() < 0.65 else rand_num()) for _ in range(rng.randint(2, 4))]
            target_k, target_v = rng.choice(pairs)
            blob = ", ".join(f"{k}={v}" for k, v in pairs)
            lines.append(f"Data: {blob} | lookup {target_k} -> {target_k}={target_v}")
        elif mode == "multiline_kv":
            fname = rand_word(2, 3) + rng.choice(exts)
            pairs = [(rand_word(1, 2), rand_word(2, 3) if rng.random() < 0.6 else rand_num()) for _ in range(rng.randint(3, 4))]
            body = " ; ".join(f"{k}: {v}" for k, v in pairs)
            lines.append(f"File {fname} contains: {body} => summary of {fname}: {body}.")
        elif mode == "noisy_values":
            fname = rand_word(2, 3) + rng.choice(exts)
            nums = [rng.randint(5, 99) for _ in range(rng.randint(5, 8))]
            meta1 = f"service: {rand_word(2, 2)}"
            meta2 = f"unit: {rand_word(1, 2)}"
            nums_s = ", ".join(str(x) for x in nums)
            lines.append(f"Read {fname}: {meta1} | values: {nums_s} | {meta2} -> extract {nums}")
        elif mode == "num_copy":
            a, b = rand_num(), rand_num()
            op = rng.choice(["*", "+", "-", "/"])
            lines.append(f"Copy numbers {a} and {b}: {a} {op} {b} => {a}, {b}")
        elif mode == "file_list":
            fnames = [rand_ident() + rng.choice(exts) for _ in range(rng.randint(3, 5))]
            joined = ", ".join(fnames)
            pick = rng.choice(fnames)
            val = rand_num()
            lines.append(f"Files: {joined} | open {pick}: {val} -> {joined} ({pick}={val})")
        elif mode == "expr_copy":
            w = rand_word(2, 4)
            n = rng.randint(2, 999)
            lines.append(f"Token '{w}' id={n} -> repeat '{w}' id={n}")
        elif mode == "list_copy":
            nums = [rng.randint(1, 99) for _ in range(rng.randint(5, 8))]
            nums_s = ", ".join(str(x) for x in nums)
            lines.append(f"Numbers {nums_s} -> list {nums} -> copy {nums}")
        elif mode == "phrase_copy":
            phrase = " ".join(rand_word(2, 3) for _ in range(rng.randint(3, 4)))
            lines.append(f"Phrase '{phrase}' -> exact '{phrase}'")
        else:
            k = rand_ident()
            v = rand_word(2, 4)
            lines.append(f"Remember {k} is {v} -> set {k}={v} -> saved {k}={v}")
    return "\n".join(lines)


def _fallback_english_corpus() -> str:
    lines = [
        "Once upon a time, a small clever robot organized notes in a tidy workshop.",
        "Every morning it checked the schedule, calculated totals, and wrote down key numbers.",
        "When a problem was too big to solve in its head, it used a calculator or wrote a short Python script.",
        "If a file was missing, it listed the folder first, found the right name, and read it carefully.",
    ]
    return "\n".join(lines * 400)


def load_pretrain_corpus(cache_dir: str, max_story_bytes: int = 2_200_000) -> str:
    """Return combined TinyStories + Python stdlib + Induction-Head Copy Warmup corpus."""
    stories = fetch_tinystories_slice(cache_dir, max_bytes=max_story_bytes)
    py_code = collect_clean_python_corpus(max_chars=750_000)
    copy_warmup = generate_induction_copy_corpus(num_examples=22000, seed=77)
    # Interleave rich copy/extraction warmup with TinyStories + Python stdlib
    half = len(copy_warmup) // 2
    return stories + "\n\n" + copy_warmup[:half] + "\n\n" + py_code + "\n\n" + copy_warmup[half:]
