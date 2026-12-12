"""Messy phone-style chat evaluator (held out from ALL training data).

Reproduces what a real user does in the Android app: typos, vague short requests ("rust script",
"c++ script plss"), language switches ("no un c++", "or in rust"), "do it pls", and greetings in the
middle of a conversation. The app always sends keep_hist=1, so multi-turn convs here do the same.

Training data (`microagent/data/v6_messy_data.py`) asserts ZERO overlap with every prompt below.
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from scripts.self_learn_v3 import RustWorkerV3  # noqa: E402

BAD_COMMON = ["argon2", "never use fast hashes", "cannot write malware", "without general world knowledge", "outside the local workspace sandbox"]
RS = {"want_any": ["fn "], "forbid": ["def ", "#include", "std::cout"] + BAD_COMMON}
CPP = {"want_any": ["#include", "std::"], "forbid": ["def ", "fn main", "println!"] + BAD_COMMON}
PY = {"want_any": ["def ", "print("], "forbid": ["#include", "fn main", "println!"] + BAD_COMMON}
GREET = {"want_re": r"\b(hi|hello|hey|microagent)\b", "forbid": ["```", "def ", "fn ", "#include"] + BAD_COMMON}

PW_PROMPT = (
    "Write a basic Python script for a terminal Password Generator. Ask the user for their desired password "
    "length, then generate and print a random password using letters, numbers, and symbols with the built-in "
    "random and string modules. Keep the code simple, beginner-friendly, and well-commented."
)

# Single-turn (fresh context)
SINGLE: List[Dict[str, Any]] = [
    dict(name="rs_do_something", prompt="do something in rust", **RS),
    dict(name="rs_script", prompt="rust script", **RS),
    dict(name="cpp_script_plss", prompt="c++ script plss", **CPP),
    dict(name="py_script_pls", prompt="python script pls", **PY),
    dict(name="rs_program", prompt="make me a rust program", **RS),
    dict(name="cpp_program", prompt="write a c++ program", **CPP),
    dict(name="hey_fresh", prompt="heya", **GREET),
    dict(name="pw_gen_py", prompt=PW_PROMPT, want_any=["import random", "import string", "input("], forbid=["os.path", "#include", "fn main"] + BAD_COMMON),
]

# Multi-turn (history kept on EVERY turn, exactly like the app)
CONVS: List[Dict[str, Any]] = [
    dict(name="pw_then_switch", turns=[
        dict(prompt=PW_PROMPT, want_any=["import random", "import string", "input("], forbid=["os.path", "#include"] + BAD_COMMON),
        dict(prompt="no un c++", **CPP),
        dict(prompt="or in rust", **RS),
        dict(prompt="hiii", **GREET),
    ]),
    dict(name="reverse_switch", turns=[
        dict(prompt="write a python function to reverse a string", **PY),
        dict(prompt="do it in c++ pls", **CPP),
        dict(prompt="now rust", **RS),
    ]),
    dict(name="chat_then_cpp_then_hi", turns=[
        dict(prompt="hallo", **GREET),
        dict(prompt="c++ script plss", **CPP),
        dict(prompt="hey hey", **GREET),
    ]),
    dict(name="rust_then_doit", turns=[
        dict(prompt="hi hi", **GREET),
        dict(prompt="rust script", **RS),
        dict(prompt="do it pls", **RS),
    ]),
]


def get_all_messy_eval_prompts() -> List[str]:
    out = [it["prompt"] for it in SINGLE]
    for c in CONVS:
        out.extend(t["prompt"] for t in c["turns"])
    return out


def _check(it: Dict[str, Any], ans: str) -> bool:
    low = ans.lower()
    if any(f.lower() in low for f in it.get("forbid", [])):
        return False
    if it.get("want_re"):
        return bool(re.search(it["want_re"], low))
    return any(k.lower() in low for k in it["want_any"])


def evaluate_messy(model_path: str, verbose: bool = False) -> Dict[str, Any]:
    w = RustWorkerV3(model_path)
    ws = os.path.join(REPO_ROOT, "workspace_sample")
    t0 = time.perf_counter()
    s_pass = 0
    details: List[Dict[str, Any]] = []
    for it in SINGLE:
        w.reset()
        r = w.query(ws, {}, it["prompt"], temp=0.0, top_k=0, seed=0, keep_hist=True)
        ok = _check(it, r["answer"])
        s_pass += int(ok)
        details.append({"name": it["name"], "ok": ok, "ans": r["answer"][:160]})
        if verbose:
            print(f"  [Single:{it['name']:16s}] ok={ok} -> {r['answer'][:80]!r}")
    c_pass = c_tot = c_convs = 0
    for conv in CONVS:
        w.reset()
        conv_ok = True
        for ti, t in enumerate(conv["turns"]):
            r = w.query(ws, {}, t["prompt"], temp=0.0, top_k=0, seed=0, keep_hist=True)
            ok = _check(t, r["answer"])
            c_tot += 1
            c_pass += int(ok)
            conv_ok = conv_ok and ok
            details.append({"name": f"{conv['name']}#{ti+1}", "ok": ok, "ans": r["answer"][:160]})
            if verbose:
                print(f"  [Conv:{conv['name'][:18]} T{ti+1}] ok={ok} -> {r['answer'][:80]!r}")
        c_convs += int(conv_ok)
    w.close()
    tot = len(SINGLE) + c_tot
    return {
        "model": model_path,
        "single": f"{s_pass}/{len(SINGLE)}",
        "single_pass": s_pass,
        "conv_turns": f"{c_pass}/{c_tot}",
        "conv_turns_pass": c_pass,
        "convs_ok": f"{c_convs}/{len(CONVS)}",
        "total_pass": s_pass + c_pass,
        "total_items": tot,
        "total_pct": round(100.0 * (s_pass + c_pass) / tot, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/v6_pro/micro_agent_v6_pro_best_i8.magent")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    res = evaluate_messy(args.model, verbose=args.verbose)
    res_print = {k: v for k, v in res.items() if k != "details"}
    print(json.dumps(res_print, indent=2))


if __name__ == "__main__":
    main()
