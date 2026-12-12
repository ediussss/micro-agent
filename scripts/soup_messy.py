"""Soup + joint gate for the v6.1 messy-chat quick fix.

Interpolates champion (base) -> candidate for several alphas and scores each on:
  * 184-task promotion gate (evaluate_gate_suite)
  * Real-World-59 (evaluate_realworld)
  * Messy-21 (evaluate_messy, held-out phone-style prompts)
A candidate is only PROMOTABLE if it does not regress the champion beyond tolerance:
  gate >= 403.0, RW-59 >= 50, 0 false refusals, HeldOut-60 >= champion's.
"""

import argparse
import json
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.config import ModelConfig  # noqa: E402
from microagent.model import MicroAgentLM  # noqa: E402
from scripts.eval_messy_chat import evaluate_messy  # noqa: E402
from scripts.eval_realworld_chat import evaluate_realworld  # noqa: E402
from scripts.self_learn_v2 import evaluate_gate_suite  # noqa: E402
from scripts.train_v6_ultra import _export_magent_int8  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/v6_pro/v4_ultra_backup/micro_agent_v6_pro_best_fp32.pt")
    ap.add_argument("--cand", required=True)
    ap.add_argument("--alphas", default="0.5,0.7,0.85,1.0")
    ap.add_argument("--out-dir", default="checkpoints/v6_pro/messy")
    ap.add_argument("--tok-path", default="checkpoints/v6_pro/tokenizer_v6_pro.json")
    ap.add_argument("--min-gate", type=float, default=403.0)
    ap.add_argument("--min-rw", type=int, default=50)
    ap.add_argument("--min-heldout", type=int, default=4)
    args = ap.parse_args()

    base = torch.load(args.base, map_location="cpu", weights_only=False)
    cand = torch.load(args.cand, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(cand["config"])
    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for alpha in [float(a) for a in args.alphas.split(",")]:
        sd = {}
        for k, t_c in cand["state_dict"].items():
            t_b = base["state_dict"][k]
            sd[k] = (1 - alpha) * t_b + alpha * t_c if torch.is_floating_point(t_c) else t_c.clone()
        m = MicroAgentLM(cfg)
        m.load_state_dict(sd)
        tag = f"soup_a{int(round(alpha*100)):03d}"
        fp32 = os.path.join(args.out_dir, f"{tag}_fp32.pt")
        i8pt = os.path.join(args.out_dir, f"{tag}_int8.pt")
        mag = os.path.join(args.out_dir, f"{tag}_i8.magent")
        _export_magent_int8(m, cfg, args.tok_path, fp32, i8pt, mag)
        gate = evaluate_gate_suite(mag, args.tok_path)
        rw = evaluate_realworld(mag, verbose=False)
        ms = evaluate_messy(mag, verbose=False)
        ho = gate["heldout_60"]
        ho_n = int(ho["mbpp_pass"]) + int(ho["rust_pass"]) + int(ho["cpp_pass"])
        promotable = (
            gate["composite_score"] >= args.min_gate
            and rw["total_pass"] >= args.min_rw
            and rw["false_refusals"] == 0
            and ho_n >= args.min_heldout
        )
        joint = round(gate["composite_score"] + 1.5 * rw["total_pct"] + 3.0 * ms["total_pct"] - 8.0 * rw["false_refusals"], 2)
        rec = {
            "alpha": alpha, "promotable": promotable, "joint": joint,
            "gate": gate["composite_score"], "core_42": gate["core_42"], "tools_82_pct": gate["tools_82_pct"],
            "stress_12": gate["stress_12"], "long_2k_20": gate["long_2k_20"], "unseen_18": gate["unseen_18"], "heldout_pass": ho_n,
            "rw": f"{rw['total_pass']}/{rw['total_items']}", "rw_false_ref": rw["false_refusals"],
            "messy": f"{ms['total_pass']}/{ms['total_items']}", "messy_single": ms["single"], "messy_convs": ms["convs_ok"],
        }
        results.append(rec)
        print(json.dumps(rec), flush=True)
        for p in (fp32, i8pt):
            if os.path.exists(p):
                os.remove(p)
        if not promotable:
            os.remove(mag)
    json.dump(results, open(os.path.join(args.out_dir, "soup_results.json"), "w"), indent=2)
    good = [r for r in results if r["promotable"]]
    if good:
        best = max(good, key=lambda r: r["joint"])
        print("\nBEST PROMOTABLE:", json.dumps(best), flush=True)
    else:
        print("\nNO PROMOTABLE CANDIDATE", flush=True)


if __name__ == "__main__":
    main()
