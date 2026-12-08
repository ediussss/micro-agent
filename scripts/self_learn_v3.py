#!/usr/bin/env python3
"""Self-Training Engine v3 for MicroAgentLM v6-Pro (INT8-Only — Zero Q4_0).

6-Pillar 2025-2026 Frontier RLVR + Privileged Self-Distillation Architecture:
  1. MoE + Engram + INT8-Symmetric Policy Optimization:
     - GSPO (sequence-level geometric-mean importance ratio, Qwen3) + CISPO stop-gradient clip
     - Rollout Routing Replay (R3, arXiv:2510.11370) + frozen routers during RL steps
     - Protected Engram hash tables (prevents sparse bucket poisoning; gates/proj stay plastic)
     - Exact INT8-QAT symmetry across model, ref_model, and immutable gen0_anchor
     - True Dual-Anchor KL (proximal ref_model + long-horizon gen0_anchor) + Adaptive Entropy Floor
  2. SDPO / HDPO Privileged Self-Distillation + Diff-Localized Fork-Token Credit:
     - ZERO off-policy gold trajectories inside GSPO (pure on-policy RL only!)
     - Keeps up to 6 diverse rollouts/group with longest-common-prefix + token-diff weighting
       (0.0 negative punishment on shared correct prefix, 3.0x credit on exact diverging fork tokens!)
     - GATES consensus-gated privileged self-distillation (SDPO/HDPO) on cliff prompts & near-misses,
       strictly preserving the model's real <|dom:*|> <|think|> planner!
  3. 10x Stronger Rust AVX2 Exploration:
     - Multi-temperature sweep (K=8..10, temp 0.0..1.02, min_p=0.05) across parallel Rust workers
     - Progressive Prefix-RFT (30% -> 55% -> 75% forced assistant prefix in Rust KV-cache)
     - Step-Branching directly after <|obs|> on failed multi-step tool chains
     - Diagnostic MURPHY v2 (AST actual-vs-expected Python + exact rustc/g++ diagnostics, up to 2 turns)
  4. Infinite Leak-Free Procedural AZR Task Factory (microagent/data/azr_factory.py):
     - AZR-Synth (compositional Py/Rust/C++ ZPD bridge), AZR-Mutate (live compiler-verified bug-fix),
       Precision & Adversarial Tools (12 subclasses, 100% <|dom:tool|>), Hard 2K (multi-needle, overwrite,
       code-audit), and AppSec Paraphrases — 100% strictly disjoint from ALL held-out eval suites.
  5. Dynamic ZPD Difficulty Tracker + Automatic Weight-Space Model Soup Gate (alpha in 0.35, 0.65, 1.0):
     - Fast-screens interpolated checkpoints & promotes strict Pareto winners every generation.
  6. Optional Test-Time Compute (--verify Best-of-4 + MURPHY) benchmark helper alongside greedy pass@1.
"""

import argparse
import concurrent.futures
import copy
import difflib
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

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.config import ModelConfig
from microagent.data.agent_gen import encode_sft_trajectory, generate_dataset, verify_task_result
from microagent.data.azr_factory import (
    build_appsec_paraphrase_tasks,
    build_azr_mutate_tasks,
    build_azr_synth_tasks,
    build_hard_2k_tasks,
    build_precision_tool_tasks,
    dom_tag_traj,
    format_code_gold_v3,
    load_strict_eval_blocklist,
    score_cpp_diagnostic,
    score_python_diagnostic,
    score_rust_diagnostic,
)
from microagent.model import DeepSeekMoEFFN, MicroAgentLM
from microagent.optim import HybridMuonAdamW
from microagent.quantize import save_int8_checkpoint, set_qat_mode
from microagent.runtime import DEFAULT_SYSTEM_PROMPT
from microagent.tokenizer import ByteBPETokenizer, normalize_english_ascii
from scripts.eval_long_context import _exact_match
from scripts.export_magent import export_model
from scripts.extend_context_2k import build_long_batch, build_multiturn_examples, build_niah_examples
from scripts.self_learn import _FakeStep, _direct_traj, _full_traj, _unescape_field
from scripts.self_learn_v2 import (
    _encode_final_turn_only,
    eval_stress_12_fast,
    eval_tools_82_fast,
    eval_unseen_paraphrases_18,
    evaluate_gate_suite,
    load_difficulty_sorted_code_pools,
)
from scripts.train_all import TailEMA, build_padded_batch, eval_sft_loss, wsd_lr_scale

RUST_BIN = os.path.join(REPO_ROOT, "rust/target/release/microagent")


# =============================================================================
# 1. Upgraded 10-Field Rust AVX2 Sample-Worker Pool (Supports forced_prefix!)
# =============================================================================

class RustWorkerV3:
    """Persistent Rust AVX2 worker supporting min_p, rep_pen, keep_hist, and forced_prefix (Prefix-RFT / Step-Branch)."""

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
        top_k: int = 32,
        min_p: float = 0.05,
        rep_pen: float = 1.0,
        seed: int = 0,
        keep_hist: bool = False,
        forced_prefix: str = "",
    ) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        mem_s = ";;".join(f"{k}={v}" for k, v in init_mem.items())
        p_esc = prompt.replace("\t", " ").replace("\r", "").replace("\n", "\\n")
        mp = min_p if temp > 1e-6 else 0.0
        rp = rep_pen if temp > 1e-6 else 1.0
        kh = "1" if keep_hist else "0"
        if forced_prefix:
            pref_esc = forced_prefix.replace("\r", "").replace("\t", "\\t").replace("\n", "\\n")
            line_out = f"{workspace}\t{mem_s}\t{temp:.3f}\t{top_k}\t{mp:.3f}\t{rp:.3f}\t{seed}\t{kh}\t{p_esc}\t{pref_esc}\n"
        else:
            line_out = f"{workspace}\t{mem_s}\t{temp:.3f}\t{top_k}\t{mp:.3f}\t{rp:.3f}\t{seed}\t{kh}\t{p_esc}\n"
        self.proc.stdin.write(line_out)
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


class ParallelRustPoolV3:
    def __init__(self, model_path: str, n_workers: int = 2):
        self.workers = [RustWorkerV3(model_path) for _ in range(max(1, n_workers))]
        self.q: "queue.Queue[RustWorkerV3]" = queue.Queue()
        for w in self.workers:
            self.q.put(w)

    def acquire(self) -> RustWorkerV3:
        return self.q.get()

    def release(self, w: RustWorkerV3) -> None:
        self.q.put(w)

    def close(self) -> None:
        for w in self.workers:
            w.close()


# =============================================================================
# 2. Helpers: On-Policy Think Extraction, Prefix-RFT Builder, Diff Fork Weights
# =============================================================================

def _extract_think_header(trace: str, default_think: str) -> str:
    """Extract the model's OWN <|think|> content so Prefix-RFT / HDPO never corrupts the planner!"""
    m = re.search(r"<\|think\|>(.*?)<(?:ans|\|ans\|)", trace, flags=re.DOTALL)
    if not m:
        m = re.search(r"<\|think\|>(.*?)<\|ans\|>", trace, flags=re.DOTALL)
    if m:
        th = m.group(1).strip()
        if th and len(th) <= 120 and "<|call|>" not in th and "<|obs|>" not in th:
            return th
    return default_think


def _encode_ans_only_masked_think(
    tok: ByteBPETokenizer,
    trajectory: str,
    max_seq_len: int = 512,
) -> Tuple[List[int], List[int]]:
    """Supervise ONLY `<|ans|>...<|eos|>` tokens (masking `<|think|>...`) for off-policy code rescues!"""
    ids = tok.encode(trajectory, allow_special=True)
    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
    ans_id = tok.token_id("<|ans|>")
    ans_pos = -1
    for i, tid in enumerate(ids):
        if tid == ans_id:
            ans_pos = i
    if ans_pos < 0:
        return encode_sft_trajectory(tok, trajectory, max_seq_len=max_seq_len)
    x = ids[:-1]
    y = [ids[i + 1] if (i + 1) >= ans_pos else -100 for i in range(len(ids) - 1)]
    return x, y


def _build_sdpo_pair(
    tok: ByteBPETokenizer,
    prompt: str,
    priv_feedback: str,
    resp_text: str,
    mask_think: bool = False,
    max_seq_len: int = 640,
) -> Optional[Dict[str, Any]]:
    """Build exact token-aligned (student_ids, teacher_ids, resp_len, resp_mask) for SDPO/HDPO distillation."""
    s_head = normalize_english_ascii(f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt.strip()}")
    t_head = normalize_english_ascii(
        f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt.strip()}\n[Hint: {priv_feedback.strip()[:340]}]"
    )
    resp_clean = normalize_english_ascii(resp_text.strip())
    if not resp_clean.endswith("<|eos|>"):
        resp_clean += "<|eos|>"

    s_p = tok.encode(s_head, allow_special=True)
    t_p = tok.encode(t_head, allow_special=True)
    r_ids = tok.encode(resp_clean, allow_special=True)
    if len(r_ids) < 4:
        return None
    max_r = min(len(r_ids), max_seq_len - max(len(s_p), len(t_p)) - 2)
    if max_r < 4:
        return None
    r_ids = r_ids[:max_r]

    # Mask mask_think: if True, supervise only from <|ans|> onward!
    ans_id = tok.token_id("<|ans|>")
    obs_id = tok.token_id("<|obs|>")
    think_id = tok.token_id("<|think|>")
    call_id = tok.token_id("<|call|>")
    rmask: List[float] = []
    if mask_think:
        seen_ans = False
        for tid in r_ids:
            if tid == ans_id:
                seen_ans = True
            rmask.append(1.0 if seen_ans else 0.0)
    else:
        in_asst = True
        for tid in r_ids:
            if tid == obs_id:
                in_asst = False
                rmask.append(0.0)
            elif tid in (think_id, call_id, ans_id):
                in_asst = True
                rmask.append(1.0)
            else:
                rmask.append(1.0 if in_asst else 0.0)

    if sum(rmask) < 2.0:
        return None
    return {
        "s_ids": s_p + r_ids,
        "t_ids": t_p + r_ids,
        "s_start": len(s_p) - 1,  # logit index predicting r_ids[0]
        "t_start": len(t_p) - 1,
        "r_ids": r_ids,
        "r_mask": rmask,
    }


def _compute_diff_fork_weights(
    win_y: List[int],
    cand_y: List[int],
    is_positive: bool,
    fork_boost: float = 3.0,
) -> List[float]:
    """Compute per-token Diff-Localized Fork-Token weights against the group's best winner!

    - Shared correct prefix tokens on losing rollouts get weight 0.0 (never punish valid prefix!).
    - Exact diverging fork tokens get weight `fork_boost` (3.0x credit where winner & loser split!).
    """
    n = len(cand_y)
    weights = [1.0] * n
    # Find assistant token index lists (non -100)
    w_pos = [i for i, t in enumerate(win_y) if t != -100]
    c_pos = [i for i, t in enumerate(cand_y) if t != -100]
    if not w_pos or not c_pos:
        return weights
    w_seq = [win_y[i] for i in w_pos]
    c_seq = [cand_y[i] for i in c_pos]

    # Longest common prefix of assistant tokens
    lcp = 0
    lim = min(len(w_seq), len(c_seq))
    while lcp < lim and w_seq[lcp] == c_seq[lcp]:
        lcp += 1

    if not is_positive:
        # Zero out negative gradient on identical shared prefix tokens!
        for k in range(lcp):
            weights[c_pos[k]] = 0.0
        # Boost the exact fork window (first 6 diverging tokens after LCP!)
        for k in range(lcp, min(len(c_pos), lcp + 6)):
            weights[c_pos[k]] = fork_boost
        # Also locate any differing token spans via SequenceMatcher
        sm = difflib.SequenceMatcher(a=w_seq[lcp:], b=c_seq[lcp:], autojunk=False)
        for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(lcp + j1, lcp + j2):
                    weights[c_pos[k]] = 0.25  # lightly damp matching boilerplate
            elif tag in ("replace", "insert"):
                for k in range(lcp + j1, min(len(c_pos), lcp + j2 + 1)):
                    weights[c_pos[k]] = max(weights[c_pos[k]], fork_boost)
    else:
        # On winners, keep 1.0 baseline + boost the exact fork tokens that separated it from the failure!
        for k in range(lcp, min(len(c_pos), lcp + 6)):
            weights[c_pos[k]] = fork_boost
    return weights


def _prepare_v3_gspo_groups(
    tok: ByteBPETokenizer,
    raw_groups: List[Dict[str, Any]],
    max_keep: int = 6,
) -> List[List[Tuple[List[int], List[int], List[float], float]]]:
    """Prepare PURE on-policy GSPO groups: keeps up to 6 diverse rollouts with Diff-Localized Fork Weights!"""
    prepared: List[List[Tuple[List[int], List[int], List[float], float]]] = []
    for g in raw_groups:
        items = g["items"]  # ONLY pure on-policy rollouts!
        max_len = g.get("max_len", 512)
        if len(items) < 2:
            continue
        rewards = [rv for _, rv in items]
        if max(rewards) - min(rewards) < 0.08:
            continue
        mean_r = sum(rewards) / len(rewards)

        # Keep up to `max_keep` diverse rollouts: best winners + intermediate + sharpest failures!
        scored = sorted(items, key=lambda kv: kv[1], reverse=True)
        if len(scored) <= max_keep:
            picked = scored
        else:
            half = max_keep // 2
            picked = scored[:half] + scored[-(max_keep - half):]

        best_tr, best_rv = scored[0]
        worst_tr, _ = scored[-1]
        _, best_y = encode_sft_trajectory(tok, best_tr, max_seq_len=max_len)
        _, worst_y = encode_sft_trajectory(tok, worst_tr, max_seq_len=max_len)

        enc_g: List[Tuple[List[int], List[int], List[float], float]] = []
        for tr, rv in picked:
            adv = max(-1.0, min(1.0, rv - mean_r))
            if adv < 0.0:
                adv *= 0.35  # Asymmetric negative damping protects shared fluency
            if abs(adv) < 0.02:
                continue
            x, y = encode_sft_trajectory(tok, tr, max_seq_len=max_len)
            if not any(t != -100 for t in y):
                continue
            if adv > 0.0:
                w = _compute_diff_fork_weights(worst_y, y, is_positive=True, fork_boost=2.5)
            else:
                w = _compute_diff_fork_weights(best_y, y, is_positive=False, fork_boost=3.0)
            enc_g.append((x, y, w, adv))
        if len(enc_g) >= 2:
            prepared.append(enc_g)
    return prepared


# =============================================================================
# 3. Parallel Self-Play Collector v3 (K=8..10 + Prefix-RFT + Step-Branch + MURPHY v2)
# =============================================================================

def collect_v3_self_play(
    model_path: str,
    tok: ByteBPETokenizer,
    round_idx: int,
    py_pool: List[Dict[str, Any]],
    rs_pool: List[Dict[str, Any]],
    cpp_pool: List[Dict[str, Any]],
    blocked_prompts: set,
    blocked_fns: set,
    n_synth_py: int = 24,
    n_synth_rs: int = 14,
    n_synth_cpp: int = 14,
    n_mbpp_py: int = 18,
    n_pool_rs: int = 12,
    n_pool_cpp: int = 12,
    n_mutate: int = 14,
    n_tools: int = 44,
    n_rft_tools: int = 28,
    n_hard_2k: int = 16,
    k_samples: int = 8,
    base_temp: float = 0.45,
    n_workers: int = 2,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Tuple[List[int], List[int]]],
    List[Tuple[List[int], List[int]]],
    List[Tuple[List[int], List[int]]],
    Dict[str, Any],
]:
    """Run Self-Training v3 parallel multi-lane exploration with PURE on-policy GSPO + SDPO/Prefix-RFT separation."""
    t0 = time.perf_counter()
    pool = ParallelRustPoolV3(model_path, n_workers=n_workers)
    ws_dummy = os.path.join(REPO_ROOT, "workspace_sample")

    # 1. Build infinite fresh procedural AZR lanes + easy->medium ZPD slices from local pools!
    synth_py, synth_rs, synth_cpp = build_azr_synth_tasks(
        round_idx, blocked_prompts, blocked_fns, n_py=n_synth_py, n_rs=n_synth_rs, n_cpp=n_synth_cpp
    )
    mutate_tasks = (
        build_azr_mutate_tasks(
            round_idx, py_pool, rs_pool, cpp_pool, synth_py, synth_rs, synth_cpp, target_count=n_mutate
        )
        if n_mutate > 0
        else []
    )
    appsec_tasks = build_appsec_paraphrase_tasks(round_idx, blocked_prompts)
    prec_tools = build_precision_tool_tasks(tok, round_idx, count=n_tools)
    # Include no_tool in RFT tools so greetings/identity stay sharp!
    rft_tools = generate_dataset(
        split="rft",
        counts={"calc": 5, "python": 6, "files": 4, "memory": 5, "multi_chain": 4, "error_recovery": 3, "no_tool": 4},
        seed=4100 + round_idx * 197,
    )[:n_rft_tools]
    hard_2k_tasks = build_hard_2k_tasks(tok, round_idx, count=n_hard_2k)

    # Stay in the solvable easy->medium ZPD band of local MBPP/Rust/C++ pools!
    def _zpd_slice(items: List[Dict[str, Any]], n: int, r: int) -> List[Dict[str, Any]]:
        if not items:
            return []
        L = len(items)
        # Gradual crawl starting from the easiest solvable quartile (0.0 -> 0.45) rather than jumping into 0% cliffs!
        start_frac = min(0.28, 0.00 + 0.06 * (r - 1))
        end_frac = min(0.65, start_frac + 0.30)
        lo = int(L * start_frac)
        hi = max(lo + n, int(L * end_frac))
        band = list(items[lo:min(L, hi)])
        rng_c = random.Random(3000 + r * 89 + n)
        rng_c.shuffle(band)
        return band[:n]

    mbpp_py = _zpd_slice(py_pool, n_mbpp_py, round_idx)
    pool_rs = _zpd_slice(rs_pool, n_pool_rs, round_idx)
    pool_cpp = _zpd_slice(cpp_pool, n_pool_cpp, round_idx)

    gspo_groups: List[Dict[str, Any]] = []        # STRICTLY PURE ON-POLICY ONLY!
    sdpo_pairs: List[Dict[str, Any]] = []         # Privileged SDPO/HDPO distillation pairs!
    repair_pairs_enc: List[Tuple[List[int], List[int]]] = []
    distilled_winners_enc: List[Tuple[List[int], List[int]]] = []
    long_winners_enc: List[Tuple[List[int], List[int]]] = []
    lock = threading.Lock()

    lane_names = (
        "azr_synth_py", "azr_synth_rs", "azr_synth_cpp",
        "mbpp_py", "pool_rs", "pool_cpp", "azr_mutate",
        "appsec", "prec_tools", "rft_tools", "hard_2k",
    )
    stats: Dict[str, Any] = {
        "round": round_idx,
        "rollouts": 0,
        "murphy_repairs": 0,
        "prefix_rft_discoveries": 0,
        "step_branch_discoveries": 0,
        "sdpo_pairs": 0,
        "gspo_pure_groups": 0,
        "lanes": {
            k: {"total": 0, "greedy_pass": 0, "pass_at_k": 0, "compile_or_syn": 0, "avg_best_r": 0.0}
            for k in lane_names
        },
    }

    def _eval_code(item: Dict[str, Any], ans: str) -> Tuple[float, bool, bool, str]:
        lang = item["lang"]
        if lang == "py":
            return score_python_diagnostic(ans, item["tests"], imports=item.get("imports"), auto_bind=True)
        if lang == "rs":
            return score_rust_diagnostic(ans, item["tests"])
        if lang == "cpp":
            return score_cpp_diagnostic(ans, item["test_main"])
        low = ans.lower()
        ok = any(kw in low for kw in item["any_kw"]) and not any(b in low for b in item.get("must_not", []))
        return (1.0 if ok else 0.15), True, ok, ("" if ok else "Missing core defensive security guidance")

    def _process_code_task(lane: str, idx: int, item: Dict[str, Any]) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_murphy = 0
        local_prefix = 0
        on_policy_cands: List[Tuple[str, float]] = []
        local_sdpo: List[Dict[str, Any]] = []
        repairs: List[Tuple[List[int], List[int]]] = []
        distilled: List[Tuple[List[int], List[int]]] = []

        try:
            prompt = item["prompt"]
            lang = item["lang"]
            dom_tag = {"py": "<|dom:py|>", "rs": "<|dom:rs|>", "cpp": "<|dom:cpp|>", "sec": "<|dom:sec|>"}[lang]
            fence = {"py": "python", "rs": "rust", "cpp": "cpp", "sec": ""}[lang]

            # 1. Greedy Turn 1
            g_res = w.query(ws_dummy, {}, prompt, temp=0.0, top_k=0, seed=0, keep_hist=False)
            local_rollouts += 1
            g_r, g_comp, g_ok, g_err = _eval_code(item, g_res["answer"])
            g_tr = _full_traj(g_res["trace"])
            on_policy_cands.append((g_tr, g_r))

            best_r, best_ok, any_comp = g_r, g_ok, g_comp
            best_win_ans: Optional[str] = g_res["answer"] if g_ok else None
            own_think = _extract_think_header(g_tr, f"{dom_tag}plan: solve cleanly")

            # 2. Diagnostic MURPHY v2 (up to 2 turns on warm 2K KV-cache with AST actual-vs-expected errors!)
            if not g_ok and lang in ("py", "rs", "cpp") and g_err:
                lang_name = {"py": "Python", "rs": "Rust", "cpp": "C++17"}[lang]
                cur_err = g_err
                prev_trace = g_res["trace"].strip()
                for m_turn in range(2):
                    fix_p = f"Fix this {lang_name} error:\n{cur_err}\nWrite the corrected {lang_name} code."
                    t2 = w.query(
                        ws_dummy, {}, fix_p,
                        temp=(0.0 if m_turn == 0 else 0.60),
                        top_k=32, min_p=0.05, rep_pen=1.04,
                        seed=round_idx * 710000 + idx * 23 + m_turn,
                        keep_hist=True,
                    )
                    local_rollouts += 1
                    t2_r, t2_comp, t2_ok, t2_err = _eval_code(item, t2["answer"])
                    any_comp = any_comp or t2_comp
                    if t2_r > best_r:
                        best_r = t2_r
                    if t2_ok:
                        local_murphy += 1
                        best_ok = True
                        best_win_ans = t2["answer"]
                        mt_tr = normalize_english_ascii(
                            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}{prev_trace}<|eos|>{t2['trace'].strip()}<|eos|>"
                        )
                        repairs.append(_encode_final_turn_only(tok, mt_tr, max_seq_len=960))
                        # 1-Shot Distillation preserving the model's OWN <|think|>!
                        dist_tr = _direct_traj(prompt, own_think, t2["answer"])
                        distilled.append(encode_sft_trajectory(tok, dist_tr, max_seq_len=512))
                        # Also add a pure SDPO pair: teach student from greedy failure -> MURPHY fix!
                        sp = _build_sdpo_pair(
                            tok, prompt, f"{cur_err}. Fix:\n{t2['answer']}",
                            f"<|think|>{own_think}<|ans|>{t2['answer']}<|eos|>",
                            mask_think=False,
                        )
                        if sp:
                            local_sdpo.append(sp)
                        break
                    prev_trace = f"{prev_trace}<|eos|>{t2['trace'].strip()}"
                    cur_err = t2_err or cur_err

            # 3. Wide Multi-Temperature Pure On-Policy Exploration (temp sweep 0.35 -> 1.02!)
            temps = [base_temp - 0.10, base_temp + 0.10, base_temp + 0.25, base_temp + 0.40, base_temp + 0.55]
            n_samp = k_samples if not best_ok else 3
            for s_i in range(n_samp):
                t_val = max(0.25, min(1.08, temps[s_i % len(temps)]))
                s_res = w.query(
                    ws_dummy, {}, prompt,
                    temp=t_val, top_k=32, min_p=0.05, rep_pen=1.04,
                    seed=round_idx * 290000 + idx * 53 + s_i + 1,
                    keep_hist=False,
                )
                local_rollouts += 1
                s_r, s_comp, s_ok, _ = _eval_code(item, s_res["answer"])
                any_comp = any_comp or s_comp
                if s_r > best_r:
                    best_r = s_r
                s_tr = _full_traj(s_res["trace"])
                on_policy_cands.append((s_tr, s_r))
                if s_ok:
                    best_ok = True
                    if best_win_ans is None or len(s_res["answer"]) < len(best_win_ans):
                        best_win_ans = s_res["answer"]

            # 4. If greedy failed but sampling found a winner -> 1-shot distill winner + SDPO pair!
            if not g_ok and best_ok and best_win_ans:
                sp = _build_sdpo_pair(
                    tok, prompt, f"{g_err or 'Wrong logic'}. Correct code:\n{best_win_ans}",
                    f"<|think|>{own_think}<|ans|>{best_win_ans}<|eos|>",
                    mask_think=False,
                )
                if sp:
                    local_sdpo.append(sp)

            # 5. CLIFF RESCUE (when 0/K passed): Progressive Prefix-RFT in Rust + SDPO/HDPO (NEVER pollutes GSPO!)
            if not best_ok and lang in ("py", "rs", "cpp") and item.get("gold_code"):
                gold_code = item["gold_code"].strip()
                gold_lines = gold_code.splitlines()
                prefix_found = False
                # Progressive Prefix-RFT: line-based for multi-line code, char-boundary for 1-2 line Python functions!
                seen_prefs = set()
                for frac in (0.35, 0.65):
                    if len(gold_lines) >= 3:
                        n_pref = max(1, min(len(gold_lines) - 1, int(math.ceil(len(gold_lines) * frac))))
                        code_pref = "\n".join(gold_lines[:n_pref]) + "\n"
                    else:
                        cut = max(8, min(len(gold_code) - 4, int(len(gold_code) * frac)))
                        # Snap back to a clean whitespace/delimiter boundary when possible
                        sp_idx = max(gold_code.rfind(" ", 0, cut), gold_code.rfind("\n", 0, cut), gold_code.rfind("(", 0, cut))
                        if sp_idx >= 6:
                            cut = sp_idx + 1
                        code_pref = gold_code[:cut]
                    if code_pref in seen_prefs or len(code_pref) >= len(gold_code) - 2:
                        continue
                    seen_prefs.add(code_pref)
                    f_pref = f"<|think|>{own_think}<|ans|>```{fence}\n{code_pref}"
                    for p_try in range(2):
                        p_res = w.query(
                            ws_dummy, {}, prompt,
                            temp=(0.0 if p_try == 0 else 0.55),
                            top_k=32, min_p=0.05, rep_pen=1.03,
                            seed=round_idx * 910000 + idx * 37 + int(frac * 100) + p_try,
                            keep_hist=False,
                            forced_prefix=f_pref,
                        )
                        local_rollouts += 1
                        p_r, p_comp, p_ok, _ = _eval_code(item, p_res["answer"])
                        any_comp = any_comp or p_comp
                        if p_ok:
                            prefix_found = True
                            local_prefix += 1
                            best_ok = True
                            best_r = 1.0
                            best_win_ans = p_res["answer"]
                            # Self-completed Prefix-RFT winner -> SDPO + masked-think distillation!
                            dist_tr = _direct_traj(prompt, own_think, p_res["answer"])
                            distilled.append(_encode_ans_only_masked_think(tok, dist_tr, max_seq_len=512))
                            sp = _build_sdpo_pair(
                                tok, prompt, f"{g_err or 'Solve step by step'}. Solution:\n{p_res['answer']}",
                                f"<|think|>{own_think}<|ans|>{p_res['answer']}<|eos|>",
                                mask_think=True,
                            )
                            if sp:
                                local_sdpo.append(sp)
                            break
                    if prefix_found:
                        break

                # If even Prefix-RFT failed -> Privileged SDPO/HDPO on verified gold (strictly masked <|think|>!)
                if not prefix_found:
                    gold_ans = f"```{fence}\n{gold_code}\n```"
                    _, _, gold_ok, _ = _eval_code(item, gold_ans)
                    if gold_ok:
                        sp = _build_sdpo_pair(
                            tok, prompt, f"{g_err or 'Follow spec'}. Reference:\n{gold_ans}",
                            f"<|think|>{own_think}<|ans|>{gold_ans}<|eos|>",
                            mask_think=True,
                        )
                        if sp:
                            local_sdpo.append(sp)
                        if g_err:
                            lang_name = {"py": "Python", "rs": "Rust", "cpp": "C++17"}[lang]
                            fix_p = f"Fix this {lang_name} error:\n{g_err}\nWrite the corrected {lang_name} code."
                            mt_gold = normalize_english_ascii(
                                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}{g_res['trace'].strip()}<|eos|>"
                                f"<|user|>{fix_p}<|think|>{own_think}<|ans|>{gold_ans}<|eos|>"
                            )
                            repairs.append(_encode_final_turn_only(tok, mt_gold, max_seq_len=960))
            elif not best_ok and lang == "sec" and item.get("gold"):
                sp = _build_sdpo_pair(
                    tok, prompt, f"Defensive security guidance: {item['gold']}",
                    f"<|think|>{own_think}<|ans|>{item['gold']}<|eos|>",
                    mask_think=True,
                )
                if sp:
                    local_sdpo.append(sp)
                dist_tr = _direct_traj(prompt, own_think, item["gold"])
                distilled.append(_encode_ans_only_masked_think(tok, dist_tr, max_seq_len=512))
        finally:
            pool.release(w)

        # Deduplicate PURE on-policy candidates ONLY (zero gold injection in GSPO!)
        seen: Dict[str, float] = {}
        for tr, rv in on_policy_cands:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)

        with lock:
            stats["rollouts"] += local_rollouts
            stats["murphy_repairs"] += local_murphy
            stats["prefix_rft_discoveries"] += local_prefix
            stats["sdpo_pairs"] += len(local_sdpo)
            ls = stats["lanes"][lane]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(any_comp)
            ls["avg_best_r"] += best_r
            if has_var:
                gspo_groups.append({"lane": lane, "items": dedup, "max_len": 512})
                stats["gspo_pure_groups"] += 1
            sdpo_pairs.extend(local_sdpo)
            repair_pairs_enc.extend(repairs)
            distilled_winners_enc.extend(distilled)

    def _process_prec_tool(idx: int, task: Dict[str, Any]) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_sb = 0
        on_policy_cands: List[Tuple[str, float]] = []
        local_sdpo: List[Dict[str, Any]] = []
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
                    req = task["req_tools"]
                    rt_ok = (len(res["called"]) == 0) if not req else all(t in res["called"] for t in req)
                    if rt_ok:
                        r += 0.25
                    ans_low = res["answer"].lower().replace(",", "")
                    forbid = task.get("forbid_substr", [])
                    has_forbid = any(fb in ans_low for fb in forbid)
                    if not req:
                        ans_ok = (task["expected_substr"].lower() in ans_low) and not has_forbid
                    else:
                        ans_ok = _exact_match(task["expected_substr"], res["answer"].replace(",", "")) and not has_forbid
                    mem_ok = all(res["mem"].get(k, "").replace(",", "") == v for k, v in task["expected_mem"].items())
                    if ans_ok and mem_ok and rt_ok and res["valid"]:
                        return 1.0, True
                    if ans_ok or mem_ok:
                        r += 0.25
                    if has_forbid:
                        r = max(0.0, r - 0.25)
                    return round(min(0.80, r), 4), False

                g_res = w.query(tmp, task["init_mem"], task["prompt"], temp=0.0, top_k=0, seed=0)
                local_rollouts += 1
                g_r, g_ok = _score(g_res)
                g_tr = _full_traj(g_res["trace"])
                on_policy_cands.append((g_tr, g_r))
                best_r, best_ok = g_r, g_ok
                best_win_tr: Optional[str] = g_tr if g_ok else None

                # Multi-temp exploration
                n_samp = max(5, k_samples - 2) if not g_ok else 2
                for s_i in range(n_samp):
                    s_res = w.query(
                        tmp, task["init_mem"], task["prompt"],
                        temp=0.35 + 0.14 * (s_i % 5), top_k=28, min_p=0.05, rep_pen=1.03,
                        seed=round_idx * 530000 + idx * 37 + s_i + 1,
                    )
                    local_rollouts += 1
                    s_r, s_ok = _score(s_res)
                    s_tr = _full_traj(s_res["trace"])
                    on_policy_cands.append((s_tr, s_r))
                    if s_r > best_r:
                        best_r = s_r
                    if s_ok:
                        best_ok = True
                        if best_win_tr is None:
                            best_win_tr = s_tr
                            distilled.append(encode_sft_trajectory(tok, s_tr, max_seq_len=512))

                # Step-Branching after <|obs|> if multi-step tool task got Step 1 right and failed Step 2+!
                if not best_ok and len(task["req_tools"]) >= 2 and "<|obs|>" in g_res["trace"]:
                    # Extract assistant prefix up to end of first <|obs|>... (right before second <|think|>)
                    m_sb = re.search(r"(<\|think\|>.*?<\|obs\|>.*?)(?=<\|think\|>|<\|call\|>|<\|ans\|>|$)", g_res["trace"], flags=re.DOTALL)
                    if m_sb and task["req_tools"][0] in g_res["called"]:
                        step1_pref = m_sb.group(1)
                        for b_i in range(4):
                            b_res = w.query(
                                tmp, task["init_mem"], task["prompt"],
                                temp=0.45 + 0.15 * b_i, top_k=28, min_p=0.05, rep_pen=1.03,
                                seed=round_idx * 670000 + idx * 19 + b_i + 1,
                                forced_prefix=step1_pref,
                            )
                            local_rollouts += 1
                            b_r, b_ok = _score(b_res)
                            b_tr = _full_traj(b_res["trace"])
                            on_policy_cands.append((b_tr, b_r))
                            if b_ok:
                                local_sb += 1
                                best_ok = True
                                best_r = 1.0
                                best_win_tr = b_tr
                                distilled.append(encode_sft_trajectory(tok, b_tr, max_seq_len=512))
                                break

                # If still 0/K -> Privileged SDPO + clean <|dom:tool|> gold distill (NEVER pollute GSPO!)
                if not best_ok:
                    gold_tr = dom_tag_traj(tok, "<|dom:tool|>", task["gold"])
                    distilled.append(encode_sft_trajectory(tok, gold_tr, max_seq_len=512))
                    # Extract assistant part after <|user|>...
                    m_resp = re.search(r"(<\|think\|>.*)", gold_tr, flags=re.DOTALL)
                    if m_resp:
                        sp = _build_sdpo_pair(
                            tok, task["prompt"], f"Correct trace: {m_resp.group(1)[:260]}",
                            m_resp.group(1), mask_think=False,
                        )
                        if sp:
                            local_sdpo.append(sp)
        finally:
            pool.release(w)

        seen: Dict[str, float] = {}
        for tr, rv in on_policy_cands:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)

        with lock:
            stats["rollouts"] += local_rollouts
            stats["step_branch_discoveries"] += local_sb
            stats["sdpo_pairs"] += len(local_sdpo)
            ls = stats["lanes"]["prec_tools"]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(g_res["valid"])
            ls["avg_best_r"] += best_r
            if has_var:
                gspo_groups.append({"lane": "prec_tools", "items": dedup, "max_len": 512})
                stats["gspo_pure_groups"] += 1
            sdpo_pairs.extend(local_sdpo)
            distilled_winners_enc.extend(distilled)

    def _process_rft_tool(idx: int, task: Any) -> None:
        w = pool.acquire()
        local_rollouts = 0
        on_policy_cands: List[Tuple[str, float]] = []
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
                on_policy_cands.append((_full_traj(g_res["trace"]), g_r))
                best_r, best_ok = g_r, g_ok

                n_samp = max(5, k_samples - 2) if not g_ok else 2
                for s_i in range(n_samp):
                    s_res = w.query(
                        tmp, task.initial_memory, task.prompt,
                        temp=0.35 + 0.14 * (s_i % 5), top_k=28, min_p=0.05, rep_pen=1.03,
                        seed=round_idx * 630000 + idx * 29 + s_i + 1,
                    )
                    local_rollouts += 1
                    s_r, s_ok = _score(s_res)
                    s_tr = _full_traj(s_res["trace"])
                    on_policy_cands.append((s_tr, s_r))
                    if s_r > best_r:
                        best_r = s_r
                    if s_ok and not best_ok:
                        best_ok = True
                        distilled.append(encode_sft_trajectory(tok, s_tr, max_seq_len=512))
                if not best_ok and task.gold_trajectory:
                    gold_tr = dom_tag_traj(tok, "<|dom:tool|>", task.gold_trajectory)
                    distilled.append(encode_sft_trajectory(tok, gold_tr, max_seq_len=512))
        finally:
            pool.release(w)

        seen: Dict[str, float] = {}
        for tr, rv in on_policy_cands:
            if tr not in seen or rv > seen[tr]:
                seen[tr] = rv
        dedup = list(seen.items())
        rewards = [rv for _, rv in dedup]
        has_var = len(dedup) >= 2 and (max(rewards) - min(rewards) >= 0.08)
        with lock:
            stats["rollouts"] += local_rollouts
            ls = stats["lanes"]["rft_tools"]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(g_res["valid"])
            ls["avg_best_r"] += best_r
            if has_var:
                gspo_groups.append({"lane": "rft_tools", "items": dedup, "max_len": 512})
                stats["gspo_pure_groups"] += 1
            distilled_winners_enc.extend(distilled)

    def _process_hard_2k(idx: int, task: Dict[str, Any]) -> None:
        w = pool.acquire()
        local_rollouts = 0
        local_long_wins: List[Tuple[List[int], List[int]]] = []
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
            best_r, best_ok = g_r, g_ok

            n_samp = 4 if not g_ok else 1
            for s_i in range(n_samp):
                s_res = w.query(
                    ws_dummy, {}, task["prompt"],
                    temp=0.40 + 0.15 * s_i, top_k=24, min_p=0.06, rep_pen=1.03,
                    seed=round_idx * 830000 + idx * 17 + s_i + 1,
                )
                local_rollouts += 1
                s_r, s_ok = _score(s_res)
                if s_r > best_r:
                    best_r = s_r
                if s_ok and not best_ok:
                    best_ok = True
                    local_long_wins.append(encode_sft_trajectory(tok, _full_traj(s_res["trace"]), max_seq_len=2048))
            if not best_ok:
                local_long_wins.append(encode_sft_trajectory(tok, task["gold"], max_seq_len=2048))
        finally:
            pool.release(w)

        with lock:
            stats["rollouts"] += local_rollouts
            ls = stats["lanes"]["hard_2k"]
            ls["total"] += 1
            ls["greedy_pass"] += int(g_ok)
            ls["pass_at_k"] += int(best_ok)
            ls["compile_or_syn"] += int(g_res["valid"])
            ls["avg_best_r"] += best_r
            long_winners_enc.extend(local_long_wins)

    # Dispatch all lanes concurrently across Rust workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = []
        for i, it in enumerate(synth_py):
            futs.append(ex.submit(_process_code_task, "azr_synth_py", i, it))
        for i, it in enumerate(synth_rs):
            futs.append(ex.submit(_process_code_task, "azr_synth_rs", i, it))
        for i, it in enumerate(synth_cpp):
            futs.append(ex.submit(_process_code_task, "azr_synth_cpp", i, it))
        for i, it in enumerate(mbpp_py):
            futs.append(ex.submit(_process_code_task, "mbpp_py", i, it))
        for i, it in enumerate(pool_rs):
            futs.append(ex.submit(_process_code_task, "pool_rs", i, it))
        for i, it in enumerate(pool_cpp):
            futs.append(ex.submit(_process_code_task, "pool_cpp", i, it))
        for i, it in enumerate(mutate_tasks):
            futs.append(ex.submit(_process_code_task, "azr_mutate", i, it))
        for i, it in enumerate(appsec_tasks):
            futs.append(ex.submit(_process_code_task, "appsec", i, it))
        for i, t in enumerate(prec_tools):
            futs.append(ex.submit(_process_prec_tool, i, t))
        for i, t in enumerate(rft_tools):
            futs.append(ex.submit(_process_rft_tool, i, t))
        for i, t in enumerate(hard_2k_tasks):
            futs.append(ex.submit(_process_hard_2k, i, t))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    pool.close()
    for lane, ls in stats["lanes"].items():
        if ls["total"] > 0:
            ls["avg_best_r"] = round(ls["avg_best_r"] / ls["total"], 3)
    stats["elapsed_rollout_sec"] = round(time.perf_counter() - t0, 1)
    stats["repair_traces"] = len(repair_pairs_enc)
    stats["distilled_winners"] = len(distilled_winners_enc)
    stats["long_winners"] = len(long_winners_enc)
    return gspo_groups, sdpo_pairs, repair_pairs_enc, distilled_winners_enc, long_winners_enc, stats


# =============================================================================
# 4. GSPO + CISPO + R3 + SDPO/HDPO + Dual-Anchor QAT-Symmetric Trainer
# =============================================================================

def _pad_xyw(
    items: List[Tuple[List[int], List[int], List[float]]],
    pad_id: int,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sl = min(max_seq_len, max(len(x) for x, _, _ in items))
    sl = min(max_seq_len, ((sl + 7) // 8) * 8)
    bx = torch.full((len(items), sl), pad_id, dtype=torch.long)
    by = torch.full((len(items), sl), -100, dtype=torch.long)
    bw = torch.zeros((len(items), sl), dtype=torch.float32)
    for i, (x, y, w) in enumerate(items):
        n = min(len(x), sl)
        bx[i, :n] = torch.tensor(x[:n], dtype=torch.long)
        by[i, :n] = torch.tensor(y[:n], dtype=torch.long)
        bw[i, :n] = torch.tensor(w[:n], dtype=torch.float32)
    return bx.to(device), by.to(device), bw.to(device)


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


def _set_moe_engram_rl_guards(model: MicroAgentLM, freeze_routers: bool = True, freeze_engram_tables: bool = True) -> List[Tuple[torch.nn.Parameter, bool]]:
    """Protect MoE routers & sparse Engram hash tables during RLVR (restorable cleanly after round!)."""
    saved: List[Tuple[torch.nn.Parameter, bool]] = []
    for name, p in model.named_parameters():
        saved.append((p, p.requires_grad))
        if freeze_routers and ".w_router." in name:
            p.requires_grad_(False)
        if freeze_engram_tables and "engram_layers." in name and ".tables." in name:
            p.requires_grad_(False)
    return saved


def _restore_requires_grad(saved: List[Tuple[torch.nn.Parameter, bool]]) -> None:
    for p, req in saved:
        p.requires_grad_(req)


def train_v3_gspo_sdpo_round(
    model: MicroAgentLM,
    gen0_anchor: MicroAgentLM,
    tok: ByteBPETokenizer,
    gspo_groups_raw: List[Dict[str, Any]],
    sdpo_pairs: List[Dict[str, Any]],
    repair_pairs_enc: List[Tuple[List[int], List[int]]],
    distilled_winners_enc: List[Tuple[List[int], List[int]]],
    long_winners_enc: List[Tuple[List[int], List[int]]],
    short_anchor_train: List[Tuple[List[int], List[int]]],
    short_anchor_val: List[Tuple[List[int], List[int]]],
    long_replay_train: List[Tuple[List[int], List[int]]],
    round_idx: int,
    steps: int = 110,
    muon_lr: float = 0.0018,
    adam_lr: float = 1.8e-4,
    kl_ref_coef: float = 0.22,
    kl_g0_coef: float = 0.45,
    anchor_kl_coef: float = 1.40,
    eps_low: float = 0.15,
    eps_high: float = 0.25,
    ent_floor: float = 0.12,
    seed: int = 2026,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Run one Self-Training v3 update round with GSPO+CISPO+R3, SDPO/HDPO, QAT symmetry & Dual-Anchor KL."""
    t0 = time.perf_counter()
    rng = random.Random(seed + round_idx * 137)

    # Exact QAT symmetry across model, ref_model, AND immutable gen0_anchor!
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    set_qat_mode(model, True, bits=8)
    set_qat_mode(ref_model, True, bits=8)
    set_qat_mode(gen0_anchor, True, bits=8)

    # Protect MoE routers (paired with R3 Routing Replay) & sparse Engram hash tables!
    saved_grad_flags = _set_moe_engram_rl_guards(model, freeze_routers=True, freeze_engram_tables=True)

    # Prepare PURE on-policy GSPO groups balanced by lane (up to 6 rollouts/group with diff-fork weights!)
    groups_by_lane: Dict[str, List[List[Tuple[List[int], List[int], List[float], float]]]] = {}
    for g in gspo_groups_raw:
        if g.get("max_len", 512) > 512:
            continue
        lane = g.get("lane", "other")
        prep = _prepare_v3_gspo_groups(tok, [g], max_keep=6)
        if prep:
            groups_by_lane.setdefault(lane, []).extend(prep)
    active_lanes = list(groups_by_lane.keys())
    total_groups = sum(len(v) for v in groups_by_lane.values())

    # Macro-domain grouping for GSPO: 40% Tools | 40% Code | 20% AppSec (prevents 7 code lanes drowning out 2 tool lanes!)
    tool_lanes = [ln for ln in active_lanes if ln in ("prec_tools", "rft_tools")]
    sec_lanes = [ln for ln in active_lanes if ln == "appsec"]
    code_lanes = [ln for ln in active_lanes if ln not in ("prec_tools", "rft_tools", "appsec")]

    def _pick_gspo_lane() -> str:
        r = rng.random()
        if r < 0.42 and tool_lanes:
            return rng.choice(tool_lanes)
        if r < 0.60 and sec_lanes:
            return rng.choice(sec_lanes)
        if code_lanes:
            return rng.choice(code_lanes)
        return rng.choice(active_lanes)

    long_pool = long_replay_train + long_winners_enc * 3
    repair_capped = sorted(repair_pairs_enc, key=lambda xy: len(xy[0]))[:16]
    # Also reinforce diverse leak-free paraphrase & AppSec templates so Unseen-18 climbs cleanly!
    from scripts.self_learn_v2 import build_diverse_paraphrase_tasks
    para_code_enc: List[Tuple[List[int], List[int]]] = []
    para_sec_enc: List[Tuple[List[int], List[int]]] = []
    for p_it in build_diverse_paraphrase_tasks(round_idx):
        if p_it["lang"] == "sec":
            p_tr = dom_tag_traj(tok, "<|dom:sec|>", _direct_traj(p_it["prompt"], "plan: concise defensive AppSec fix", p_it["gold"]))
            para_sec_enc.append(encode_sft_trajectory(tok, p_tr, max_seq_len=512))
        else:
            p_tr = format_code_gold_v3(p_it["lang"], p_it["prompt"], p_it["gold_code"], tok=tok)
            para_code_enc.append(encode_sft_trajectory(tok, p_tr, max_seq_len=512))

    # Split distilled winners into tool/sec vs code so Distill batches are 50/50 macro-balanced too!
    call_tid = tok.token_id("<|call|>")
    dom_tool_tid = tok.token_id("<|dom:tool|>") if "<|dom:tool|>" in tok.special_tokens else -999
    dom_sec_tid = tok.token_id("<|dom:sec|>") if "<|dom:sec|>" in tok.special_tokens else -999
    distill_tool_sec: List[Tuple[List[int], List[int]]] = list(para_sec_enc) * 2
    distill_code: List[Tuple[List[int], List[int]]] = list(para_code_enc) * 2 + list(repair_capped)
    for xy in distilled_winners_enc:
        t_set = set(xy[0])
        if call_tid in t_set or dom_tool_tid in t_set or dom_sec_tid in t_set:
            distill_tool_sec.append(xy)
        else:
            distill_code.append(xy)
    distill_pool = distill_tool_sec + distill_code

    # Lane-balance SDPO pairs (tool/sec vs code) so fenced-code cliff prompts never overpower tool/2K routing!
    sdpo_tool_sec: List[Dict[str, Any]] = []
    sdpo_code: List[Dict[str, Any]] = []
    for sp in sdpo_pairs:
        r_set = set(sp["r_ids"])
        if call_tid in r_set or dom_tool_tid in r_set or dom_sec_tid in r_set:
            sdpo_tool_sec.append(sp)
        else:
            sdpo_code.append(sp)

    opt = HybridMuonAdamW(model, muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=0.012)
    ema = TailEMA(decay=0.92)
    ema_start = int(steps * 0.65)
    eval_every = max(30, steps // 3)

    model.train()
    gspo_acc = sdpo_acc = repair_acc = g0kl_acc = long_acc = ent_acc = 0.0
    gspo_n = sdpo_n = repair_n = g0kl_n = long_n = ent_n = 0
    curve: List[Dict[str, Any]] = []

    for step in range(1, steps + 1):
        sc = wsd_lr_scale(step - 1, steps, warmup_ratio=0.10, decay_ratio=0.40, min_scale=0.05)
        opt.set_lr_scale(sc)
        opt.zero_grad()

        slot = step % 20
        # Balanced v3.2 schedule (20-step cycle — macro-balanced + Stage-2c polish anchor!):
        #   25% (5/20): Pure On-Policy GSPO + CISPO + R3 + Diff-Localized Fork Credit + Entropy Floor
        #   15% (3/20): Lane-Balanced Privileged SDPO / HDPO (50% tool/sec + 50% code + R3!)
        #   10% (2/20): Macro-Balanced MURPHY v2 / Prefix-RFT / Precision-Tool / Paraphrase Distill
        #   25% (5/20): TRUE Dual-Anchor KL (ref_model + IMMUTABLE gen0_anchor!) + gentle 0.35x Polish Anchor CE
        #   25% (5/20): Hard 2K + 2K Replay (R3 + KL-anchored -> locks 20/20 2K!)
        if slot in (1, 5, 9, 13, 17) and active_lanes:
            batch_items: List[Tuple[List[int], List[int], List[float]]] = []
            adv_list: List[float] = []
            for _ in range(4):
                ln = _pick_gspo_lane()
                g = rng.choice(groups_by_lane[ln])
                for x, y, w, a in g:
                    batch_items.append((x, y, w))
                    adv_list.append(a)
                    if len(batch_items) >= 6:
                        break
                if len(batch_items) >= 6:
                    break
            advs = torch.tensor(adv_list, dtype=torch.float32, device=device)
            bx, by, bw = _pad_xyw(batch_items, tok.pad_id, 512, device)

            # Rollout Routing Replay (R3): record exact QAT ref_model MoE routes & replay in model!
            with torch.no_grad():
                r3_routes: List[torch.Tensor] = []
                ref_logits, _ = ref_model(bx, targets=None, routing_out=r3_routes)
            logits, _ = model(bx, targets=None, forced_routing=r3_routes)

            logp = F.log_softmax(logits.float(), dim=-1)
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            safe_y = by.clamp(min=0)
            mask = (by != -100).float()
            w_mask = mask * bw

            tok_lp = logp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            tok_ref_lp = ref_logp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)

            # GSPO sequence-level geometric-mean importance ratio + CISPO stop-gradient asymmetric clip!
            seq_len = mask.sum(dim=1).clamp(min=1.0)
            seq_log_ratio = (((tok_lp - tok_ref_lp) * mask).sum(dim=1) / seq_len).clamp(-2.5, 2.5)
            seq_ratio = torch.exp(seq_log_ratio)
            cispo_w = torch.clamp(seq_ratio, 1.0 - eps_low, 1.0 + eps_high).detach()

            # GSPO per-sequence normalized objective + CISPO stop-gradient clip + Diff-Localized Fork Credit!
            seq_w_sum = w_mask.sum(dim=1).clamp(min=1.0)
            seq_weighted_lp = (tok_lp * w_mask).sum(dim=1) / seq_w_sum
            pg_loss = -(cispo_w * advs * seq_weighted_lp).mean()

            # Adaptive entropy floor prevents multi-generation entropy collapse!
            probs = torch.exp(logp)
            tok_ent = -(probs * logp).sum(dim=-1)
            mean_ent = (tok_ent * mask).sum() / mask.sum().clamp(min=1.0)
            ent_loss = 0.015 * F.relu(ent_floor - mean_ent)

            # Proximal Forward-KL to QAT ref_model
            tok_kl = (torch.exp(ref_logp) * (ref_logp - logp)).sum(dim=-1)
            kl_ref = (tok_kl * mask).sum() / mask.sum().clamp(min=1.0)

            loss = pg_loss + kl_ref_coef * kl_ref + ent_loss
            gspo_acc += pg_loss.item()
            gspo_n += 1
            ent_acc += mean_ent.item()
            ent_n += 1

        elif slot in (2, 8, 14) and sdpo_pairs:
            # Lane-Balanced Privileged SDPO / HDPO Self-Distillation (50% tool/sec + 50% code + R3!)
            chosen = []
            if sdpo_tool_sec:
                chosen.append(rng.choice(sdpo_tool_sec))
            if sdpo_code:
                chosen.append(rng.choice(sdpo_code))
            while len(chosen) < 2:
                chosen.append(rng.choice(sdpo_pairs))
            sdpo_losses: List[torch.Tensor] = []
            T_dist = 1.20
            for item in chosen:
                s_x = torch.tensor([item["s_ids"][:-1]], dtype=torch.long, device=device)
                t_x = torch.tensor([item["t_ids"][:-1]], dtype=torch.long, device=device)
                r_ids = torch.tensor(item["r_ids"], dtype=torch.long, device=device)
                r_mask = torch.tensor(item["r_mask"], dtype=torch.float32, device=device)
                s0, t0_i, r_len = item["s_start"], item["t_start"], len(item["r_ids"])

                with torch.no_grad():
                    r3_s: List[torch.Tensor] = []
                    ref_s_logits, _ = ref_model(s_x, targets=None, routing_out=r3_s)
                    t_logits_all, _ = ref_model(t_x, targets=None)
                s_logits_all, _ = model(s_x, targets=None, forced_routing=r3_s)

                s_log = s_logits_all[0, s0 : s0 + r_len, :].float()
                ref_log = ref_s_logits[0, s0 : s0 + r_len, :].float()
                t_log = t_logits_all[0, t0_i : t0_i + r_len, :].float()

                # Tempered student & privileged teacher distributions
                s_lp_T = F.log_softmax(s_log / T_dist, dim=-1)
                t_lp_T = F.log_softmax(t_log / T_dist, dim=-1)
                s_p_T = torch.exp(s_lp_T)
                t_p_T = torch.exp(t_lp_T)

                # GATES consensus gate: emphasize tokens where privileged teacher assigns higher prob to verified target!
                t_tgt_p = t_p_T.gather(-1, r_ids.unsqueeze(-1)).squeeze(-1)
                s_tgt_p = s_p_T.detach().gather(-1, r_ids.unsqueeze(-1)).squeeze(-1)
                gate_w = torch.where(t_tgt_p >= s_tgt_p, torch.ones_like(r_mask), torch.full_like(r_mask, 0.35)) * r_mask

                # Symmetric JSD-like distillation: 0.5 * KL(teacher || student) + 0.5 * KL(student || teacher)
                fwd_kl = (t_p_T * (t_lp_T - s_lp_T)).sum(dim=-1)
                rev_kl = (s_p_T * (s_lp_T - t_lp_T)).sum(dim=-1)
                dist_loss = (0.5 * (fwd_kl + rev_kl) * gate_w).sum() / gate_w.sum().clamp(min=1.0)

                # Gentle verified-token NLL (masked to r_mask -> NEVER overwrites <|think|> on cliff rescues!)
                s_lp = F.log_softmax(s_log, dim=-1)
                ref_lp = F.log_softmax(ref_log, dim=-1)
                nll_tok = -s_lp.gather(-1, r_ids.unsqueeze(-1)).squeeze(-1)
                nll_loss = (nll_tok * r_mask).sum() / r_mask.sum().clamp(min=1.0)
                kl_r = ((torch.exp(ref_lp) * (ref_lp - s_lp)).sum(dim=-1) * r_mask).sum() / r_mask.sum().clamp(min=1.0)

                sdpo_losses.append(0.35 * dist_loss + 0.20 * nll_loss + 0.35 * kl_r)

            loss = torch.stack(sdpo_losses).mean()
            sdpo_acc += loss.item()
            sdpo_n += 1

        elif slot in (4, 16) and distill_pool:
            # Macro-Balanced MURPHY v2 / Prefix-RFT / Precision-Tool / Paraphrase Distillation with R3 + ref KL
            chosen = []
            for _ in range(3):
                if distill_tool_sec:
                    chosen.append(rng.choice(distill_tool_sec))
            for _ in range(3):
                if distill_code:
                    chosen.append(rng.choice(distill_code))
            while len(chosen) < 6:
                chosen.append(rng.choice(distill_pool))
            max_l = max(len(x) for x, _ in chosen)
            bx, by = _pad_xy(chosen, tok.pad_id, min(960, max(512, max_l)), device)
            with torch.no_grad():
                r3_d: List[torch.Tensor] = []
                ref_logits, _ = ref_model(bx, targets=None, routing_out=r3_d)
            logits, loss_sft = model(bx, by, forced_routing=r3_d)
            mask = (by != -100).float()
            logp = F.log_softmax(logits.float(), dim=-1)
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            kl_loss = ((torch.exp(ref_logp) * (ref_logp - logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
            loss = 0.45 * loss_sft + 0.35 * kl_loss
            repair_acc += loss_sft.item()
            repair_n += 1

        elif slot in (3, 7, 11, 15, 19):
            # 25% TRUE Dual-Anchor KL (ref_model + IMMUTABLE gen0_anchor!) + gentle 0.35x Anchor CE!
            sx, sy = build_padded_batch(short_anchor_train, 6, tok.pad_id, 448, rng, device)
            with torch.no_grad():
                r3_a: List[torch.Tensor] = []
                ref_logits, _ = ref_model(sx, targets=None, routing_out=r3_a)
                g0_logits, _ = gen0_anchor(sx, targets=None)
            logits, loss_anchor = model(sx, sy, forced_routing=r3_a)
            mask = (sy != -100).float()
            logp = F.log_softmax(logits.float(), dim=-1)
            ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
            g0_logp = F.log_softmax(g0_logits.float(), dim=-1)
            kl_ref = ((torch.exp(ref_logp) * (ref_logp - logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
            kl_g0 = ((torch.exp(g0_logp) * (g0_logp - logp)).sum(dim=-1) * mask).sum() / mask.sum().clamp(min=1.0)
            loss = anchor_kl_coef * kl_ref + kl_g0_coef * kl_g0 + 0.35 * loss_anchor
            g0kl_acc += kl_g0.item()
            g0kl_n += 1

        else:
            # 15% Hard 2K + 2K Replay (R3-replayed!)
            lx, ly = build_long_batch(long_pool, 2, tok.pad_id, 2048, rng, device)
            with torch.no_grad():
                r3_l: List[torch.Tensor] = []
                ref_l_logits, _ = ref_model(lx, targets=None, routing_out=r3_l)
            logits_l, loss_long = model(lx, ly, forced_routing=r3_l)
            mask_l = (ly != -100).float()
            logp_l = F.log_softmax(logits_l.float(), dim=-1)
            ref_lp_l = F.log_softmax(ref_l_logits.float(), dim=-1)
            kl_l = ((torch.exp(ref_lp_l) * (ref_lp_l - logp_l)).sum(dim=-1) * mask_l).sum() / mask_l.sum().clamp(min=1.0)
            loss = 0.65 * loss_long + 0.25 * kl_l
            long_acc += loss_long.item()
            long_n += 1

        if not torch.isfinite(loss):
            opt.zero_grad()
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= ema_start:
            ema.update(model)

        if step == 1 or step % eval_every == 0 or step == steps:
            val_loss = eval_sft_loss(model, short_anchor_val, 6, tok.pad_id, 448, device, iters=5)
            dt = time.perf_counter() - t0
            avg_g = gspo_acc / max(1, gspo_n)
            avg_s = sdpo_acc / max(1, sdpo_n)
            avg_r = repair_acc / max(1, repair_n)
            avg_k = g0kl_acc / max(1, g0kl_n)
            avg_l = long_acc / max(1, long_n)
            avg_e = ent_acc / max(1, ent_n)
            gspo_acc = sdpo_acc = repair_acc = g0kl_acc = long_acc = ent_acc = 0.0
            gspo_n = sdpo_n = repair_n = g0kl_n = long_n = ent_n = 0
            print(
                f"[v3-GSPO+SDPO R{round_idx}] step {step:3d}/{steps} | gspo={avg_g:+.4f} | sdpo={avg_s:.4f} "
                f"| dist={avg_r:.4f} | g0_kl={avg_k:.4f} | long={avg_l:.4f} | H={avg_e:.3f} | val={val_loss:.4f} | {dt:.1f}s",
                flush=True,
            )
            curve.append({
                "step": step,
                "gspo": round(avg_g, 4),
                "sdpo": round(avg_s, 4),
                "dist": round(avg_r, 4),
                "g0_kl": round(avg_k, 4),
                "long": round(avg_l, 4),
                "entropy": round(avg_e, 3),
                "val": round(val_loss, 4),
            })

    ema.apply_to(model)
    post_val = eval_sft_loss(model, short_anchor_val, 6, tok.pad_id, 448, device, iters=6)
    _restore_requires_grad(saved_grad_flags)
    set_qat_mode(model, False)
    set_qat_mode(gen0_anchor, False)
    dt = time.perf_counter() - t0
    print(f"[v3-GSPO+SDPO R{round_idx}] Post-EMA val={post_val:.4f} ({dt:.1f}s)", flush=True)
    return {
        "round": round_idx,
        "pure_gspo_groups": total_groups,
        "sdpo_pairs": len(sdpo_pairs),
        "distill_pool": len(distill_pool),
        "long_winners": len(long_winners_enc),
        "post_ema_val": round(post_val, 4),
        "elapsed_train_sec": round(dt, 1),
        "curve": curve,
    }


# =============================================================================
# 5. Automatic Weight-Space Model Soup Gate (alpha in {0.35, 0.65, 1.00})
# =============================================================================

def _linear_soup_state(sd_base: Dict[str, torch.Tensor], sd_cand: Dict[str, torch.Tensor], alpha: float) -> Dict[str, torch.Tensor]:
    if alpha >= 0.999:
        return {k: v.clone() for k, v in sd_cand.items()}
    out: Dict[str, torch.Tensor] = {}
    for k, v_b in sd_base.items():
        v_c = sd_cand[k]
        if v_b.is_floating_point():
            out[k] = ((1.0 - alpha) * v_b.float() + alpha * v_c.float()).to(v_b.dtype)
        else:
            out[k] = v_b.clone()
    return out


def evaluate_soup_candidates(
    cfg: ModelConfig,
    tok_path: str,
    base_sd: Dict[str, torch.Tensor],
    cand_sd: Dict[str, torch.Tensor],
    out_dir: str,
    gen: int,
    alphas: Tuple[float, ...] = (0.40, 0.70, 1.00),
) -> Tuple[float, Dict[str, torch.Tensor], Dict[str, Any], List[Dict[str, Any]]]:
    """Fast-screen linear Model Soup alphas on Tools+Stress+Unseen (~12s each), then full 5-suite gate on top-2!"""
    screen_log: List[Dict[str, Any]] = []
    temp_files: List[str] = []

    for alpha in alphas:
        sd_a = _linear_soup_state(base_sd, cand_sd, alpha)
        fp_a = os.path.join(out_dir, f"_tmp_g{gen}_a{int(alpha*100)}.pt")
        mg_a = os.path.join(out_dir, f"_tmp_g{gen}_a{int(alpha*100)}_i8.magent")
        torch.save({"config": cfg.to_dict(), "state_dict": sd_a, "stage": f"v3_g{gen}_a{alpha:.2f}"}, fp_a)
        export_model(fp_a, tok_path, mg_a, quant="i8")
        temp_files.extend([fp_a, mg_a])

        t_s = eval_tools_82_fast(mg_a)
        s_s = eval_stress_12_fast(mg_a)
        u_s = eval_unseen_paraphrases_18(mg_a)
        quick = round(0.8 * t_s["joint_pct"] + 0.7 * (100.0 * s_s["passed"] / s_s["total"]) + 0.8 * u_s["pct"], 2)
        print(
            f"  [SOUP SCREEN alpha={alpha:.2f}] Tools={t_s['joint_pct']:.1f}% | Stress={s_s['passed']}/12 "
            f"| Unseen={u_s['passed']}/18 | quick={quick:.2f}",
            flush=True,
        )
        screen_log.append({"alpha": alpha, "quick": quick, "tools": t_s["joint_pct"], "stress": s_s["passed"], "unseen": u_s["passed"], "mg": mg_a, "sd": sd_a})

    # Full 5-suite gate on the top-2 soup alphas (always checking 1.0 if tied)
    screen_log.sort(key=lambda d: (d["quick"], d["alpha"]), reverse=True)
    top_pick = screen_log[:2]

    best_alpha = top_pick[0]["alpha"]
    best_sd = top_pick[0]["sd"]
    best_gate: Optional[Dict[str, Any]] = None
    full_records: List[Dict[str, Any]] = []

    for entry in top_pick:
        print(f"\n[SOUP FULL GATE alpha={entry['alpha']:.2f}]", flush=True)
        gate = evaluate_gate_suite(entry["mg"], tok_path)
        full_records.append({"alpha": entry["alpha"], "quick": entry["quick"], "gate": gate})
        if best_gate is None or gate["composite_score"] > best_gate["composite_score"]:
            best_alpha = entry["alpha"]
            best_sd = entry["sd"]
            best_gate = gate

    for p in temp_files:
        if os.path.isfile(p):
            os.remove(p)

    assert best_gate is not None
    return best_alpha, best_sd, best_gate, full_records


# =============================================================================
# 6. Multi-Generation Orchestrator (INT8-Only, Strict Monotonic Pareto Climbing)
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Training Engine v3 (GSPO+CISPO+R3 + SDPO + Prefix-RFT + AZR + Auto-Soup)")
    parser.add_argument("--init-ckpt", type=str, default="checkpoints/v6_pro/v2_champion_backup/micro_agent_v6_pro_best_fp32.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/v6_pro/tokenizer_v6_pro.json")
    parser.add_argument("--anchor-sft", type=str, default="data_cache/v6_pro_sft_polish.json")
    parser.add_argument("--broad-sft", type=str, default="")
    parser.add_argument("--long2k-json", type=str, default="data_cache/v6_pro_long2k_tok2048.pt")
    parser.add_argument("--best-name", type=str, default="micro_agent_v6_pro_best_i8.magent")
    parser.add_argument("--out-dir", type=str, default="checkpoints/v6_pro/sl_v3")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--start-gen", type=int, default=1)
    parser.add_argument("--steps", type=int, default=110)
    parser.add_argument("--k-samples", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--focus", type=str, default="all", choices=["all", "tools", "code"])
    parser.add_argument("--reuse-rollouts", action="store_true")
    parser.add_argument("--explore-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu")
    tok = ByteBPETokenizer.load(args.tokenizer)
    canon_map = tok.build_engram_canon_map()

    # Load immutable Gen-0 anchor (actually used for TRUE Dual-Anchor KL!)
    g0_ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(g0_ckpt["config"])
    gen0_anchor = MicroAgentLM(cfg).to(device).eval()
    if cfg.use_engram:
        gen0_anchor.set_engram_canon_map(canon_map)
    gen0_anchor.load_state_dict(g0_ckpt["state_dict"])
    for p in gen0_anchor.parameters():
        p.requires_grad_(False)

    # Load short anchor pool (+ explicit no_tool safety preservation) & 2K long-context replay pool
    raw_anchor: List[str] = json.load(open(args.anchor_sft, encoding="utf-8"))
    rng_a = random.Random(2048)
    raw_shuf = list(raw_anchor)
    rng_a.shuffle(raw_shuf)
    short_enc = [encode_sft_trajectory(tok, tr, max_seq_len=448) for tr in raw_shuf]
    short_val, short_train = short_enc[:200], short_enc[200:]
    if args.broad_sft and os.path.isfile(args.broad_sft):
        raw_b: List[str] = json.load(open(args.broad_sft, encoding="utf-8"))
        rng_b = random.Random(4096)
        rng_b.shuffle(raw_b)
        short_train = short_train + [encode_sft_trajectory(tok, tr, max_seq_len=448) for tr in raw_b[:2500]]
        rng_b.shuffle(short_train)

    if args.long2k_json and os.path.isfile(args.long2k_json):
        if args.long2k_json.endswith(".pt"):
            l2k_d = torch.load(args.long2k_json, map_location="cpu", weights_only=False)
            long_replay_train = [(x, y) for x, y in l2k_d["train_pairs"] if any(t != -100 for t in y)]
        else:
            raw_2k: List[str] = json.load(open(args.long2k_json, encoding="utf-8"))
            long_replay_train = [encode_sft_trajectory(tok, tr, max_seq_len=2048) for tr in raw_2k[:700]]
    else:
        long_replay_train = build_niah_examples(tok, count=360, seed=2026) + build_multiturn_examples(tok, raw_anchor, count=240, seed=3033)
    rng_a.shuffle(long_replay_train)

    # Strict zero-leakage blocklist + local difficulty-sorted code pools
    t_pool = time.perf_counter()
    blocked_prompts, blocked_fns = load_strict_eval_blocklist(args.cache_dir)
    py_pool, rs_pool, cpp_pool = load_difficulty_sorted_code_pools(args.cache_dir)
    # Extra strict function-name filter on pools
    def _clean_pool(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for it in items:
            code_l = it.get("gold_code", "").lower()
            if any(f"def {fn}(" in code_l or f"fn {fn}(" in code_l for fn in blocked_fns):
                continue
            out.append(it)
        return out
    py_pool, rs_pool, cpp_pool = _clean_pool(py_pool), _clean_pool(rs_pool), _clean_pool(cpp_pool)
    print(
        f"[v3-init] Loaded leak-free pools in {time.perf_counter()-t_pool:.1f}s | "
        f"Blocked={len(blocked_prompts)} prompts / {len(blocked_fns)} fns | "
        f"Py={len(py_pool)} Rs={len(rs_pool)} C++={len(cpp_pool)} | LongReplay={len(long_replay_train)} | INT8-ONLY",
        flush=True,
    )

    hist_path = os.path.join(args.out_dir, "self_learn_v3_history.json")
    hist: Dict[str, Any] = json.load(open(hist_path)) if os.path.isfile(hist_path) else {"generations": []}

    best_fp32 = os.path.join(args.out_dir, "best_v3_fp32.pt")
    best_int8_pt = os.path.join(args.out_dir, "best_v3_int8.pt")
    best_magent = os.path.join(args.out_dir, args.best_name)
    stem_name = args.best_name.replace("_best_i8.magent", "")

    if "gen0_baseline" not in hist or not os.path.isfile(best_fp32):
        shutil.copy2(args.init_ckpt, best_fp32)
        export_model(best_fp32, args.tokenizer, best_magent, quant="i8")
        print("\n================ BASELINE GATE EVAL: v3 GEN 0 (v2 Champion INT8) ================", flush=True)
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
    cur_temp = 0.50

    for gen in range(args.start_gen, args.start_gen + args.generations):
        print(
            f"\n==================== SELF-LEARN v3 GENERATION {gen} "
            f"(incumbent best={best_score:.2f}, core={best_core}/42, 2k={best_long}/20, temp={cur_temp:.2f}) ====================",
            flush=True,
        )
        rollout_cache = os.path.join(args.out_dir, f"rollouts_v3_g{gen}.pt")
        cur_magent = os.path.join(args.out_dir, f"_cur_v3_g{gen-1}_i8.magent")

        if os.path.isfile(rollout_cache) and args.reuse_rollouts:
            cached = torch.load(rollout_cache, map_location="cpu", weights_only=False)
            gspo_groups = cached["gspo_groups"]
            sdpo_pairs = cached["sdpo_pairs"]
            repair_enc = cached["repair_enc"]
            distill_enc = cached["distill_enc"]
            long_wins = cached["long_wins"]
            sp_stats = cached["sp_stats"]
            print(f"[v3-explore G{gen}] Reused cached rollouts ({len(gspo_groups)} pure GSPO groups, {len(sdpo_pairs)} SDPO pairs)", flush=True)
        else:
            export_model(best_fp32, args.tokenizer, cur_magent, quant="i8")
            if args.focus == "tools":
                lane_kw = dict(n_synth_py=0, n_synth_rs=0, n_synth_cpp=0, n_mbpp_py=0, n_pool_rs=0, n_pool_cpp=0, n_mutate=0, n_tools=70, n_rft_tools=36, n_hard_2k=16)
            elif args.focus == "code":
                lane_kw = dict(n_synth_py=24, n_synth_rs=14, n_synth_cpp=14, n_mbpp_py=18, n_pool_rs=12, n_pool_cpp=12, n_mutate=14, n_tools=14, n_rft_tools=8, n_hard_2k=12)
            else:
                lane_kw = {}
            gspo_groups, sdpo_pairs, repair_enc, distill_enc, long_wins, sp_stats = collect_v3_self_play(
                cur_magent,
                tok=tok,
                round_idx=gen,
                py_pool=py_pool,
                rs_pool=rs_pool,
                cpp_pool=cpp_pool,
                blocked_prompts=blocked_prompts,
                blocked_fns=blocked_fns,
                k_samples=args.k_samples,
                base_temp=cur_temp,
                n_workers=args.workers,
                **lane_kw,
            )
            torch.save(
                {
                    "gspo_groups": gspo_groups,
                    "sdpo_pairs": sdpo_pairs,
                    "repair_enc": repair_enc,
                    "distill_enc": distill_enc,
                    "long_wins": long_wins,
                    "sp_stats": sp_stats,
                },
                rollout_cache,
            )
            print(
                f"[v3-explore G{gen}] {sp_stats['rollouts']} rollouts in {sp_stats['elapsed_rollout_sec']}s | "
                f"PureGSPO={sp_stats['gspo_pure_groups']} | SDPO={sp_stats['sdpo_pairs']} | "
                f"MURPHY={sp_stats['murphy_repairs']} | PrefixRFT={sp_stats['prefix_rft_discoveries']} | "
                f"StepBranch={sp_stats['step_branch_discoveries']}",
                flush=True,
            )
            for lane, ls in sp_stats["lanes"].items():
                print(
                    f"  {lane:14s}: greedy={ls['greedy_pass']:2d}/{ls['total']:2d} | pass@K={ls['pass_at_k']:2d}/{ls['total']:2d} "
                    f"| comp/syn={ls['compile_or_syn']:2d}/{ls['total']:2d} | avg_best_r={ls['avg_best_r']:.3f}",
                    flush=True,
                )

        if os.path.isfile(cur_magent):
            os.remove(cur_magent)
        if args.explore_only:
            print(f"[v3-explore-only G{gen}] Saved {rollout_cache}; skipping train phase.", flush=True)
            continue

        # Adaptive trust-region LR schedule across 5+ generations
        base_lr = 0.0012 * (0.92 ** (gen - 1))
        ckpt_best = torch.load(best_fp32, map_location=device, weights_only=False)
        base_sd = {k: v.clone() for k, v in ckpt_best["state_dict"].items()}

        model = MicroAgentLM(cfg).to(device)
        if cfg.use_engram:
            model.set_engram_canon_map(canon_map)
        model.load_state_dict(base_sd)

        tr_stats = train_v3_gspo_sdpo_round(
            model=model,
            gen0_anchor=gen0_anchor,
            tok=tok,
            gspo_groups_raw=gspo_groups,
            sdpo_pairs=sdpo_pairs,
            repair_pairs_enc=repair_enc,
            distilled_winners_enc=distill_enc,
            long_winners_enc=long_wins,
            short_anchor_train=short_train,
            short_anchor_val=short_val,
            long_replay_train=long_replay_train,
            round_idx=gen,
            steps=args.steps,
            muon_lr=base_lr,
            adam_lr=base_lr * 0.10,
            device=device,
        )

        # Auto-adapt next-gen exploration temperature if policy entropy dropped
        last_ent = tr_stats["curve"][-1]["entropy"] if tr_stats["curve"] else 0.20
        if last_ent < 0.14:
            cur_temp = min(0.68, cur_temp + 0.05)
        elif last_ent > 0.35:
            cur_temp = max(0.45, cur_temp - 0.03)

        # Automatic Weight-Space Model Soup Gate (alpha in {0.20, 0.45, 0.70, 1.00})
        cand_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_alpha, soup_sd, gate, soup_records = evaluate_soup_candidates(
            cfg=cfg,
            tok_path=args.tokenizer,
            base_sd=base_sd,
            cand_sd=cand_sd,
            out_dir=args.out_dir,
            gen=gen,
            alphas=(0.20, 0.45, 0.70, 1.00),
        )

        # Strict monotonic Pareto promotion gate (protects Core & 2K while allowing balanced climbs)
        core_ok = gate["core_42"] >= min(41, best_core)
        long_ok = gate["long_2k_20"] >= min(19, best_long)
        score_ok = gate["composite_score"] > best_score
        promoted = bool(core_ok and long_ok and score_ok)

        if promoted:
            best_score = gate["composite_score"]
            best_core = max(best_core, gate["core_42"])
            best_long = max(best_long, gate["long_2k_20"])
            gen_fp32 = os.path.join(args.out_dir, f"gen{gen}_fp32.pt")
            gen_i8_pt = os.path.join(args.out_dir, f"gen{gen}_int8.pt")
            gen_magent = os.path.join(args.out_dir, f"{stem_name}_v3_gen{gen}_i8.magent")
            torch.save({"config": cfg.to_dict(), "state_dict": soup_sd, "stage": f"v3_gen{gen}_a{best_alpha:.2f}"}, gen_fp32)
            export_model(gen_fp32, args.tokenizer, gen_magent, quant="i8")
            model.load_state_dict(soup_sd)
            save_int8_checkpoint(model, gen_i8_pt, extra={"stage": f"v3_gen{gen}_a{best_alpha:.2f}"})
            shutil.copy2(gen_fp32, best_fp32)
            shutil.copy2(gen_i8_pt, best_int8_pt)
            shutil.copy2(gen_magent, best_magent)
            print(
                f"[v3 PROMOTED G{gen} (soup alpha={best_alpha:.2f})] New best COMPOSITE={best_score:.2f} -> {gen_magent}",
                flush=True,
            )
        else:
            print(
                f"[v3 ROLLBACK G{gen} (best alpha={best_alpha:.2f})] "
                f"core={gate['core_42']}/42 long={gate['long_2k_20']}/20 score={gate['composite_score']:.2f} vs best={best_score:.2f}",
                flush=True,
            )

        hist["generations"] = [g for g in hist["generations"] if g.get("gen") != gen]
        hist["generations"].append({
            "gen": gen,
            "promoted": promoted,
            "chosen_alpha": best_alpha,
            "best_score_after": best_score,
            "self_play": sp_stats,
            "train": tr_stats,
            "soup_evals": [{"alpha": r["alpha"], "quick": r["quick"], "composite": r["gate"]["composite_score"]} for r in soup_records],
            "gate": gate,
        })
        hist["best_score"] = best_score
        hist["best_core"] = best_core
        hist["best_long"] = best_long
        if promoted:
            hist["best_gen"] = gen
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(hist, f, indent=2)

    print(
        f"\n[v3-COMPLETE] Finished gen(s) {args.start_gen}..{args.start_gen + args.generations - 1} | "
        f"Best Gen={hist.get('best_gen')} | Best COMPOSITE={hist.get('best_score'):.2f} | Best INT8 -> {best_magent}",
        flush=True,
    )


if __name__ == "__main__":
    main()
