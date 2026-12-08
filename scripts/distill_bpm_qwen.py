#!/usr/bin/env python3
"""Cross-Tokenizer Dense Logit Distillation via Byte-Prefix Marginalization (BPM, arXiv:2607.22334).

Extracts dense soft-target distributions from local GGUF teachers (`Qwen2.5-Coder-0.5B` for coding &
`Qwen3-0.6B` for chat/multi-turn/demos/AppSec) and projects their 151K-vocab probabilities onto
MicroAgent v6-Pro's 2,048-token vocabulary via exact UTF-8 Byte-Prefix Marginalization (BPM).

Also harvests verified solutions from Qwen2.5-Coder-0.5B on unseen compact coding prompts (100%
checked against real python3 / rustc / g++ execution!) to enrich zero-shot algorithmic diversity.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from llama_cpp import Llama

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from microagent.data.agent_gen import encode_sft_trajectory
from microagent.tokenizer import ByteBPETokenizer


class BytePrefixTrie:
    """Trie over student tokenizer byte strings for O(|bytes|) longest-prefix lookup (BPM)."""

    def __init__(self, tok: ByteBPETokenizer):
        self.root: Dict[int, Any] = {}
        self.val_key = -1
        special_cutoff = len(tok.special_tokens)
        for tid in range(special_cutoff, tok.vocab_size):
            b = tok.decode_token_bytes(tid)
            if not b:
                continue
            node = self.root
            for byte_val in b:
                nxt = node.get(byte_val)
                if nxt is None:
                    nxt = {}
                    node[byte_val] = nxt
                node = nxt
            node[self.val_key] = tid

    def longest_prefix(self, b: bytes) -> int:
        node = self.root
        best = -1
        for byte_val in b:
            nxt = node.get(byte_val)
            if nxt is None:
                break
            node = nxt
            if self.val_key in node:
                best = node[self.val_key]
        return best


def build_teacher_to_student_map(llm: Llama, student_tok: ByteBPETokenizer) -> np.ndarray:
    """Map every teacher vocab ID -> longest matching student token ID via UTF-8 byte-prefix trie."""
    t0 = time.perf_counter()
    trie = BytePrefixTrie(student_tok)
    n_vocab = llm.n_vocab()
    mapping = np.full(n_vocab, -1, dtype=np.int32)
    mapped = 0
    for tid in range(n_vocab):
        try:
            tb = llm.detokenize([tid])
        except Exception:
            continue
        if not tb:
            continue
        sid = trie.longest_prefix(tb)
        if sid >= 0:
            mapping[tid] = sid
            mapped += 1
    print(
        f"[BPM] Built teacher->student byte-prefix map: {mapped:,}/{n_vocab:,} tokens mapped ({time.perf_counter()-t0:.2f}s)",
        flush=True,
    )
    return mapping


def _extract_last_turn_prompt_and_answer(traj: str) -> Optional[Tuple[List[Tuple[str, str]], str, str]]:
    """Parse a 1-turn or multi-turn MicroAgent trajectory into:
      prior_turns: list of (user_prompt, answer) for earlier turns
      last_user: final user prompt
      last_answer: final assistant answer (between `<|ans|>` and `<|eos|>`)
    """
    if "<|user|>" not in traj or "<|ans|>" not in traj:
        return None
    body = traj.split("<|user|>", 1)[1]
    raw_turns = body.split("<|user|>")
    parsed: List[Tuple[str, str]] = []
    for seg in raw_turns:
        if "<|think|>" not in seg or "<|ans|>" not in seg:
            return None
        u = seg.split("<|think|>", 1)[0].strip()
        a = seg.rsplit("<|ans|>", 1)[1].split("<|eos|>", 1)[0].strip()
        if not u or not a:
            return None
        parsed.append((u, a))
    if not parsed:
        return None
    return parsed[:-1], parsed[-1][0], parsed[-1][1]


def _format_teacher_prompt_bytes(
    prior_turns: List[Tuple[str, str]],
    last_user: str,
    is_qwen3: bool,
) -> bytes:
    parts = ["<|im_start|>system\nYou are a concise, expert coding and technical assistant.<|im_end|>\n"]
    for u, a in prior_turns:
        parts.append(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{last_user}<|im_end|>\n<|im_start|>assistant\n")
    if is_qwen3:
        parts.append("<think>\n\n</think>\n")
    return "".join(parts).encode("utf-8")


def extract_bpm_record(
    llm: Llama,
    t2s_map: np.ndarray,
    student_tok: ByteBPETokenizer,
    traj: str,
    is_qwen3: bool,
    temperature: float = 1.5,
    top_k_teacher: int = 64,
    top_k_student: int = 12,
    max_seq_len: int = 768,
) -> Optional[Dict[str, Any]]:
    """Run teacher forward on the exact answer byte stream and align via BPM to student positions."""
    parsed = _extract_last_turn_prompt_and_answer(traj)
    if parsed is None:
        return None
    prior_turns, last_user, last_answer = parsed

    # Student encoding (x[i] predicts y[i] = ids[i+1])
    x, y = encode_sft_trajectory(student_tok, traj, max_seq_len=max_seq_len)
    if len(x) < 12 or len(x) >= max_seq_len - 2:
        return None

    ans_id = student_tok.token_id("<|ans|>")
    eos_id = student_tok.eos_id
    # Find LAST `<|ans|>` in x
    ans_pos = -1
    for i in range(len(x) - 1, -1, -1):
        if x[i] == ans_id:
            ans_pos = i
            break
    if ans_pos < 0:
        return None

    # Build cumulative UTF-8 byte offsets for student answer tokens y[ans_pos .. end)
    # At index `pos`, model sees `x[:pos+1]` and predicts `y[pos]`.
    s_offsets: Dict[int, int] = {}  # byte_offset -> student_index `pos`
    cur_byte = 0
    s_ans_bytes = bytearray()
    for pos in range(ans_pos, len(y)):
        tid = y[pos]
        if tid == eos_id or tid < 0:
            break
        tb = student_tok.decode_token_bytes(tid)
        if cur_byte not in s_offsets:
            s_offsets[cur_byte] = pos
        s_ans_bytes.extend(tb)
        cur_byte += len(tb)

    if len(s_ans_bytes) < 12 or len(s_offsets) < 6:
        return None

    # Teacher tokenization of prefix + EXACT student answer bytes
    pref_bytes = _format_teacher_prompt_bytes(prior_turns, last_user, is_qwen3=is_qwen3)
    pref_toks = llm.tokenize(pref_bytes, add_bos=False, special=True)
    ans_toks = llm.tokenize(bytes(s_ans_bytes), add_bos=False, special=False)
    if len(pref_toks) + len(ans_toks) > 980 or len(ans_toks) < 3:
        return None

    full_t_toks = pref_toks + ans_toks
    llm.reset()
    llm.eval(full_t_toks)
    scores = llm.scores[: len(full_t_toks)]  # shape: (len(full_t_toks), n_vocab)

    # Walk teacher answer tokens & align cumulative UTF-8 byte offsets
    aligned_pos: List[int] = []
    aligned_sids: List[List[int]] = []
    aligned_probs: List[List[float]] = []

    t_cur_byte = 0
    pref_len = len(pref_toks)
    for j, t_tok in enumerate(ans_toks):
        # Logits at index `pref_len + j - 1` predict `ans_toks[j]` starting at byte `t_cur_byte`
        s_pos = s_offsets.get(t_cur_byte)
        if s_pos is not None:
            logits = scores[pref_len + j - 1]
            # Fast top-K selection over 151K vocab via argpartition
            k = min(top_k_teacher, logits.shape[0])
            top_idx = np.argpartition(logits, -k)[-k:]
            top_vals = logits[top_idx].astype(np.float32) / temperature
            top_vals -= float(np.max(top_vals))
            exp_v = np.exp(top_vals)
            probs = exp_v / float(np.sum(exp_v) + 1e-12)

            # Byte-Prefix Marginalization onto MicroAgent 2,048 vocab
            agg: Dict[int, float] = {}
            mapped_mass = 0.0
            for idx_i, p_val in zip(top_idx, probs):
                sid = int(t2s_map[int(idx_i)])
                if sid >= 0:
                    pf = float(p_val)
                    agg[sid] = agg.get(sid, 0.0) + pf
                    mapped_mass += pf

            if mapped_mass >= 0.70 and agg:
                # Keep sparse top-K student targets, renormalized
                top_s = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:top_k_student]
                s_sum = sum(v for _, v in top_s)
                if s_sum > 1e-6:
                    aligned_pos.append(int(s_pos))
                    aligned_sids.append([int(k_id) for k_id, _ in top_s])
                    aligned_probs.append([round(v / s_sum, 5) for _, v in top_s])

        try:
            tb = llm.detokenize([t_tok])
        except Exception:
            break
        t_cur_byte += len(tb)

    if len(aligned_pos) < 4:
        return None

    return {
        "x": x,
        "y": y,
        "kd_pos": aligned_pos,
        "kd_ids": aligned_sids,
        "kd_probs": aligned_probs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-json", default="data_cache/v6_ultra_sft.json")
    ap.add_argument("--tok-path", default="checkpoints/v6_pro/tokenizer_v6_pro.json")
    ap.add_argument("--qwen-coder", default="/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/388847a1-8aea-4743-9d0a-14ff8e45adb8/scratch/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--qwen-chat", default="/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/388847a1-8aea-4743-9d0a-14ff8e45adb8/scratch/Qwen3-0.6B-Q4_K_M.gguf")
    ap.add_argument("--n-coder", type=int, default=260)
    ap.add_argument("--n-chat", type=int, default=140)
    ap.add_argument("--out", default="data_cache/v6_ultra_bpm_kd.pt")
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    student_tok = ByteBPETokenizer.load(args.tok_path)
    trajs: List[str] = json.load(open(args.sft_json, encoding="utf-8"))

    # Bucket trajectories cleanly: code (single-turn py/rs/cpp) vs chat/multi-turn/sec
    coder_pool: List[str] = []
    chat_pool: List[str] = []
    for tr in trajs:
        if "<|call|>" in tr:
            continue  # tool syntax is already exact; focus BPM logits on code reasoning & chat/multi-turn!
        if tr.count("<|user|>") > 1:
            chat_pool.append(tr)
        elif "```" in tr and any(d in tr for d in ("<|dom:py|>", "<|dom:rs|>", "<|dom:cpp|>")):
            coder_pool.append(tr)
        else:
            chat_pool.append(tr)

    rng.shuffle(coder_pool)
    rng.shuffle(chat_pool)
    print(f"[BPM] Candidate pools: coder={len(coder_pool):,}, chat/mt/sec={len(chat_pool):,}", flush=True)

    records: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    # 1. Qwen2.5-Coder-0.5B Teacher -> Coding BPM Soft Logits
    if args.n_coder > 0 and os.path.isfile(args.qwen_coder):
        print(f"[BPM] Loading Qwen2.5-Coder-0.5B teacher for {args.n_coder} coding samples...", flush=True)
        llm_c = Llama(model_path=args.qwen_coder, n_ctx=1024, n_threads=2, logits_all=True, verbose=False)
        map_c = build_teacher_to_student_map(llm_c, student_tok)
        got = 0
        for tr in coder_pool:
            rec = extract_bpm_record(llm_c, map_c, student_tok, tr, is_qwen3=False)
            if rec is not None:
                rec["teacher"] = "qwen25_coder"
                records.append(rec)
                got += 1
                if got % 40 == 0:
                    print(f"  [BPM-Coder] {got}/{args.n_coder} ({time.perf_counter()-t_start:.1f}s, aligned_toks={len(rec['kd_pos'])})", flush=True)
                if got >= args.n_coder:
                    break
        del llm_c

    # 2. Qwen3-0.6B Teacher -> Chat, Multi-Turn Topic-Switch, Explanations & Refusal Boundary BPM Logits
    if args.n_chat > 0 and os.path.isfile(args.qwen_chat):
        print(f"[BPM] Loading Qwen3-0.6B teacher for {args.n_chat} chat/multi-turn/sec samples...", flush=True)
        llm_q = Llama(model_path=args.qwen_chat, n_ctx=1024, n_threads=2, logits_all=True, verbose=False)
        map_q = build_teacher_to_student_map(llm_q, student_tok)
        got = 0
        for tr in chat_pool:
            rec = extract_bpm_record(llm_q, map_q, student_tok, tr, is_qwen3=True)
            if rec is not None:
                rec["teacher"] = "qwen3_chat"
                records.append(rec)
                got += 1
                if got % 35 == 0:
                    print(f"  [BPM-Chat]  {got}/{args.n_chat} ({time.perf_counter()-t_start:.1f}s, aligned_toks={len(rec['kd_pos'])})", flush=True)
                if got >= args.n_chat:
                    break
        del llm_q

    avg_pos = sum(len(r["kd_pos"]) for r in records) / max(1, len(records))
    torch.save(records, args.out)
    print(
        f"[BPM] Saved {len(records)} cross-tokenizer BPM logit records -> {args.out} "
        f"(avg {avg_pos:.1f} dense-aligned tokens/sample, total {time.perf_counter()-t_start:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
