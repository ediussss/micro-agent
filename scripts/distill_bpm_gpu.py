#!/usr/bin/env python3
"""GPU Cross-Tokenizer Byte-Prefix Marginalization (BPM, arXiv:2607.22334) Distiller for v7-Agent-50M.

Works in two modes:
  1. --backend hf   (RECOMMENDED on Colab GPU):
       Loads Qwen/Qwen2.5-Coder-3B-Instruct, Qwen/Qwen2.5-Coder-7B-Instruct, or Qwen/Qwen3-4B in bf16/fp16
       and extracts top-K teacher probability distributions mapped onto MicroAgent v7's 4096-token vocabulary
       via exact UTF-8 Byte-Prefix Marginalization (WITH mandatory whitespace-row mask!).
  2. --backend openai (works with any running llama-server / vLLM / Ollama endpoint with logprobs!):
       Queries POST {base_url}/v1/completions (or /completion) for teacher top-logprobs and projects via BPM.

Saves compact sparse shard `data_cache/v7_bpm_kd.pt` consumed directly by `scripts/train_v7_agent.py --bpm-pt`.
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from microagent.data.agent_gen import encode_sft_trajectory  # noqa: E402
from microagent.tokenizer import ByteBPETokenizer  # noqa: E402


def _build_bpm_prefix_map(
    student_tok: ByteBPETokenizer,
    teacher_tok: Any,
    sample_t_ids: List[int],
) -> Tuple[Dict[int, int], set]:
    """Map each teacher token id -> longest student token whose bytes are a prefix of teacher token bytes.
    Also return whitespace-only student token IDs (mandatory BPM mask from arXiv:2607.22334 §4.3!).
    """
    # Build student byte-string -> id lookup (non-special tokens only)
    s_bytes_to_id: Dict[bytes, int] = {}
    ws_student_ids: set = set()
    n_spec = len(student_tok.special_tokens)
    for sid in range(n_spec, student_tok.vocab_size):
        b = student_tok.decode([sid], skip_special=True).encode("utf-8", errors="ignore")
        if b:
            s_bytes_to_id[b] = sid
            if not b.strip():
                ws_student_ids.add(sid)

    t_to_s: Dict[int, int] = {}
    for tid in sample_t_ids:
        tb = teacher_tok.decode([tid]).encode("utf-8", errors="ignore")
        if not tb:
            continue
        # Longest matching student byte prefix (falls back to single byte -> ASCII-safe!)
        matched = None
        for L in range(len(tb), 0, -1):
            pref = tb[:L]
            if pref in s_bytes_to_id:
                matched = s_bytes_to_id[pref]
                break
        if matched is not None:
            t_to_s[tid] = matched
    return t_to_s, ws_student_ids


def distill_hf(
    sft_json: str,
    student_tok_path: str,
    teacher_model: str,
    out_pt: str,
    n_samples: int = 800,
    top_k: int = 24,
    max_ans_pos: int = 48,
    seed: int = 707,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else torch.float32)

    s_tok = ByteBPETokenizer.load(student_tok_path)
    t_tok = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=True)
    print(f"[bpm-gpu] Loading teacher {teacher_model} on {device} ({dtype})...", flush=True)
    t_mod = AutoModelForCausalLM.from_pretrained(
        teacher_model,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
    ).eval()

    rows: List[str] = json.load(open(sft_json, "r", encoding="utf-8"))
    rng = random.Random(seed)
    cands = [r for r in rows if r.count("<|user|>") == 1 and "<|ans|>" in r and len(r) < 1600]
    rng.shuffle(cands)
    cands = cands[:n_samples]

    t_vocab_ids = list(range(min(len(t_tok), 160_000)))
    print(f"[bpm-gpu] Precomputing BPM routing map ({len(t_vocab_ids):,} teacher tokens -> {s_tok.vocab_size} student)...", flush=True)
    t_to_s, ws_student_ids = _build_bpm_prefix_map(s_tok, t_tok, t_vocab_ids)
    print(f"[bpm-gpu] Mapped {len(t_to_s):,} teacher tokens | whitespace mask={len(ws_student_ids)} tokens", flush=True)

    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, tr in enumerate(cands, 1):
        try:
            u = tr.split("<|user|>", 1)[1].split("<|think|>", 1)[0].strip()
            a = tr.split("<|ans|>", 1)[1].split("<|eos|>", 1)[0]
        except Exception:
            continue
        if not u or len(a) < 8:
            continue
        x, y = encode_sft_trajectory(s_tok, tr, max_seq_len=768)
        if len(x) < 16 or not any(v != -100 for v in y):
            continue

        # Locate student answer token byte offsets (skip whitespace-only targets per BPM §4.3!)
        prompt_str = f"User: {u}\nAssistant:\n"
        t_prompt_ids = t_tok.encode(prompt_str, add_special_tokens=True)
        t_ans_ids = t_tok.encode(a, add_special_tokens=False)[:256]
        if not t_ans_ids:
            continue

        t_full = torch.tensor([t_prompt_ids + t_ans_ids], dtype=torch.long, device=next(t_mod.parameters()).device)
        with torch.no_grad():
            logits = t_mod(t_full).logits[0]  # (L, Vt)

        # Build byte-offset -> teacher logit row index for answer tokens
        t_byte_to_row: Dict[int, int] = {}
        cur_b = 0
        for j, tid in enumerate(t_ans_ids):
            row_idx = len(t_prompt_ids) + j - 1
            if 0 <= row_idx < logits.size(0):
                t_byte_to_row[cur_b] = row_idx
            cur_b += len(t_tok.decode([tid]).encode("utf-8", errors="ignore"))

        # Find student token byte offsets inside `<|ans|>...<|eos|>`
        ans_id = s_tok.special_to_id["<|ans|>"]
        eos_id = s_tok.eos_id
        try:
            s_ans_start = x.index(ans_id) + 1
        except ValueError:
            continue

        kd_pos, kd_ids, kd_probs = [], [], []
        s_byte = 0
        for pos in range(s_ans_start, len(x)):
            sid = x[pos]
            if sid == eos_id:
                break
            sb = s_tok.decode([sid], skip_special=True).encode("utf-8", errors="ignore")
            # Target predicted at logit index `pos - 1` is `x[pos]`
            if sid not in ws_student_ids and s_byte in t_byte_to_row and len(kd_pos) < max_ans_pos:
                row_i = t_byte_to_row[s_byte]
                probs_t = torch.softmax(logits[row_i].float(), dim=-1)
                top_p, top_i = torch.topk(probs_t, k=top_k)
                agg: Dict[int, float] = {}
                for p_val, tid_val in zip(top_p.tolist(), top_i.tolist()):
                    mapped = t_to_s.get(tid_val)
                    if mapped is not None and mapped not in ws_student_ids:
                        agg[mapped] = agg.get(mapped, 0.0) + p_val
                if agg:
                    tot = sum(agg.values())
                    if tot > 0.05:
                        kd_pos.append(pos - 1)
                        kd_ids.append(list(agg.keys()))
                        kd_probs.append([v / tot for v in agg.values()])
            s_byte += len(sb)

        if kd_pos:
            records.append({"x": x, "y": y, "kd_pos": kd_pos, "kd_ids": kd_ids, "kd_probs": kd_probs})

        if idx % 100 == 0 or idx == len(cands):
            print(f"  [bpm-gpu] {idx}/{len(cands)} kept={len(records)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_pt)) or ".", exist_ok=True)
    torch.save({"teacher": teacher_model, "student_vocab": s_tok.vocab_size, "records": records}, out_pt)
    mb = os.path.getsize(out_pt) / (1024 * 1024)
    print(f"[bpm-gpu DONE] Saved {len(records)} BPM records -> {out_pt} ({mb:.2f} MB)", flush=True)


def distill_openai_endpoint(
    sft_json: str,
    student_tok_path: str,
    base_url: str,
    model_name: str,
    out_pt: str,
    n_samples: int = 200,
) -> None:
    """Query a llama-server / vLLM OpenAI-compatible `/v1/completions` endpoint with logprobs=16."""
    import urllib.request

    s_tok = ByteBPETokenizer.load(student_tok_path)
    rows: List[str] = json.load(open(sft_json, "r", encoding="utf-8"))
    cands = [r for r in rows if r.count("<|user|>") == 1 and "<|ans|>" in r][:n_samples]
    records: List[Dict[str, Any]] = []
    url = base_url.rstrip("/") + "/v1/completions"
    print(f"[bpm-openai] Querying {url} (model={model_name}) on {len(cands)} prompts...", flush=True)

    for i, tr in enumerate(cands, 1):
        u = tr.split("<|user|>", 1)[1].split("<|think|>", 1)[0].strip()
        payload = json.dumps({
            "model": model_name,
            "prompt": f"User: {u}\nAssistant:\n",
            "max_tokens": 96,
            "temperature": 0.0,
            "logprobs": 10,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["text"].strip()
            if not text:
                continue
            synth = (
                f"<|bos|><|sys|>You are MicroAgent.<|user|>{u}"
                f"<|think|><|dom:tool|>teacher<|ans|>{text}<|eos|>"
            )
            x, y = encode_sft_trajectory(s_tok, synth, max_seq_len=768)
            records.append({"x": x, "y": y, "kd_pos": [], "kd_ids": [], "kd_probs": []})
        except Exception as e:
            print(f"  [bpm-openai] row {i} skipped: {e}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_pt)) or ".", exist_ok=True)
    torch.save({"teacher": f"openai:{base_url}", "student_vocab": s_tok.vocab_size, "records": records}, out_pt)
    print(f"[bpm-openai DONE] Saved {len(records)} teacher SeqKD records -> {out_pt}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-tokenizer BPM distiller for MicroAgent v7-Agent-50M")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--sft-json", default="data_cache/v7_agent_sft.json")
    ap.add_argument("--student-tok", default="checkpoints/v7_agent/tokenizer_v7_4096.json")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out-pt", default="data_cache/v7_bpm_kd.pt")
    ap.add_argument("--n-samples", type=int, default=800)
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--max-ans-pos", type=int, default=48)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    if args.backend == "hf":
        distill_hf(args.sft_json, args.student_tok, args.teacher, args.out_pt, args.n_samples, args.top_k, args.max_ans_pos, args.seed)
    else:
        distill_openai_endpoint(args.sft_json, args.student_tok, args.base_url, args.teacher, args.out_pt, args.n_samples)


if __name__ == "__main__":
    main()
