#!/usr/bin/env python3
"""Train and save the custom Byte-Level BPE tokenizer (with single-digit split & agent tokens)."""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.config import get_model_preset
from microagent.data.agent_gen import generate_dataset
from microagent.data.pretrain_data import load_pretrain_corpus
from microagent.tokenizer import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom Byte-Level BPE tokenizer")
    parser.add_argument("--preset", type=str, default="cpu-micro", choices=["cpu-micro", "gpu-small", "gpu-medium"])
    parser.add_argument("--out", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    args = parser.parse_args()

    cfg = get_model_preset(args.preset)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t0 = time.perf_counter()
    print(f"[train_tokenizer] Loading pretraining text + sample agent trajectories...", flush=True)
    pretrain_txt = load_pretrain_corpus(args.cache_dir)
    # Mix in agent trajectories (upweighted 3x) so tool names & compressed plans get crisp merges
    agent_tasks = generate_dataset(split="train", counts={
        "calc": 60, "python": 60, "files": 50, "memory": 50,
        "multi_chain": 60, "error_recovery": 40, "no_tool": 25,
    }, seed=101)
    agent_txt = "\n".join(t.gold_trajectory for t in agent_tasks if t.gold_trajectory)

    tok = ByteBPETokenizer()
    tok.train([pretrain_txt, agent_txt, agent_txt, agent_txt], vocab_size=cfg.vocab_size, verbose=True)
    tok.save(args.out)

    dt = time.perf_counter() - t0
    sample = "<|bos|><|sys|>Tools: calc, python, files, memory.<|user|>Find Q3 budget and add 15%.<|think|>files->calc<|call|>files: search budget<|end_call|><|obs|>budget.txt:1: 42000<|think|>calc<|call|>calc: 42000 * 1.15<|end_call|><|obs|>48300<|think|>done<|ans|>48300<|eos|>"
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample, "Tokenizer roundtrip check failed!"
    digits = tok.encode("48300", allow_special=False)
    assert len(digits) == 5, f"Single-digit split violated: {digits}"

    print(
        f"[train_tokenizer] Done in {dt:.1f}s | vocab_size={tok.vocab_size} | "
        f"sample compression: {len(sample)} chars -> {len(ids)} tokens ({len(sample)/len(ids):.2f} chars/tok)",
        flush=True,
    )
    print(f"[train_tokenizer] Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
