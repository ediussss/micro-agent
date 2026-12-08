# `micro-agent`: Ultra-Optimized From-Scratch Small AI Agent

A **fast, smart, and tiny** multi-tool AI agent built completely from scratch in PyTorch—packing **10 effective Transformer layers** of reasoning depth and a **Differentiable Pointer-Copy Head** into **~1.40M unique parameters (~1.4 MB INT8)** trained end-to-end on CPU, with GPU-ready scaling presets (`11.8M` and `37.8M`) in the exact same codebase.

## Key Optimizations
- **Recurrent Depth (`1 + 4×2 + 1`)**: 6 unique Transformer blocks looped into **10 effective reasoning layers** (36% smaller weights than a dense 10-layer model), with learned per-loop step conditioning and dedicated per-execution-step KV-cache slots.
- **Value Residual Connections**: Layer-0 `V` projections skip-connect into every deeper layer via learned sigmoid gates—preserving exact numbers, filenames, and keys for just 10 extra scalar parameters.
- **Differentiable Pointer-Copy Head (`+16.6K` params)**: Content-addressed copy attention gate ($P_{\text{final}} = (1-g_t)P_{\text{vocab}} + g_t P_{\text{copy}}$) that copies arbitrary unseen filenames, memory keys, numbers, and `<|obs|>` tool outputs verbatim without being bottlenecked by a 128-dim embedding table.
- **Modern Micro-Core**: RoPE, RMSNorm, QK-Norm, SwiGLU, Grouped-Query Attention (GQA), tied token embeddings, and fused `scaled_dot_product_attention`.
- **Custom Byte-Level BPE (`1,536` vocab)**: Pure-Python lossless BPE with **single-digit splitting** (`0–9` never merged) and dedicated single-token agent primitives (`<|think|>`, `<|call|>`, `<|end_call|>`, `<|obs|>`, `<|ans|>`).
- **Compressed Symbolic Thoughts**: Ultra-short plans (`files->calc->mem`, ~4–6 tokens instead of 25–30) cutting latency and context bloat by ~3×.
- **Hybrid Muon + AdamW Optimizer**: Newton-Schulz orthogonalized momentum on 2D hidden matrices + AdamW on embeddings/norms/gates for faster convergence.
- **3-Stage Training Curriculum**:
  1. **Mini Pretrain**: Clean English (TinyStories slice) + Python standard library code.
  2. **Compositional Agent SFT**: Real-tool-grounded single-tool, 2–3 step multi-tool chain, error-recovery, and direct no-tool trajectories with strict loss masking (`-100` on `<|sys|>`, `<|user|>`, `<|obs|>`).
  3. **Verifier-Guided RFT + STE INT8 QAT**: Live rollouts against sandboxed tools, collecting verified winners + failure-driven repairs while training directly on the per-channel INT8 grid.
- **Fast Sandboxed Runtime**: Static system-prompt KV prefix caching, incremental multi-turn KV-cache, FSM constrained decoding with tool-prefix trie & batched forced-token fast-forwarding, and ~1.5 MB packed INT8 export.

## Quick Start

```bash
# 1. Run unit tests (BPE, Recurrent-Depth KVCache parity, Muon, QAT/INT8, sandbox, FSM)
python3 tests/test_core.py

# 2. Train custom Byte-Level BPE tokenizer
python3 scripts/train_tokenizer.py --preset cpu-micro

# 3. Run full 3-stage training (Pretrain -> Agent SFT -> Verifier RFT + INT8 QAT)
python3 scripts/train_all.py --preset cpu-micro

# 4. Run held-out benchmark & ablation suite (7 categories, SFT vs RFT, FSM, FP32 vs INT8)
python3 scripts/benchmark.py

# 5. Chat interactively in Python
python3 scripts/chat.py --checkpoint checkpoints/micro_agent_int8.pt --workspace workspace_sample

# 6. Export to self-contained .magent binary (1.38 MB INT8 & 0.77 MB INT4 Q4_0) and build Pure Rust AVX2 runtime
python3 scripts/export_magent.py
RUSTFLAGS="-C target-cpu=native" cargo build --release --manifest-path rust/Cargo.toml

# 7. Chat at ~1,400-1,800 tok/s (~5 MB RAM, ~2 ms boot, 574 KB binary!)
./rust/target/release/microagent chat --model checkpoints/micro_agent_i8.magent --workspace workspace_sample

# 8. Verify PyTorch<->Rust parity and benchmark Rust INT8 / INT4 vs PyTorch
python3 scripts/benchmark_rust.py
```

## Scaling Up on GPU
The exact same scripts automatically enable `bfloat16` AMP on CUDA:

```bash
# ~11.8M unique params (16 effective layers, 4k vocab, 1024 ctx) — single T4 / RTX
python3 scripts/train_tokenizer.py --preset gpu-small
python3 scripts/train_all.py --preset gpu-small --device cuda --pretrain-steps 4000 --sft-steps 3000 --rft-steps 1000 --batch-size 64

# ~37.8M unique params (20 effective layers, 8k vocab, 2048 ctx) — single A10 / A100
python3 scripts/train_tokenizer.py --preset gpu-medium
python3 scripts/train_all.py --preset gpu-medium --device cuda --pretrain-steps 10000 --sft-steps 5000 --rft-steps 1500 --batch-size 64
```

## MicroAgent v6-Pro Ultra (`INT8`-Only, Path A)

`MicroAgent v6-Pro Ultra` keeps the exact **8.13M total / 2.35M active parameter** (`8.28 MiB` `INT8`-only `MAGENT03` binary, `13.04 MB` peak 2K RSS) architecture — running **2,469 tok/s short-ctx** and **877.8 tok/s at 2K context** (`prefill=1,600`) on a 2-core Xeon CPU (`~640 tok/s` on ARM64 mobile) — and upgrades real-world chat, multi-turn robustness, safety calibration, and unseen coding via **Path A**:

- **Architecture (`microagent/model.py`, `rust/src/runtime.rs`)**: `1+12` ReLU² DeepSeekMoE, `O(1)` DeepSeek Engram N-gram memory, Gemma-3 Hybrid Local (`W=256`) / Global (`2048`) Attention, `2,048`-vocab Code-ASCII BPE, and bit-exact Rollout Routing Replay (`R3`) + Rust `forced_prefix` hooks.
- **Self-Training Engine v3 (`scripts/self_learn_v3.py`, `microagent/data/azr_factory.py`)**: Pure on-policy `GSPO + CISPO` with `R3`, frozen MoE routers & Engram tables, symmetric `INT8-QAT` Dual-Anchor KL, Diff-Localized Fork Credit, Privileged `SDPO`, leak-free procedural `AZR-Synth` / `AZR-Mutate`, and Automatic Model Soup (`395.67 → 404.38`).
- **Path A Ultra Upgrade (`microagent/data/v6_ultra_data.py`, `scripts/distill_bpm_qwen.py`, `scripts/train_v6_ultra.py`, `scripts/eval_realworld_chat.py`)**:
  - Continued WSD pretraining on fresh KodCode / RLVR-Rust / RLVR-C++17 / SimpleWiki / GSM8K / SciQ (`val 3.399 → 2.158`, `-71.1%` PPL).
  - Strictly leak-free de-poisoned SFT & Precision Polish (`0` overlaps across all 249 eval prompts): removes `134×` sandbox duplication, balances `<|dom:sec|>`, routes non-code English chat through native `<|dom:tool|>direct`, adds 3:1 safe-vs-unsafe C++/Rust/Python calibration, natural/slang math, and cross-domain `<|eos|><|user|>` multi-turn KV dialogues.
  - **Cross-Tokenizer Byte-Prefix Marginalized (`BPM`) Dense Logit Distillation** from local `Qwen2.5-Coder-0.5B` & `Qwen3-0.6B` teachers + Native 2K replay + STE `INT8-QAT` + `TailEMA` + Joint Pareto Weight-Space Model Soup (`0.90·U3d + 0.10·U3b`).
- **Verified Live Results (Strict Greedy `pass@1`)**:
  - **184-task Promotion Gate**: `404.38 (v3) → 405.15 (Ultra)` (`Core 41/42`, `Native 2K 20/20`, `OOD Stress 11/12`, `HeldOut-Gate 4/60`).
  - **Hardened Real-World-59 Phone Stress (`scripts/eval_realworld_chat.py`)**: `31/59 (52.5%) → 52/59 (88.1%, +35.6 pp)` — **`10/10` Benign Demos (`0` false refusals)**, **`4/4` True Malware Refusals**, **`0` AppSec bleeds**, **`20/21` (`5/6` convs) Cross-Domain Topic Switching**, **`8/8` (`4/4` convs) Multi-Turn Follow-Ups**, **`6/6` Natural/Slang Math**.
  - **152-task Same-CPU Head-to-Head**: `83/152 (54.6%)` overall (`70/132` Short-Context beating `v5-2K`, `Qwen2.5-Coder-0.5B`, and `Qwen3-0.6B`; `21/22 = 95.5%` Cybersecurity; `24/30 = 80.0%` MBPP AST; **`3/60` Greedy Zero-Shot Pass@1** with **`C++17 2/15` tying both Qwen models**; `13/20` unseen seed-98765 2K H2H tying `Qwen2.5-Coder-0.5B` at `45.5×` speed).
  - **Opt-In Test-Time Compute (`--verify`, 100% test-free compiler/AST check)**: lifts HeldOut-60 from `29/60 → 36/60` valid/compiling (`MBPP 29/30`, `Rust 4/15`, `C++17 3/15`) and **`3/60 → 4/60` passing (`C++17 3/15 = 20.0%`, beating both greedy Qwen models)** at `570.6 ms` avg.

```bash
# Build leak-free Path A datasets & run Real-World-59 stress eval
python3 -m microagent.data.v6_ultra_data --precision-polish
python3 scripts/eval_realworld_chat.py --model checkpoints/v6_pro/micro_agent_v6_pro_best_i8.magent --verbose

# Chat with the promoted v6-Pro Ultra INT8 champion
./rust/target/release/microagent chat --model checkpoints/v6_pro/micro_agent_v6_pro_best_i8.magent --workspace workspace_sample
```


