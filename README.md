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

## MicroAgent v6-Pro & Self-Training Engine v3 (`INT8`-Only)

`MicroAgent v6-Pro` scales to **8.13M total / 2.35M active parameters** (`8.28 MiB` `INT8`-only `MAGENT03` binary, `13.04 MB` peak 2K RSS) while running **791.1 tok/s at 2K context** (`prefill=1,600`) on a 2-core Xeon CPU:

- **Architecture (`microagent/model.py`, `rust/src/runtime.rs`)**: `1+12` ReLU² DeepSeekMoE, `O(1)` DeepSeek Engram N-gram memory, Gemma-3 Hybrid Local (`W=256`) / Global (`2048`) Attention, `2,048`-vocab Code-ASCII BPE, and bit-exact Rollout Routing Replay (`R3`) + Rust `forced_prefix` hooks.
- **Self-Training Engine v3 (`scripts/self_learn_v3.py`, `microagent/data/azr_factory.py`)**: Pure on-policy `GSPO + CISPO` with `R3`, frozen MoE routers & Engram tables, symmetric `INT8-QAT` Dual-Anchor KL, Diff-Localized Fork Credit, Privileged `SDPO`, leak-free procedural `AZR-Synth` / `AZR-Mutate` + diagnostic compiler verifiers, Specialist RLVR (`--focus`), and 4-point Automatic Model Soup.
- **Verified Live Results (Strict Greedy `pass@1`)**:
  - **184-task Promotion Gate**: `395.67 → 404.38` (**Triple 100%**: `Core 42/42`, `OOD Tool Stress 12/12`, `Native 2K 20/20`).
  - **152-task Same-CPU Head-to-Head**: `86/152 (56.6%)` overall (`70/132` Short-Context, `26/26` Core Coding, `11/12` Unseen Phrasing Code, `12/12` OOD Tool Stress), outperforming `v5-512` (`71/152`), `Qwen2.5-Coder-0.5B` (`70/152`), and `Qwen3-0.6B` (`62/152`).
  - **Opt-In Test-Time Compute (`--verify`, 100% test-free compiler/AST check)**: lifts HeldOut-60 valid/compiling code from `26/60 → 38/60` (`MBPP 30/30` AST, `Rust 4/15`, `C++17 4/15`) at `565.9 ms` avg.

```bash
# Run Self-Training Engine v3 (e.g., tools-focused specialist round with auto-soup)
python3 scripts/self_learn_v3.py --start-gen 1 --gens 1 --focus tools

# Chat with the promoted v6-Pro INT8 champion
./rust/target/release/microagent chat --model checkpoints/v6_pro/micro_agent_v6_pro_best_i8.magent --workspace workspace_sample
```

