"""Model and training configurations with CPU-micro and GPU scaling presets."""

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class ModelConfig:
    """Configuration for MicroAgentLM (v2 SwiGLU + v3 Apex Canon/GatedAttn/ReLU2/MTP)."""

    name: str = "cpu-micro"
    vocab_size: int = 1536
    max_seq_len: int = 384
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 384
    # Recurrent Depth layout: prelude + (recurrent * n_loops) + coda
    prelude_layers: int = 1
    recurrent_layers: int = 4
    n_loops: int = 2
    coda_layers: int = 1
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_weights: bool = True
    use_qk_norm: bool = True
    use_value_residual: bool = True
    use_pointer_copy: bool = True
    copy_dim: int = 64
    special_token_cutoff: int = 10
    use_qat: bool = False
    # --- v3 Frontier Architecture Switches (defaults keep v2 checkpoints 100% compatible) ---
    ffn_type: str = "swiglu"            # "swiglu" or "relu2"
    use_canon: bool = False             # Allen-Zhu NeurIPS 2025 Canon-A & Canon-C (k=4 depthwise conv)
    canon_kernel: int = 4
    use_gated_attn: bool = False        # Qiu et al. NeurIPS 2025 Best Paper per-head SDPA sigmoid gate
    use_norm_vr: bool = False           # IMU-1 Normalized Value Residual
    use_x0_skip: bool = False           # Modded-NanoGPT x0 embedding residual anchor
    use_depth_norm_scale: bool = False  # Sun et al. 2025 1/sqrt(exec_step+1) norm scaling
    use_mtp: bool = False               # DeepSeek-V3 / Qwen4 t+2 auxiliary Multi-Token Prediction head
    use_z_loss: bool = False            # PaLM / IMU-1 logit Z-loss regularization (1e-4)
    # --- v6-Pro Frontier Breakthrough Switches (defaults keep v1-v5 checkpoints 100% compatible) ---
    use_moe: bool = False               # Fine-Grained ReLU^2 DeepSeekMoE (shared + Top-K routed)
    n_routed_experts: int = 12
    n_active_experts: int = 2
    d_shared_ff: int = 256
    d_expert_ff: int = 192
    use_engram: bool = False            # DeepSeek Engram O(1) 2/3-gram conditional memory lookup
    engram_exec_steps: tuple = (0, 7)
    engram_buckets: int = 5441          # Prime bucket count per hash head
    engram_heads: int = 4               # Hash heads per n-gram order (2 orders x 4 = 8 heads)
    engram_dim: int = 24                # Per-head dim (8 x 24 = 192 == d_model)
    local_window: int = 0               # 0 = all global; >0 = Gemma-3 Hybrid SWA local window
    local_rope_theta: float = 10000.0   # Local sliding-window RoPE base frequency
    global_exec_steps: tuple = ()       # Execution steps using full 2K global attention
    # --- v7-Agent LoopMoE Information Flow Switches (arXiv:2611.34276, default False for v1-v6.1 compat) ---
    use_loop_fusion: bool = False       # Gated inner-loop state fusion + Prelude->Coda cross-stage residual

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def n_unique_layers(self) -> int:
        return self.prelude_layers + self.recurrent_layers + self.coda_layers

    @property
    def n_effective_layers(self) -> int:
        return self.prelude_layers + self.recurrent_layers * self.n_loops + self.coda_layers

    def is_global_step(self, exec_step: int) -> bool:
        if self.local_window <= 0:
            return True
        return exec_step in self.global_exec_steps

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["engram_exec_steps"] = list(self.engram_exec_steps)
        d["global_exec_steps"] = list(self.global_exec_steps)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "engram_exec_steps" in valid and isinstance(valid["engram_exec_steps"], list):
            valid["engram_exec_steps"] = tuple(int(x) for x in valid["engram_exec_steps"])
        if "global_exec_steps" in valid and isinstance(valid["global_exec_steps"], list):
            valid["global_exec_steps"] = tuple(int(x) for x in valid["global_exec_steps"])
        return cls(**valid)


@dataclass
class TrainConfig:
    """3-stage curriculum training configuration (Pretrain -> Agent SFT -> RFT + QAT)."""

    preset: str = "cpu-micro-v3"
    seed: int = 42
    # Stage 1: Mini Pretrain
    pretrain_steps: int = 600
    pretrain_batch_size: int = 12
    pretrain_seq_len: int = 160
    pretrain_muon_lr: float = 0.025
    pretrain_adam_lr: float = 3e-3
    # Stage 2: Compositional Agent SFT (loss-masked)
    sft_steps: int = 1100
    sft_batch_size: int = 12
    sft_seq_len: int = 288
    sft_muon_lr: float = 0.022
    sft_adam_lr: float = 2.2e-3
    # Stage 3: Verifier-Guided RFT + INT8/INT4 QAT
    rft_rollout_tasks: int = 160
    rft_steps: int = 320
    rft_batch_size: int = 12
    rft_seq_len: int = 288
    rft_muon_lr: float = 0.008
    rft_adam_lr: float = 8e-4
    # Shared optimization hyperparameters
    grad_accum_steps: int = 1
    weight_decay: float = 0.015
    grad_clip: float = 1.0
    warmup_ratio: float = 0.08
    eval_interval: int = 100
    use_amp: bool = False  # Automatically enabled on CUDA bfloat16 for GPU presets


PRESETS: Dict[str, ModelConfig] = {
    # v2 legacy preset (~1.40M unique, 10 eff. layers, SwiGLU)
    "cpu-micro": ModelConfig(
        name="cpu-micro",
        vocab_size=1536,
        max_seq_len=384,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        prelude_layers=1,
        recurrent_layers=4,
        n_loops=2,
        coda_layers=1,
        copy_dim=64,
        dropout=0.0,
    ),
    # v3 Apex preset (~1.81M unique / 2.70M eff. params, 8 eff. layers, d=192 AVX2-pinned,
    # ReLU^2 512 with >70% exact zeros, Canon-A/C, Per-Head Gated Attn, Norm-VR, x0-Skip, MTP)
    # Ablation winner: -52.3% val loss vs v2 at identical 2.43 sparse MFLOPs/tok (~1.8 MB INT8 / ~1.0 MB Q4_0)
    "cpu-micro-v3": ModelConfig(
        name="cpu-micro-v3",
        vocab_size=1536,
        max_seq_len=384,
        d_model=192,
        n_heads=6,
        n_kv_heads=2,
        d_ff=512,
        prelude_layers=1,
        recurrent_layers=3,
        n_loops=2,
        coda_layers=1,
        copy_dim=64,
        dropout=0.0,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
    ),
    # v4 Omni preset (~2.40M unique / 3.59M eff. params, d=192 AVX2-pinned, d_ff=768 Sparse ReLU^2
    # for +50% factual knowledge & coding memory at ~78% exact zeros, vocab=2048, max_seq_len=512,
    # ~1.38 MB Native Q4_0 / ~2.41 MB INT8, trained on 8 real free HF datasets + live tools!)
    "cpu-micro-v4": ModelConfig(
        name="cpu-micro-v4",
        vocab_size=2048,
        max_seq_len=512,
        d_model=192,
        n_heads=6,
        n_kv_heads=2,
        d_ff=768,
        prelude_layers=1,
        recurrent_layers=3,
        n_loops=2,
        coda_layers=1,
        copy_dim=64,
        dropout=0.0,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
    ),
    # v5-EN Compact English-Only CyberCode (~2.01M unique / 3.00M eff. params):
    # English-only ASCII-97 BPE (vocab=1280, strips all 159 dead non-English/control bytes -> -37.5% lm_head!)
    # + d_ff=640 Sparse ReLU^2 (~72% exact zeros) -> ~1.14 MB Native Q4_0 / ~2.00 MB INT8 & ~2,750+ tok/s!
    "cpu-micro-v5-en": ModelConfig(
        name="cpu-micro-v5-en",
        vocab_size=1280,
        max_seq_len=512,
        d_model=192,
        n_heads=6,
        n_kv_heads=2,
        d_ff=640,
        prelude_layers=1,
        recurrent_layers=3,
        n_loops=2,
        coda_layers=1,
        copy_dim=64,
        dropout=0.0,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
    ),
    # v5-EN-2K Long-Context English-Only CyberCode (~2.01M unique / 3.05M eff., +0 weight bytes!):
    # 4x context window (512 -> 2,048 tokens) with ABF RoPE scaling (rope_theta=50,000.0) + FP16 KV cache.
    "cpu-micro-v5-en-2k": ModelConfig(
        name="cpu-micro-v5-en-2k",
        vocab_size=1280,
        max_seq_len=2048,
        d_model=192,
        n_heads=6,
        n_kv_heads=2,
        d_ff=640,
        prelude_layers=1,
        recurrent_layers=3,
        n_loops=2,
        coda_layers=1,
        rope_theta=50000.0,
        copy_dim=64,
        dropout=0.0,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
    ),
    # v6-Pro Frontier Edge Agent (~8.09M unique INT8 / ~2.15M active per token, strictly NO Q4_0):
    # All 4 breakthroughs: Fine-Grained ReLU^2 DeepSeekMoE (1x256 shared + 12x192 Top-2 = 640 active),
    # DeepSeek Engram O(1) 2/3-gram conditional memory (2 layers x 8 heads x 5441 x 24),
    # Code-ASCII 2,048 BPE (+6 <|dom:*|> tags), and Gemma-3 Hybrid 4-Local (W=256) / 4-Global (2K) Attn!
    "cpu-micro-v6-pro": ModelConfig(
        name="cpu-micro-v6-pro",
        vocab_size=2048,
        max_seq_len=2048,
        d_model=192,
        n_heads=6,
        n_kv_heads=2,
        d_ff=640,
        prelude_layers=1,
        recurrent_layers=3,
        n_loops=2,
        coda_layers=1,
        rope_theta=50000.0,
        copy_dim=64,
        special_token_cutoff=16,
        dropout=0.0,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
        use_moe=True,
        n_routed_experts=12,
        n_active_experts=2,
        d_shared_ff=256,
        d_expert_ff=192,
        use_engram=True,
        engram_exec_steps=(0, 7),
        engram_buckets=5441,
        engram_heads=4,
        engram_dim=24,
        local_window=256,
        local_rope_theta=10000.0,
        global_exec_steps=(1, 3, 5, 7),
    ),
    # v7-Edge Scaled Frontier Agent (~35.4M unique INT8 / ~6.7M active per token, strictly NO Q4_0):
    # 2x width (d=384, head_dim=64), 10 eff. layers (1 prelude + 4x2 recurrent + 1 coda),
    # DeepSeekMoE (1x384 shared + 12x384 Top-2 = 1152 active FFN), Engram 2x(8x10883x48),
    # Gemma-3 Hybrid 5-Local (W=256) / 5-Global (2K) Attn, Code-ASCII 2048 BPE.
    # Train on GPU (CUDA bf16 AMP) via scripts/train_v7_edge.py; deploys as ~34 MiB MAGENT03 INT8.
    "v7-edge": ModelConfig(
        name="v7-edge",
        vocab_size=2048,
        max_seq_len=2048,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1024,
        prelude_layers=1,
        recurrent_layers=4,
        n_loops=2,
        coda_layers=1,
        rope_theta=50000.0,
        copy_dim=64,
        special_token_cutoff=16,
        dropout=0.05,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
        use_moe=True,
        n_routed_experts=12,
        n_active_experts=2,
        d_shared_ff=384,
        d_expert_ff=384,
        use_engram=True,
        engram_exec_steps=(0, 9),
        engram_buckets=10883,
        engram_heads=4,
        engram_dim=48,
        local_window=256,
        local_rope_theta=10000.0,
        global_exec_steps=(1, 3, 5, 7, 9),
    ),
    # v7-Agent-50M Core30 Frontier Edge Agent (~49.5M unique INT8 / ~10.7M active compute, strictly NO Q4_0):
    # Optimal LoopMoE topology (arXiv:2611.34276): 2 prelude + 3x2 shared core (30%!) + 2 coda = 10 eff layers,
    # Gated inner-loop state fusion + Prelude->Coda cross-stage residual (MAGENT04),
    # DeepSeekMoE 1x384 shared + 16x384 Top-2 routed, Engram 2x(8x12007x48) (~23% of sparse, arXiv:2601.07372),
    # Gemma-3 Hybrid 5-Local (W=256) / 5-Global (2K) Attn, Code-ASCII 4096 BPE (~20-30% shorter C++/Rust).
    "v7-agent-50m": ModelConfig(
        name="v7-agent-50m",
        vocab_size=4096,
        max_seq_len=2048,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1024,
        prelude_layers=2,
        recurrent_layers=3,
        n_loops=2,
        coda_layers=2,
        rope_theta=50000.0,
        copy_dim=64,
        special_token_cutoff=16,
        dropout=0.05,
        ffn_type="relu2",
        use_canon=True,
        canon_kernel=4,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
        use_moe=True,
        n_routed_experts=16,
        n_active_experts=2,
        d_shared_ff=384,
        d_expert_ff=384,
        use_engram=True,
        engram_exec_steps=(0, 9),
        engram_buckets=12007,
        engram_heads=4,
        engram_dim=48,
        local_window=256,
        local_rope_theta=10000.0,
        global_exec_steps=(1, 3, 5, 7, 9),
        use_loop_fusion=True,
    ),
    # ~11.8M unique params, 16 effective layers — single T4/RTX GPU
    "gpu-small": ModelConfig(
        name="gpu-small",
        vocab_size=4096,
        max_seq_len=1024,
        d_model=320,
        n_heads=10,
        n_kv_heads=2,
        d_ff=1024,
        prelude_layers=2,
        recurrent_layers=6,
        n_loops=2,
        coda_layers=2,
        copy_dim=128,
        dropout=0.05,
        ffn_type="relu2",
        use_canon=True,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
    ),
    # ~37.8M unique params, 20 effective layers — single A10/A100 GPU
    "gpu-medium": ModelConfig(
        name="gpu-medium",
        vocab_size=8192,
        max_seq_len=2048,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1536,
        prelude_layers=2,
        recurrent_layers=8,
        n_loops=2,
        coda_layers=2,
        copy_dim=128,
        dropout=0.05,
        ffn_type="relu2",
        use_canon=True,
        use_gated_attn=True,
        use_norm_vr=True,
        use_x0_skip=True,
        use_depth_norm_scale=True,
        use_mtp=True,
        use_z_loss=True,
    ),
}


def get_model_preset(name: str) -> ModelConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    return ModelConfig(**asdict(PRESETS[name]))
