"""Model and training configurations with CPU-micro and GPU scaling presets."""

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class ModelConfig:
    """Configuration for MicroAgentLM (Recurrent Depth + Value Residuals + GQA + SwiGLU)."""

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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class TrainConfig:
    """3-stage curriculum training configuration (Pretrain -> Agent SFT -> RFT + QAT)."""

    preset: str = "cpu-micro"
    seed: int = 42
    # Stage 1: Mini Pretrain
    pretrain_steps: int = 350
    pretrain_batch_size: int = 12
    pretrain_seq_len: int = 128
    pretrain_muon_lr: float = 0.025
    pretrain_adam_lr: float = 3e-3
    # Stage 2: Compositional Agent SFT (loss-masked)
    sft_steps: int = 650
    sft_batch_size: int = 12
    sft_seq_len: int = 256
    sft_muon_lr: float = 0.022
    sft_adam_lr: float = 2.2e-3
    # Stage 3: Verifier-Guided RFT + INT8 QAT
    rft_rollout_tasks: int = 80
    rft_steps: int = 240
    rft_batch_size: int = 12
    rft_seq_len: int = 256
    rft_muon_lr: float = 0.006
    rft_adam_lr: float = 6e-4
    # Shared optimization hyperparameters
    grad_accum_steps: int = 1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.08
    eval_interval: int = 100
    use_amp: bool = False  # Automatically enabled on CUDA bfloat16 for GPU presets


PRESETS: Dict[str, ModelConfig] = {
    # ~1.40M unique params, 10 effective layers, ~1.4 MB INT8 — trains in ~8-10 min on 2-core CPU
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
    # ~11.8M unique params, 16 effective layers — single T4/RTX GPU
    "gpu-small": ModelConfig(
        name="gpu-small",
        vocab_size=4096,
        max_seq_len=1024,
        d_model=320,
        n_heads=10,
        n_kv_heads=2,
        d_ff=896,
        prelude_layers=2,
        recurrent_layers=6,
        n_loops=2,
        coda_layers=2,
        copy_dim=128,
        dropout=0.05,
    ),
    # ~37.8M unique params, 20 effective layers — single A10/A100 GPU
    "gpu-medium": ModelConfig(
        name="gpu-medium",
        vocab_size=8192,
        max_seq_len=2048,
        d_model=512,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1408,
        prelude_layers=2,
        recurrent_layers=8,
        n_loops=2,
        coda_layers=2,
        copy_dim=128,
        dropout=0.05,
    ),
}


def get_model_preset(name: str) -> ModelConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    return ModelConfig(**asdict(PRESETS[name]))
