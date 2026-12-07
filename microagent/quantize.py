"""INT8 Quantization-Aware Training (STE) and compact ~1.5 MB INT8 weight packing."""

import copy
import os
import warnings
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quantize_per_channel_int8(weight: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator (STE) symmetric per-output-channel INT8 fake quantization."""
    scale = weight.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(weight / scale), -127.0, 127.0) * scale
    return weight + (q - weight).detach()


def fake_quantize_group32_int4(weight: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Straight-Through Estimator (STE) group-32 symmetric INT4 (Q4_0 [-7, 7]) fake quantization."""
    rows, cols = weight.shape
    if cols % block_size != 0:
        return fake_quantize_per_channel_int8(weight)
    blocks = weight.view(rows, cols // block_size, block_size)
    scale = blocks.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(blocks / scale), -7.0, 7.0) * scale
    q_flat = q.view(rows, cols)
    return weight + (q_flat - weight).detach()


def pack_tensor_int8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D FP32 weight matrix into (int8_weight, fp16_scale_per_row)."""
    w = weight.detach().float()
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0).to(torch.int8)
    return q.contiguous(), scale.to(torch.float16).contiguous()


class QATLinear(nn.Linear):
    """Drop-in nn.Linear with toggleable Straight-Through Estimator INT8 or Q4_0 INT4 QAT."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.qat_enabled: bool = False
        self.qat_bits: int = 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            w = self.weight
        elif self.qat_bits == 4:
            w = fake_quantize_group32_int4(self.weight)
        else:
            w = fake_quantize_per_channel_int8(self.weight)
        return F.linear(x, w, self.bias)


class Int8PackedLinear(nn.Module):
    """Compact INT8-stored linear layer (~4x smaller on disk & RAM, per-channel symmetric)."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float16))
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.bias = None
        # Optional dequantized cache for fast repeated inference if desired
        self._w_cache = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8PackedLinear":
        mod = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        q, scale = pack_tensor_int8(linear.weight)
        mod.weight_int8.copy_(q)
        mod.weight_scale.copy_(scale)
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach().float())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.weight_scale.to(x.dtype)
        return F.linear(x, w, self.bias)


class Int8PackedEmbedding(nn.Module):
    """Compact INT8-stored embedding table that also supports tied lm_head projection."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer("weight_int8", torch.empty(num_embeddings, embedding_dim, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(num_embeddings, 1, dtype=torch.float16))

    @classmethod
    def from_embedding(cls, emb: nn.Embedding) -> "Int8PackedEmbedding":
        mod = cls(emb.num_embeddings, emb.embedding_dim)
        q, scale = pack_tensor_int8(emb.weight)
        mod.weight_int8.copy_(q)
        mod.weight_scale.copy_(scale)
        return mod

    def dequantized_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return self.weight_int8.to(dtype) * self.weight_scale.to(dtype)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        rows = F.embedding(idx, self.weight_int8).float()
        scales = F.embedding(idx, self.weight_scale).float()
        return rows * scales


def set_qat_mode(model: nn.Module, enabled: bool, bits: int = 8) -> None:
    """Enable or disable STE INT8 / Q4_0 INT4 QAT across all QATLinear, Engram, and tied embedding layers."""
    if hasattr(model, "qat_enabled"):
        model.qat_enabled = enabled
    if hasattr(model, "qat_bits"):
        model.qat_bits = bits
    for mod in model.modules():
        if isinstance(mod, QATLinear):
            mod.qat_enabled = enabled
            mod.qat_bits = bits
        elif hasattr(mod, "qat_enabled") and mod is not model:
            mod.qat_enabled = enabled


def convert_to_int8_packed(model: nn.Module) -> nn.Module:
    """Return a deep copy of model with all QATLinear/nn.Linear and tok_emb packed to INT8."""
    qmodel = copy.deepcopy(model).cpu().eval()
    set_qat_mode(qmodel, False)

    def _replace_children(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, (QATLinear, nn.Linear)):
                setattr(parent, name, Int8PackedLinear.from_linear(child))
            elif isinstance(child, nn.Embedding):
                setattr(parent, name, Int8PackedEmbedding.from_embedding(child))
            else:
                _replace_children(child)

    _replace_children(qmodel)
    return qmodel


def convert_to_dynamic_int8(model: nn.Module) -> nn.Module:
    """Convert linear layers using PyTorch CPU dynamic INT8 GEMM kernels for speed comparison."""
    # First turn QATLinear into standard nn.Linear so quantize_dynamic handles them cleanly
    dmodel = copy.deepcopy(model).cpu().eval()
    set_qat_mode(dmodel, False)

    def _to_plain_linear(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, QATLinear):
                plain = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None)
                plain.weight.data.copy_(child.weight.data)
                if child.bias is not None:
                    plain.bias.data.copy_(child.bias.data)
                setattr(parent, name, plain)
            else:
                _to_plain_linear(child)

    _to_plain_linear(dmodel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.ao.quantization.quantize_dynamic(
            dmodel, {nn.Linear}, dtype=torch.qint8
        )


def save_int8_checkpoint(model: nn.Module, path: str, extra: Dict[str, Any] = None) -> float:
    """Save a compact packed INT8 checkpoint and return its file size in MB."""
    qmodel = convert_to_int8_packed(model)
    payload: Dict[str, Any] = {
        "format": "int8_packed",
        "config": model.config.to_dict(),
        "state_dict": qmodel.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return os.path.getsize(path) / (1024 * 1024)


def load_int8_checkpoint(model_cls, path: str) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a compact packed INT8 checkpoint directly into an INT8-packed MicroAgentLM."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    from .config import ModelConfig

    cfg = ModelConfig.from_dict(ckpt["config"])
    base = model_cls(cfg)
    qmodel = convert_to_int8_packed(base)
    qmodel.load_state_dict(ckpt["state_dict"])
    qmodel.eval()
    return qmodel, ckpt
