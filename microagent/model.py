"""MicroAgentLM v3 Apex: Recurrent Depth + Canon-A/C + Per-Head Gated GQA + Norm Value Residuals + x0 Skip + ReLU^2 + Pointer-Copy + MTP."""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .quantize import (
    QATLinear,
    Int8PackedEmbedding,
    fake_quantize_per_channel_int8,
    fake_quantize_group32_int4,
)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (faster and parameter-leaner than LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class CanonLayer(nn.Module):
    """Causal depthwise 1D convolution with residual (Allen-Zhu NeurIPS 2025 'Magic of Canon Layers').

    Computes canon(h_t) = h_t + sum_{k=0..K-1} w_k * h_{t-(K-1)+k} with exact streaming KVCache support.
    """

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=False)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        hist_cache: Optional[torch.Tensor] = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        # x: (B, T, D)
        B, T, D = x.shape
        km1 = self.kernel_size - 1
        if hist_cache is not None:
            # Write current inputs into history buffer at [pos_offset : pos_offset + T]
            end = pos_offset + T
            hist_cache[:, pos_offset:end, :] = x
            # Build causal window [pos_offset - km1 .. end) with zero left-padding before pos 0
            start = pos_offset - km1
            if start < 0:
                pad_len = -start
                pad = torch.zeros((B, pad_len, D), device=x.device, dtype=x.dtype)
                window = torch.cat([pad, hist_cache[:, :end, :]], dim=1)
            else:
                window = hist_cache[:, start:end, :]
            y = self.conv(window.transpose(1, 2)).transpose(1, 2)
            return x + y
        xt = F.pad(x.transpose(1, 2), (km1, 0))
        return x + self.conv(xt).transpose(1, 2)


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Positional Embeddings (RoPE)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary embeddings to (B, n_heads, T, head_dim)."""
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class KVCache:
    """Per-execution-step KV, Canon-A/C, and Pointer-Copy cache supporting Static Prefix Reuse."""

    def __init__(
        self,
        n_effective_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        copy_dim: int = 0,
        canon_dim: int = 0,
        engram_layers: int = 0,
        engram_dim: int = 0,
    ):
        self.n_effective_layers = n_effective_layers
        self.max_seq_len = max_seq_len
        self.copy_dim = copy_dim
        self.canon_dim = canon_dim
        self.engram_layers = engram_layers
        self.engram_dim = engram_dim
        self.seq_len = 0
        self.k_cache: List[torch.Tensor] = [
            torch.zeros((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_effective_layers)
        ]
        self.v_cache: List[torch.Tensor] = [
            torch.zeros((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_effective_layers)
        ]
        if canon_dim > 0:
            self.canon_a_cache: Optional[List[torch.Tensor]] = [
                torch.zeros((batch_size, max_seq_len, canon_dim), device=device, dtype=dtype)
                for _ in range(n_effective_layers)
            ]
            self.canon_c_cache: Optional[List[torch.Tensor]] = [
                torch.zeros((batch_size, max_seq_len, canon_dim), device=device, dtype=dtype)
                for _ in range(n_effective_layers)
            ]
        else:
            self.canon_a_cache = None
            self.canon_c_cache = None

        if engram_layers > 0 and engram_dim > 0:
            self.engram_canon_cache: Optional[List[torch.Tensor]] = [
                torch.zeros((batch_size, max_seq_len, engram_dim), device=device, dtype=dtype)
                for _ in range(engram_layers)
            ]
            self.engram_token_cache: Optional[torch.Tensor] = torch.zeros(
                (batch_size, max_seq_len), device=device, dtype=torch.long
            )
        else:
            self.engram_canon_cache = None
            self.engram_token_cache = None

        if copy_dim > 0:
            self.copy_k_cache: Optional[torch.Tensor] = torch.zeros(
                (batch_size, max_seq_len, copy_dim), device=device, dtype=dtype
            )
            self.token_id_cache: Optional[torch.Tensor] = torch.zeros(
                (batch_size, max_seq_len), device=device, dtype=torch.long
            )
        else:
            self.copy_k_cache = None
            self.token_id_cache = None

    def update(
        self, exec_step: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_new = k.size(2)
        end = self.seq_len + t_new
        if end > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow: seq_len={self.seq_len} + t_new={t_new} > max_seq_len={self.max_seq_len}"
            )
        self.k_cache[exec_step][:, :, self.seq_len : end, :] = k
        self.v_cache[exec_step][:, :, self.seq_len : end, :] = v
        return self.k_cache[exec_step][:, :, :end, :], self.v_cache[exec_step][:, :, :end, :]

    def update_copy(
        self, copy_k: torch.Tensor, token_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_new = copy_k.size(1)
        end = self.seq_len + t_new
        assert self.copy_k_cache is not None and self.token_id_cache is not None
        self.copy_k_cache[:, self.seq_len : end, :] = copy_k
        self.token_id_cache[:, self.seq_len : end] = token_ids
        return self.copy_k_cache[:, :end, :], self.token_id_cache[:, :end]

    def update_engram_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        t_new = token_ids.size(1)
        end = self.seq_len + t_new
        assert self.engram_token_cache is not None
        self.engram_token_cache[:, self.seq_len : end] = token_ids
        return self.engram_token_cache[:, :end]

    def advance(self, n_tokens: int) -> None:
        self.seq_len += n_tokens

    def clone(self) -> "KVCache":
        first = self.k_cache[0]
        new_cache = KVCache(
            n_effective_layers=self.n_effective_layers,
            batch_size=first.size(0),
            n_kv_heads=first.size(1),
            max_seq_len=self.max_seq_len,
            head_dim=first.size(3),
            device=first.device,
            dtype=first.dtype,
            copy_dim=self.copy_dim,
            canon_dim=self.canon_dim,
            engram_layers=self.engram_layers,
            engram_dim=self.engram_dim,
        )
        new_cache.seq_len = self.seq_len
        if self.seq_len > 0:
            for i in range(self.n_effective_layers):
                new_cache.k_cache[i][:, :, : self.seq_len, :].copy_(
                    self.k_cache[i][:, :, : self.seq_len, :]
                )
                new_cache.v_cache[i][:, :, : self.seq_len, :].copy_(
                    self.v_cache[i][:, :, : self.seq_len, :]
                )
            if self.canon_a_cache is not None and new_cache.canon_a_cache is not None:
                for i in range(self.n_effective_layers):
                    new_cache.canon_a_cache[i][:, : self.seq_len, :].copy_(
                        self.canon_a_cache[i][:, : self.seq_len, :]
                    )
                    new_cache.canon_c_cache[i][:, : self.seq_len, :].copy_(
                        self.canon_c_cache[i][:, : self.seq_len, :]
                    )
            if self.engram_canon_cache is not None and new_cache.engram_canon_cache is not None:
                for i in range(self.engram_layers):
                    new_cache.engram_canon_cache[i][:, : self.seq_len, :].copy_(
                        self.engram_canon_cache[i][:, : self.seq_len, :]
                    )
            if self.engram_token_cache is not None and new_cache.engram_token_cache is not None:
                new_cache.engram_token_cache[:, : self.seq_len].copy_(
                    self.engram_token_cache[:, : self.seq_len]
                )
            if self.copy_k_cache is not None and new_cache.copy_k_cache is not None:
                new_cache.copy_k_cache[:, : self.seq_len, :].copy_(
                    self.copy_k_cache[:, : self.seq_len, :]
                )
            if self.token_id_cache is not None and new_cache.token_id_cache is not None:
                new_cache.token_id_cache[:, : self.seq_len].copy_(
                    self.token_id_cache[:, : self.seq_len]
                )
        return new_cache

    def truncate(self, new_seq_len: int) -> None:
        self.seq_len = max(0, min(new_seq_len, self.seq_len))


class PointerCopyHead(nn.Module):
    """Differentiable Pointer-Copy Head for zero-shot verbatim copying of unseen identifiers & numbers."""

    def __init__(self, d_model: int, copy_dim: int = 64, special_cutoff: int = 10, norm_eps: float = 1e-6):
        super().__init__()
        self.copy_dim = copy_dim
        self.special_cutoff = special_cutoff
        self.q_proj = QATLinear(d_model, copy_dim, bias=False)
        self.k_proj = QATLinear(d_model, copy_dim, bias=False)
        self.q_norm = RMSNorm(copy_dim, eps=norm_eps)
        self.k_norm = RMSNorm(copy_dim, eps=norm_eps)
        self.gate_proj = QATLinear(d_model, 1, bias=True)
        self.log_scale = nn.Parameter(torch.tensor(math.log(8.0)))

    def forward(
        self,
        h: torch.Tensor,
        vocab_logits: torch.Tensor,
        idx: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        B, T, V = vocab_logits.shape
        q = self.q_norm(self.q_proj(h))
        k = self.k_norm(self.k_proj(h))

        if kv_cache is not None:
            pos_offset = kv_cache.seq_len
            all_k, all_ids = kv_cache.update_copy(k, idx)
        else:
            pos_offset = 0
            all_k, all_ids = k, idx

        S = all_k.size(1)
        scale = self.log_scale.exp().clamp(max=32.0).to(q.dtype)
        scores = torch.matmul(q, all_k.transpose(-2, -1)) * (scale / (self.copy_dim ** 0.5))

        q_pos = torch.arange(pos_offset, pos_offset + T, device=h.device).unsqueeze(1)
        k_pos = torch.arange(0, S, device=h.device).unsqueeze(0)
        causal_ok = (k_pos <= q_pos).unsqueeze(0)

        content_ok = (all_ids >= self.special_cutoff).unsqueeze(1)
        valid_mask = causal_ok & content_ok
        has_any = valid_mask.any(dim=-1, keepdim=True)

        safe_scores = scores.masked_fill(~valid_mask, float("-inf"))
        safe_scores = torch.where(has_any, safe_scores, torch.zeros_like(safe_scores))
        copy_attn = F.softmax(safe_scores.float(), dim=-1) * has_any.float()

        p_vocab = F.softmax(vocab_logits.float(), dim=-1)
        gate = torch.sigmoid(self.gate_proj(h).float()) * has_any.float()

        p_copy = torch.zeros_like(p_vocab)
        target_ids = all_ids.unsqueeze(1).expand(B, T, S)
        p_copy.scatter_add_(dim=-1, index=target_ids, src=copy_attn)

        p_final = (1.0 - gate) * p_vocab + gate * p_copy
        return torch.log(p_final.clamp(min=1e-9)).to(vocab_logits.dtype)


class GQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, Per-Head Sigmoid Gate, Value Residual, and KVCache."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout
        self.use_qk_norm = cfg.use_qk_norm
        self.use_gated_attn = cfg.use_gated_attn
        self.use_norm_vr = cfg.use_norm_vr

        self.wq = QATLinear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = QATLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = QATLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = QATLinear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        if self.use_gated_attn:
            self.w_attn_gate = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)
            nn.init.zeros_(self.w_attn_gate.weight)
        else:
            self.w_attn_gate = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        exec_step: int,
        v0: Optional[torch.Tensor] = None,
        vr_params=None,
        kv_cache: Optional[KVCache] = None,
        local_window: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        raw_v = v
        if v0 is not None and vr_params is not None:
            if self.use_norm_vr:
                a1, a2, sc = vr_params
                denom = torch.sqrt(a1 * a1 + a2 * a2 + 1e-8)
                v = sc * (a1 * v + a2 * v0) / denom
            else:
                v = (1.0 - vr_params) * v + vr_params * v0

        pos_offset = 0
        if kv_cache is not None:
            pos_offset = kv_cache.seq_len
            k, v = kv_cache.update(exec_step, k, v)

        if self.n_rep > 1:
            k_exp = k.repeat_interleave(self.n_rep, dim=1)
            v_exp = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_exp, v_exp = k, v

        drop_p = self.dropout if self.training else 0.0

        if local_window > 0:
            total_k = pos_offset + T
            if T == 1:
                start_k = max(0, total_k - local_window)
                y = F.scaled_dot_product_attention(
                    q, k_exp[:, :, start_k:, :], v_exp[:, :, start_k:, :], dropout_p=0.0, is_causal=False
                )
            else:
                q_pos = torch.arange(pos_offset, total_k, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
                attn_mask = (k_pos <= q_pos) & (k_pos >= (q_pos - local_window + 1))
                y = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
                )
        elif pos_offset == 0:
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=drop_p, is_causal=(T > 1)
            )
        elif T == 1:
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=0.0, is_causal=False
            )
        else:
            total_k = pos_offset + T
            q_pos = torch.arange(pos_offset, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )

        if self.w_attn_gate is not None:
            # Qiu et al. (NeurIPS 2025 Best Paper) / IMU-1 per-head sigmoid SDPA output gate
            g = 2.0 * torch.sigmoid(self.w_attn_gate(x)).transpose(1, 2).unsqueeze(-1)
            y = y * g

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(y), raw_v


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = QATLinear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = QATLinear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = QATLinear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ReLU2FFN(nn.Module):
    """Sparse ReLU^2 Feed-Forward Network: down(relu(up(x))^2) — 2 matrices, ~70-85% natural exact zeros!"""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_up = QATLinear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = QATLinear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.relu(self.w_up(x)).square()))


class DeepSeekMoEFFN(nn.Module):
    """Fine-Grained ReLU^2 DeepSeekMoE: 1 Shared Expert + E Routed Experts (Top-K active, aux-loss-free balancing).

    With d_shared=256 and Top-2 x d_expert=192, active width per token is 640 (identical active FLOPs to dense v5!)
    while expanding FFN parameter capacity by 4.0x (E=12) and isolating domain skills across experts.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_experts = cfg.n_routed_experts
        self.top_k = cfg.n_active_experts
        self.d_shared = cfg.d_shared_ff
        self.d_expert = cfg.d_expert_ff

        self.shared_up = QATLinear(cfg.d_model, cfg.d_shared_ff, bias=False)
        self.shared_down = QATLinear(cfg.d_shared_ff, cfg.d_model, bias=False)
        self.w_router = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        self.experts_up = nn.ModuleList(
            [QATLinear(cfg.d_model, cfg.d_expert_ff, bias=False) for _ in range(cfg.n_routed_experts)]
        )
        self.experts_down = nn.ModuleList(
            [QATLinear(cfg.d_expert_ff, cfg.d_model, bias=False) for _ in range(cfg.n_routed_experts)]
        )
        # DeepSeek-V3 auxiliary-loss-free load-balancing bias (updated via no_grad sign step, exported to MAGENT03!)
        self.register_buffer("expert_bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
        self.drop = nn.Dropout(cfg.dropout)
        self._accum_counts = torch.zeros(cfg.n_routed_experts, dtype=torch.float64)
        self._accum_tokens: int = 0

    def forward(
        self,
        x: torch.Tensor,
        forced_top_idx: Optional[torch.Tensor] = None,
        routing_out: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        out = self.shared_down(F.relu(self.shared_up(x)).square())

        flat_x = x.reshape(-1, D)
        N = flat_x.size(0)
        raw_logits = self.w_router(flat_x).float()
        raw_scores = torch.sigmoid(raw_logits)
        if forced_top_idx is not None:
            top_idx = forced_top_idx
        else:
            sel_scores = raw_scores + self.expert_bias.unsqueeze(0)
            _, top_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)  # (N, K)
        if routing_out is not None:
            routing_out.append(top_idx.detach())
        top_w = raw_scores.gather(1, top_idx)
        top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-8)).to(x.dtype)

        if self.training and forced_top_idx is None:
            with torch.no_grad():
                bc = torch.bincount(top_idx.reshape(-1).detach().cpu(), minlength=self.n_experts).double()
                self._accum_counts += bc
                self._accum_tokens += N * self.top_k

        routed_out = torch.zeros_like(flat_x)
        # Single-pass token-grouped sparse dispatch: each expert runs ONCE over all tokens routed to it!
        flat_e = top_idx.reshape(-1)  # (N * K,)
        flat_w = top_w.reshape(-1, 1)  # (N * K, 1)
        flat_tok = torch.arange(N, device=flat_x.device).repeat_interleave(self.top_k)
        if flat_x.is_cuda:
            # Single GPU->CPU count sync instead of N_experts `.any()` stalls per layer!
            order = torch.argsort(flat_e, stable=True)
            sorted_tok = flat_tok.index_select(0, order)
            sorted_w = flat_w.index_select(0, order)
            counts = torch.bincount(flat_e, minlength=self.n_experts).tolist()
            offset = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                tok_pos = sorted_tok[offset : offset + cnt]
                xe = flat_x.index_select(0, tok_pos)
                ye = self.experts_down[e](F.relu(self.experts_up[e](xe)).square())
                routed_out.index_add_(0, tok_pos, ye * sorted_w[offset : offset + cnt])
                offset += cnt
        else:
            for e in range(self.n_experts):
                mask = flat_e == e
                if not mask.any():
                    continue
                tok_pos = flat_tok[mask]
                xe = flat_x.index_select(0, tok_pos)
                ye = self.experts_down[e](F.relu(self.experts_up[e](xe)).square())
                routed_out.index_add_(0, tok_pos, ye * flat_w[mask])

        return self.drop(out + routed_out.view(B, T, D))

    @torch.no_grad()
    def update_expert_bias(self, gamma: float = 0.002) -> Dict[str, float]:
        """DeepSeek-V3 aux-loss-free load balance step (nudge overused experts down, underused up)."""
        if self._accum_tokens <= 0:
            return {"min_ratio": 1.0, "max_ratio": 1.0}
        target = self._accum_tokens / float(self.n_experts)
        ratios = self._accum_counts / max(target, 1.0)
        err = (target - self._accum_counts).sign().to(self.expert_bias.device, dtype=self.expert_bias.dtype)
        self.expert_bias.add_(err, alpha=gamma).clamp_(-0.5, 0.5)
        stat = {"min_ratio": float(ratios.min().item()), "max_ratio": float(ratios.max().item())}
        self._accum_counts.zero_()
        self._accum_tokens = 0
        return stat


# Deterministic 31-bit-safe odd primes shared BIT-FOR-BIT with Rust (zero int64/u64 overflow for canon_id < 65536!)
ENGRAM_HASH_M0 = (
    2654435761, 1597334677, 2246822519, 3266489917,
    1103515245, 1664525131, 2147483629, 1846887523,
    1327217885, 2038074743, 1794246731, 2097152011,
    1402946737, 1938475621, 1618033989, 2113929221,
)
ENGRAM_HASH_M1 = (
    1914728197, 2131131137, 1456789123, 1739284751,
    2019283747, 1298374651, 1876543219, 1538291047,
    2089172639, 1647382913, 1987654321, 1423567891,
    1765432109, 2109876543, 1357924681, 1891234567,
)
ENGRAM_HASH_M2 = (
    1234567891, 1982736451, 1654321097, 2048192837,
    1777777779, 1398765431, 2123456789, 1512345679,
    1834567891, 1476543217, 2065432109, 1698765433,
    1954321097, 1312345673, 1789012349, 2001234569,
)
ENGRAM_HASH_C0 = (
    1013904223, 1442695041, 1680712349, 1966134567,
    1258291721, 1548586319, 1824261409, 2038072819,
    1122334457, 1399999997, 1611111113, 1888888881,
    1299709123, 1500450271, 1733333339, 1999999973,
)


class EngramMemoryLayer(nn.Module):
    """DeepSeek Engram (arXiv:2601.07372) O(1) Conditional N-Gram Memory with Context-Aware Gated Fusion.

    Hashes trailing canonical 2-grams and 3-grams via K independent XOR/prime heads into INT8-quantizable
    static lookup tables, fuses retrieved memory with RMSNorm context gating + causal Canon-1D residual.
    """

    def __init__(self, cfg: ModelConfig, slot_idx: int):
        super().__init__()
        self.slot_idx = slot_idx
        self.buckets = cfg.engram_buckets
        self.n_heads = cfg.engram_heads  # per n-gram order (2 orders -> 2 * n_heads total)
        self.head_dim = cfg.engram_dim
        self.total_dim = 2 * cfg.engram_heads * cfg.engram_dim
        assert self.total_dim == cfg.d_model, f"Engram 2*heads*dim ({self.total_dim}) must equal d_model ({cfg.d_model})"
        self.d_model = cfg.d_model
        self.inv_sqrt_d = 1.0 / math.sqrt(cfg.d_model)
        self.qat_enabled: bool = cfg.use_qat

        self.tables = nn.ModuleList(
            [nn.Embedding(cfg.engram_buckets, cfg.engram_dim) for _ in range(2 * cfg.engram_heads)]
        )
        self.w_k = QATLinear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = QATLinear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.canon = CanonLayer(cfg.d_model, kernel_size=cfg.canon_kernel)
        self._last_gate_mean: float = 0.5

    def _lookup_table(self, table_idx: int, bucket_ids: torch.Tensor) -> torch.Tensor:
        w = self.tables[table_idx].weight
        if self.qat_enabled:
            w = fake_quantize_per_channel_int8(w)
        return F.embedding(bucket_ids, w)

    def forward(
        self,
        h: torch.Tensor,
        all_canon_ids: torch.Tensor,
        pos_offset: int,
        canon_hist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: (B, T, D), all_canon_ids: (B, pos_offset + T)
        B, T, _ = h.shape
        device = h.device
        pos = torch.arange(pos_offset, pos_offset + T, device=device)

        c0 = all_canon_ids[:, pos]
        p1 = (pos - 1).clamp(min=0)
        c1 = torch.where((pos >= 1).unsqueeze(0), all_canon_ids[:, p1], torch.zeros_like(c0))
        p2 = (pos - 2).clamp(min=0)
        c2 = torch.where((pos >= 2).unsqueeze(0), all_canon_ids[:, p2], torch.zeros_like(c0))

        chunks: List[torch.Tensor] = []
        base_s = (self.slot_idx * 8) % 16
        P = self.buckets
        # Order 0: 2-grams (h = 0..n_heads-1)
        for hi in range(self.n_heads):
            s = base_s + hi
            b_idx = ((c1 * ENGRAM_HASH_M1[s]) ^ (c0 * ENGRAM_HASH_M0[s]) ^ ENGRAM_HASH_C0[s]) % P
            chunks.append(self._lookup_table(hi, b_idx))
        # Order 1: 3-grams (h = 0..n_heads-1)
        for hi in range(self.n_heads):
            s = base_s + 4 + hi
            b_idx = (
                (c2 * ENGRAM_HASH_M2[s]) ^ (c1 * ENGRAM_HASH_M1[s]) ^ (c0 * ENGRAM_HASH_M0[s]) ^ ENGRAM_HASH_C0[s]
            ) % P
            chunks.append(self._lookup_table(self.n_heads + hi, b_idx))

        e_t = torch.cat(chunks, dim=-1).to(h.dtype)  # (B, T, D)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)

        qn = self.q_norm(h)
        kn = self.k_norm(k_e)
        gate_logit = (qn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d
        alpha = torch.sigmoid(gate_logit.float()).to(h.dtype)
        self._last_gate_mean = float(alpha.detach().mean().item())

        g_t = alpha * v_e
        out_t = self.canon(g_t, hist_cache=canon_hist, pos_offset=pos_offset)
        return h + out_t


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block with Canon-A/C, Depth Norm Scale, Gated GQA, and ReLU^2 / DeepSeekMoE / SwiGLU."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.use_depth_norm_scale = cfg.use_depth_norm_scale
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.canon_a = CanonLayer(cfg.d_model, cfg.canon_kernel) if cfg.use_canon else None
        self.attn = GQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.canon_c = CanonLayer(cfg.d_model, cfg.canon_kernel) if cfg.use_canon else None
        if cfg.use_moe:
            self.ffn: nn.Module = DeepSeekMoEFFN(cfg)
        elif cfg.ffn_type == "relu2":
            self.ffn = ReLU2FFN(cfg)
        else:
            self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        exec_step: int,
        v0: Optional[torch.Tensor] = None,
        vr_params=None,
        kv_cache: Optional[KVCache] = None,
        local_window: int = 0,
        forced_top_idx: Optional[torch.Tensor] = None,
        routing_out: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        h1 = self.norm1(x)
        if self.use_depth_norm_scale:
            h1 = h1 * (1.0 / math.sqrt(exec_step + 1))
        if self.canon_a is not None:
            ca_buf = kv_cache.canon_a_cache[exec_step] if (kv_cache is not None and kv_cache.canon_a_cache is not None) else None
            h1 = self.canon_a(h1, hist_cache=ca_buf, pos_offset=pos_offset)

        h, raw_v = self.attn(
            h1,
            cos,
            sin,
            exec_step=exec_step,
            v0=v0,
            vr_params=vr_params,
            kv_cache=kv_cache,
            local_window=local_window,
        )
        x = x + h

        h2 = self.norm2(x)
        if self.use_depth_norm_scale:
            h2 = h2 * (1.0 / math.sqrt(exec_step + 1))
        if self.canon_c is not None:
            cc_buf = kv_cache.canon_c_cache[exec_step] if (kv_cache is not None and kv_cache.canon_c_cache is not None) else None
            h2 = self.canon_c(h2, hist_cache=cc_buf, pos_offset=pos_offset)
        if isinstance(self.ffn, DeepSeekMoEFFN):
            x = x + self.ffn(h2, forced_top_idx=forced_top_idx, routing_out=routing_out)
        else:
            x = x + self.ffn(h2)
        return x, raw_v


class MicroAgentLM(nn.Module):
    """Ultra-optimized Recurrent-Depth + Canon + Gated GQA + ReLU^2 + Pointer-Copy Agent Language Model."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.qat_enabled: bool = config.use_qat
        self.qat_bits: int = 8

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.prelude = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.prelude_layers)]
        )
        self.recurrent = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.recurrent_layers)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.coda_layers)]
        )

        self.loop_step_emb = nn.Parameter(torch.zeros(config.n_loops, config.d_model))
        if config.use_loop_fusion:
            # arXiv:2611.34276: gated inner-loop state retention/input injection + Prelude->Coda residual
            # Init: ret=sigmoid(1.5)~0.82, in=sigmoid(-1.5)~0.18, pc_alpha=0.10 (gentle direct gradient highway)
            self.loop_ret_gate = nn.Parameter(torch.full((config.d_model,), 1.5))
            self.loop_in_gate = nn.Parameter(torch.full((config.d_model,), -1.5))
            self.pc_alpha = nn.Parameter(torch.full((config.d_model,), 0.10))
        else:
            self.loop_ret_gate = None
            self.loop_in_gate = None
            self.pc_alpha = None

        if config.use_value_residual:
            if config.use_norm_vr:
                self.vr_a1 = nn.Parameter(torch.ones(config.n_effective_layers))
                self.vr_a2 = nn.Parameter(torch.zeros(config.n_effective_layers))
                self.vr_sc = nn.Parameter(torch.ones(config.n_effective_layers))
                self.val_lambdas = None
            else:
                self.val_lambdas = nn.Parameter(
                    torch.full((config.n_effective_layers,), -1.5)
                )
                self.vr_a1 = None
                self.vr_a2 = None
                self.vr_sc = None
        else:
            self.val_lambdas = None
            self.vr_a1 = None
            self.vr_a2 = None
            self.vr_sc = None

        if config.use_x0_skip:
            self.xr_lambdas = nn.Parameter(torch.ones(config.n_effective_layers))
            self.x0_lambdas = nn.Parameter(torch.zeros(config.n_effective_layers))
        else:
            self.xr_lambdas = None
            self.x0_lambdas = None

        self.norm_f = RMSNorm(config.d_model, eps=config.norm_eps)
        if not config.tie_weights:
            self.lm_head = QATLinear(config.d_model, config.vocab_size, bias=False)
        else:
            self.lm_head = None

        if config.use_pointer_copy:
            self.pointer_copy = PointerCopyHead(
                d_model=config.d_model,
                copy_dim=config.copy_dim,
                special_cutoff=config.special_token_cutoff,
                norm_eps=config.norm_eps,
            )
        else:
            self.pointer_copy = None

        if config.use_mtp:
            # Lightweight t+2 auxiliary prediction head (training-only boost; zero inference cost!)
            self.mtp_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.mtp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        else:
            self.mtp_proj = None
            self.mtp_norm = None

        if config.use_engram:
            self.engram_layers = nn.ModuleList(
                [EngramMemoryLayer(config, slot_idx=i) for i in range(len(config.engram_exec_steps))]
            )
            self.register_buffer("engram_canon_map", torch.arange(config.vocab_size, dtype=torch.long))
        else:
            self.engram_layers = None
            self.engram_canon_map = None

        cos, sin = precompute_rope_freqs(
            config.head_dim, config.max_seq_len, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if config.local_window > 0:
            cos_l, sin_l = precompute_rope_freqs(
                config.head_dim, config.max_seq_len, theta=config.local_rope_theta
            )
            self.register_buffer("rope_cos_local", cos_l, persistent=False)
            self.register_buffer("rope_sin_local", sin_l, persistent=False)
        else:
            self.rope_cos_local = None
            self.rope_sin_local = None

        self._init_weights()

    def set_engram_canon_map(self, canon_ids: List[int]) -> None:
        if self.engram_canon_map is not None:
            assert len(canon_ids) == self.config.vocab_size
            self.engram_canon_map.copy_(torch.tensor(canon_ids, dtype=torch.long, device=self.engram_canon_map.device))

    @torch.no_grad()
    def update_moe_biases(self, gamma: float = 0.002) -> Dict[str, float]:
        if not self.config.use_moe:
            return {}
        mins, maxs = [], []
        for mod in self.modules():
            if isinstance(mod, DeepSeekMoEFFN):
                st = mod.update_expert_bias(gamma=gamma)
                mins.append(st["min_ratio"])
                maxs.append(st["max_ratio"])
        return {
            "moe_min_ratio": round(min(mins), 3) if mins else 1.0,
            "moe_max_ratio": round(max(maxs), 3) if maxs else 1.0,
        }

    def engram_gate_means(self) -> List[float]:
        if self.engram_layers is None:
            return []
        return [round(layer._last_gate_mean, 3) for layer in self.engram_layers]

    def _init_weights(self) -> None:
        std = 0.02
        residual_scale = (2.0 * self.config.n_effective_layers) ** -0.5
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith("w_attn_gate"):
                    nn.init.zeros_(mod.weight)
                    continue
                is_res = (
                    name.endswith("wo")
                    or name.endswith("w_down")
                    or name.endswith("shared_down")
                    or ".experts_down." in name
                    or name.endswith(".w_v")
                )
                s = std * residual_scale if is_res else std
                nn.init.normal_(mod.weight, mean=0.0, std=s)
                if mod.bias is not None:
                    if name.endswith("gate_proj"):
                        nn.init.constant_(mod.bias, -1.0)
                    else:
                        nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                s = 0.01 if "engram_layers" in name else std
                nn.init.normal_(mod.weight, mean=0.0, std=s)

    def create_kv_cache(
        self, batch_size: int = 1, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32
    ) -> KVCache:
        dev = device or next(self.parameters()).device
        return KVCache(
            n_effective_layers=self.config.n_effective_layers,
            batch_size=batch_size,
            n_kv_heads=self.config.n_kv_heads,
            max_seq_len=self.config.max_seq_len,
            head_dim=self.config.head_dim,
            device=dev,
            dtype=dtype,
            copy_dim=self.config.copy_dim if self.pointer_copy is not None else 0,
            canon_dim=self.config.d_model if self.config.use_canon else 0,
            engram_layers=len(self.config.engram_exec_steps) if self.engram_layers is not None else 0,
            engram_dim=self.config.d_model if self.engram_layers is not None else 0,
        )

    def _quant_emb_weight(self) -> torch.Tensor:
        if not self.qat_enabled:
            return self.tok_emb.weight
        if self.qat_bits == 4:
            return fake_quantize_group32_int4(self.tok_emb.weight)
        return fake_quantize_per_channel_int8(self.tok_emb.weight)

    def _embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        if isinstance(self.tok_emb, Int8PackedEmbedding):
            return self.tok_emb(idx)
        if self.qat_enabled:
            return F.embedding(idx, self._quant_emb_weight())
        return self.tok_emb(idx)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        if isinstance(self.tok_emb, Int8PackedEmbedding):
            w = self.tok_emb.dequantized_weight(dtype=h.dtype)
            return F.linear(h, w)
        return F.linear(h, self._quant_emb_weight())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        forced_routing: Optional[List[torch.Tensor]] = None,
        routing_out: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        end_pos = pos_offset + T
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {end_pos} exceeds max_seq_len {self.config.max_seq_len}"
            )

        cos_g = self.rope_cos[pos_offset:end_pos]
        sin_g = self.rope_sin[pos_offset:end_pos]
        cos_l = self.rope_cos_local[pos_offset:end_pos] if self.rope_cos_local is not None else cos_g
        sin_l = self.rope_sin_local[pos_offset:end_pos] if self.rope_sin_local is not None else sin_g

        all_canon_ids = None
        engram_step_to_slot: Dict[int, int] = {}
        if self.engram_layers is not None and self.engram_canon_map is not None:
            if kv_cache is not None and kv_cache.engram_token_cache is not None:
                all_ids_e = kv_cache.update_engram_tokens(idx)
            else:
                all_ids_e = idx
            all_canon_ids = self.engram_canon_map[all_ids_e]
            for slot_i, step_num in enumerate(self.config.engram_exec_steps):
                engram_step_to_slot[step_num] = slot_i

        x0 = self._embed_tokens(idx)
        x = x0
        v0: Optional[torch.Tensor] = None
        exec_step = 0

        def run_block(block: TransformerBlock, cur_x: torch.Tensor) -> torch.Tensor:
            nonlocal v0, exec_step
            if exec_step in engram_step_to_slot and self.engram_layers is not None and all_canon_ids is not None:
                slot = engram_step_to_slot[exec_step]
                e_buf = (
                    kv_cache.engram_canon_cache[slot]
                    if (kv_cache is not None and kv_cache.engram_canon_cache is not None)
                    else None
                )
                cur_x = self.engram_layers[slot](cur_x, all_canon_ids, pos_offset=pos_offset, canon_hist=e_buf)

            if self.xr_lambdas is not None and self.x0_lambdas is not None:
                cur_x = self.xr_lambdas[exec_step] * cur_x + self.x0_lambdas[exec_step] * x0
            vr_params = None
            if exec_step > 0 and v0 is not None:
                if self.vr_a1 is not None:
                    vr_params = (self.vr_a1[exec_step], self.vr_a2[exec_step], self.vr_sc[exec_step])
                elif self.val_lambdas is not None:
                    vr_params = torch.sigmoid(self.val_lambdas[exec_step])
            is_glob = self.config.is_global_step(exec_step)
            step_forced = forced_routing[exec_step] if (forced_routing is not None and exec_step < len(forced_routing)) else None
            out_x, raw_v = block(
                cur_x,
                cos_g if is_glob else cos_l,
                sin_g if is_glob else sin_l,
                exec_step=exec_step,
                v0=v0 if exec_step > 0 else None,
                vr_params=vr_params,
                kv_cache=kv_cache,
                local_window=0 if is_glob else self.config.local_window,
                forced_top_idx=step_forced,
                routing_out=routing_out,
            )
            if exec_step == 0:
                v0 = raw_v
            exec_step += 1
            return out_x

        for block in self.prelude:
            x = run_block(block, x)

        h_prelude: Optional[torch.Tensor] = x if self.loop_ret_gate is not None else None
        g_ret = (
            torch.sigmoid(self.loop_ret_gate).view(1, 1, -1).to(x.dtype)
            if self.loop_ret_gate is not None
            else None
        )
        g_in = (
            torch.sigmoid(self.loop_in_gate).view(1, 1, -1).to(x.dtype)
            if self.loop_in_gate is not None
            else None
        )

        for loop_idx in range(self.config.n_loops):
            if loop_idx > 0 and h_prelude is not None and g_ret is not None and g_in is not None:
                x = g_ret * x + g_in * h_prelude
            x = x + self.loop_step_emb[loop_idx].view(1, 1, -1).to(x.dtype)
            for block in self.recurrent:
                x = run_block(block, x)

        if h_prelude is not None and self.pc_alpha is not None:
            x = x + self.pc_alpha.view(1, 1, -1).to(x.dtype) * h_prelude

        for block in self.coda:
            x = run_block(block, x)

        h = self.norm_f(x)
        vocab_logits = self._project_logits(h)

        if self.pointer_copy is not None:
            logits = self.pointer_copy(h, vocab_logits, idx, kv_cache=kv_cache)
        else:
            logits = vocab_logits

        if kv_cache is not None:
            kv_cache.advance(T)

        loss = None
        if targets is not None:
            if self.pointer_copy is not None:
                loss = F.nll_loss(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
            else:
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )

            if self.training:
                if self.config.use_z_loss:
                    valid = targets != -100
                    if valid.any():
                        lse = torch.logsumexp(vocab_logits[valid].float(), dim=-1)
                        loss = loss + 1e-4 * lse.pow(2).mean()
                if self.mtp_proj is not None and self.mtp_norm is not None and T > 2:
                    h_mtp = self.mtp_norm(h[:, :-1, :] + self.mtp_proj(h[:, :-1, :]))
                    mtp_logits = self._project_logits(h_mtp)
                    mtp_targets = targets[:, 1:]
                    if (mtp_targets != -100).any():
                        mtp_loss = F.cross_entropy(
                            mtp_logits.reshape(-1, mtp_logits.size(-1)),
                            mtp_targets.reshape(-1),
                            ignore_index=-100,
                        )
                        loss = loss + 0.20 * mtp_loss

        return logits, loss

    def count_parameters(self) -> Dict[str, int]:
        # Exclude training-only MTP head from inference parameter stats
        mtp_params = (
            (sum(p.numel() for p in self.mtp_proj.parameters()) + sum(p.numel() for p in self.mtp_norm.parameters()))
            if self.mtp_proj is not None and self.mtp_norm is not None
            else 0
        )
        unique_total = sum(p.numel() for p in self.parameters()) - mtp_params
        emb_params = sum(p.numel() for p in self.tok_emb.parameters())
        engram_params = sum(p.numel() for p in self.engram_layers.parameters()) if self.engram_layers is not None else 0
        recurrent_params = sum(p.numel() for p in self.recurrent.parameters())
        copy_params = (
            sum(p.numel() for p in self.pointer_copy.parameters())
            if self.pointer_copy is not None
            else 0
        )
        extra_virtual = recurrent_params * max(0, self.config.n_loops - 1)
        return {
            "unique_params": unique_total,
            "effective_params": unique_total + extra_virtual,
            "embedding_params": emb_params,
            "engram_params": engram_params,
            "recurrent_core_params": recurrent_params,
            "pointer_copy_params": copy_params,
            "mtp_train_only_params": mtp_params,
            "unique_layers": self.config.n_unique_layers,
            "effective_layers": self.config.n_effective_layers,
        }
