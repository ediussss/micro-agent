"""MicroAgentLM: Recurrent Depth + Value Residuals + Differentiable Pointer-Copy Head + RoPE + QK-Norm + SwiGLU + GQA + KVCache."""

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
    """Per-execution-step KV cache supporting Recurrent Depth, Pointer-Copy, and Static Prefix Reuse."""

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
    ):
        self.n_effective_layers = n_effective_layers
        self.max_seq_len = max_seq_len
        self.copy_dim = copy_dim
        self.seq_len = 0
        self.k_cache: List[torch.Tensor] = [
            torch.zeros((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_effective_layers)
        ]
        self.v_cache: List[torch.Tensor] = [
            torch.zeros((batch_size, n_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(n_effective_layers)
        ]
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
    """Differentiable Pointer-Copy Head (~16.6K params) for zero-shot verbatim copying.

    Combines standard vocabulary probabilities with a content-addressed causal copy attention
    distribution over prior content tokens (filenames, keys, numbers, tool observations):
      P_final(w) = (1 - g_t) * P_vocab(w) + g_t * sum_{j <= t, x_j = w} alpha_{t, j}
    Trained end-to-end with standard next-token cross-entropy; zero extra labels needed.
    """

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
        q = self.q_norm(self.q_proj(h))  # (B, T, C)
        k = self.k_norm(self.k_proj(h))  # (B, T, C)

        if kv_cache is not None:
            pos_offset = kv_cache.seq_len
            all_k, all_ids = kv_cache.update_copy(k, idx)
        else:
            pos_offset = 0
            all_k, all_ids = k, idx

        S = all_k.size(1)
        scale = self.log_scale.exp().clamp(max=32.0).to(q.dtype)
        scores = torch.matmul(q, all_k.transpose(-2, -1)) * (scale / (self.copy_dim ** 0.5))  # (B, T, S)

        # Causal mask: query at pos_offset + i attends only to key j <= pos_offset + i
        q_pos = torch.arange(pos_offset, pos_offset + T, device=h.device).unsqueeze(1)
        k_pos = torch.arange(0, S, device=h.device).unsqueeze(0)
        causal_ok = (k_pos <= q_pos).unsqueeze(0)  # (1, T, S)

        # Content-only mask: never copy special control tokens (<|bos|>, <|obs|>, <|user|>, etc.)
        content_ok = (all_ids >= self.special_cutoff).unsqueeze(1)  # (B, 1, S)
        valid_mask = causal_ok & content_ok  # (B, T, S)
        has_any = valid_mask.any(dim=-1, keepdim=True)  # (B, T, 1)

        # Avoid all-(-inf) softmax NaN when no prior content token exists (e.g. position 0 <|bos|>)
        safe_scores = scores.masked_fill(~valid_mask, float("-inf"))
        safe_scores = torch.where(has_any, safe_scores, torch.zeros_like(safe_scores))
        copy_attn = F.softmax(safe_scores.float(), dim=-1) * has_any.float()  # (B, T, S)

        p_vocab = F.softmax(vocab_logits.float(), dim=-1)  # (B, T, V)
        gate = torch.sigmoid(self.gate_proj(h).float()) * has_any.float()  # (B, T, 1)

        p_copy = torch.zeros_like(p_vocab)
        target_ids = all_ids.unsqueeze(1).expand(B, T, S)
        p_copy.scatter_add_(dim=-1, index=target_ids, src=copy_attn)

        p_final = (1.0 - gate) * p_vocab + gate * p_copy
        return torch.log(p_final.clamp(min=1e-9)).to(vocab_logits.dtype)


class GQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, Value Residual support, and KVCache."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout
        self.use_qk_norm = cfg.use_qk_norm

        self.wq = QATLinear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = QATLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = QATLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = QATLinear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        exec_step: int,
        v0: Optional[torch.Tensor] = None,
        val_alpha: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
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
        if v0 is not None and val_alpha is not None:
            v = (1.0 - val_alpha) * v + val_alpha * v0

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

        if pos_offset == 0:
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


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block with GQAAttention + SwiGLU."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        exec_step: int,
        v0: Optional[torch.Tensor] = None,
        val_alpha: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, raw_v = self.attn(
            self.norm1(x),
            cos,
            sin,
            exec_step=exec_step,
            v0=v0,
            val_alpha=val_alpha,
            kv_cache=kv_cache,
        )
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, raw_v


class MicroAgentLM(nn.Module):
    """Ultra-optimized Recurrent-Depth + Pointer-Copy Language Model for Small AI Agents."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.qat_enabled: bool = config.use_qat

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

        if config.use_value_residual:
            self.val_lambdas = nn.Parameter(
                torch.full((config.n_effective_layers,), -1.5)
            )
        else:
            self.val_lambdas = None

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

        cos, sin = precompute_rope_freqs(
            config.head_dim, config.max_seq_len, theta=config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_scale = (2.0 * self.config.n_effective_layers) ** -0.5
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                s = std * residual_scale if (name.endswith("wo") or name.endswith("w_down")) else std
                nn.init.normal_(mod.weight, mean=0.0, std=s)
                if mod.bias is not None:
                    if name.endswith("gate_proj"):
                        nn.init.constant_(mod.bias, -1.0)
                    else:
                        nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)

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
        )

    def _embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        if isinstance(self.tok_emb, Int8PackedEmbedding):
            return self.tok_emb(idx)
        if self.qat_enabled:
            w = fake_quantize_per_channel_int8(self.tok_emb.weight)
            return F.embedding(idx, w)
        return self.tok_emb(idx)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(h)
        if isinstance(self.tok_emb, Int8PackedEmbedding):
            w = self.tok_emb.dequantized_weight(dtype=h.dtype)
            return F.linear(h, w)
        w = (
            fake_quantize_per_channel_int8(self.tok_emb.weight)
            if self.qat_enabled
            else self.tok_emb.weight
        )
        return F.linear(h, w)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.shape
        pos_offset = kv_cache.seq_len if kv_cache is not None else 0
        end_pos = pos_offset + T
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {end_pos} exceeds max_seq_len {self.config.max_seq_len}"
            )

        cos = self.rope_cos[pos_offset:end_pos]
        sin = self.rope_sin[pos_offset:end_pos]

        x = self._embed_tokens(idx)
        v0: Optional[torch.Tensor] = None
        exec_step = 0

        def run_block(block: TransformerBlock, cur_x: torch.Tensor) -> torch.Tensor:
            nonlocal v0, exec_step
            val_alpha = None
            if self.val_lambdas is not None and exec_step > 0 and v0 is not None:
                val_alpha = torch.sigmoid(self.val_lambdas[exec_step])
            out_x, raw_v = block(
                cur_x,
                cos,
                sin,
                exec_step=exec_step,
                v0=v0 if exec_step > 0 else None,
                val_alpha=val_alpha,
                kv_cache=kv_cache,
            )
            if exec_step == 0:
                v0 = raw_v
            exec_step += 1
            return out_x

        for block in self.prelude:
            x = run_block(block, x)

        for loop_idx in range(self.config.n_loops):
            x = x + self.loop_step_emb[loop_idx].view(1, 1, -1).to(x.dtype)
            for block in self.recurrent:
                x = run_block(block, x)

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
                # logits are already normalized log-probabilities from PointerCopyHead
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

        return logits, loss

    def count_parameters(self) -> Dict[str, int]:
        unique_total = sum(p.numel() for p in self.parameters())
        emb_params = sum(p.numel() for p in self.tok_emb.parameters())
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
            "recurrent_core_params": recurrent_params,
            "pointer_copy_params": copy_params,
            "unique_layers": self.config.n_unique_layers,
            "effective_layers": self.config.n_effective_layers,
        }
