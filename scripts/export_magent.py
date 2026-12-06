#!/usr/bin/env python3
"""Export trained MicroAgentLM + ByteBPETokenizer into a single compact binary .magent file (INT8 or INT4 Q4_0)."""

import argparse
import os
import struct
import sys
from typing import BinaryIO, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.config import ModelConfig
from microagent.model import MicroAgentLM
from microagent.quantize import pack_tensor_int8
from microagent.tokenizer import ByteBPETokenizer


MAGIC_V1 = b"MAGENT01"
MAGIC_V2 = b"MAGENT02"
Q4_BLOCK = 32


def write_f32_array(f: BinaryIO, tensor: torch.Tensor) -> None:
    arr = tensor.detach().cpu().float().contiguous().view(-1).tolist()
    f.write(struct.pack(f"<{len(arr)}f", *arr))


def write_qmat_i8(f: BinaryIO, weight: torch.Tensor) -> None:
    """Write per-row symmetric INT8 matrix: (rows, cols, f32 scales[rows], i8 data[rows*cols])."""
    w = weight.detach().cpu().float().contiguous()
    rows, cols = w.shape
    scale = w.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    f.write(struct.pack("<II", rows, cols))
    write_f32_array(f, scale)
    f.write(bytes((q.view(-1).to(torch.uint8)).tolist()))


def write_qmat_q4(f: BinaryIO, weight: torch.Tensor) -> None:
    """Write group-32 symmetric INT4 (Q4_0) matrix: (rows, cols, per-block f16 scale + 16 packed nibble bytes)."""
    w = weight.detach().cpu().float().contiguous()
    rows, cols = w.shape
    assert cols % Q4_BLOCK == 0, f"Q4_0 requires cols multiple of {Q4_BLOCK}, got {cols}"
    blocks = w.view(rows, cols // Q4_BLOCK, Q4_BLOCK)  # (R, NB, 32)
    scales = blocks.abs().amax(dim=-1).clamp(min=1e-8) / 7.0  # (R, NB)
    # Quantize to [-7, 7], shift by +8 into [1, 15] unsigned nibbles
    q = torch.clamp(torch.round(blocks / scales.unsqueeze(-1)), -7.0, 7.0).to(torch.int32) + 8  # (R, NB, 32)
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch.uint8)  # (R, NB, 16)
    scales_f16 = scales.to(torch.float16).view(torch.uint16)  # (R, NB)

    f.write(struct.pack("<II", rows, cols))
    # Interleave per block: [u16 f16_scale, 16 bytes packed nibbles] -> 18 bytes / 32 weights (4.5 bits/weight!)
    buf = bytearray()
    sc_list = scales_f16.reshape(-1).tolist()
    pk_list = packed.reshape(-1, 16).tolist()
    for sc_u16, nibs in zip(sc_list, pk_list):
        buf.extend(struct.pack("<H", sc_u16))
        buf.extend(bytes(nibs))
    f.write(buf)


def write_qmat(f: BinaryIO, weight: torch.Tensor, quant_mode: int) -> None:
    if quant_mode == 1:
        write_qmat_i8(f, weight)
    elif quant_mode == 2:
        write_qmat_q4(f, weight)
    else:
        raise ValueError(f"Unsupported quant_mode={quant_mode}")


def _is_v3_model(cfg: ModelConfig) -> bool:
    return bool(
        cfg.ffn_type != "swiglu"
        or cfg.use_canon
        or cfg.use_gated_attn
        or cfg.use_norm_vr
        or cfg.use_x0_skip
        or cfg.use_depth_norm_scale
    )


def export_model(ckpt_path: str, tok_path: str, out_path: str, quant: str = "i8") -> float:
    quant_mode = 1 if quant == "i8" else 2
    tok = ByteBPETokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MicroAgentLM(cfg).eval()
    model.load_state_dict(ckpt["state_dict"])

    is_v3 = _is_v3_model(cfg)
    ffn_type_id = 1 if cfg.ffn_type == "relu2" else 0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        # 1. Magic + Config header
        f.write(MAGIC_V2 if is_v3 else MAGIC_V1)
        f.write(
            struct.pack(
                "<16Iff",
                cfg.vocab_size,
                cfg.max_seq_len,
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ff,
                cfg.prelude_layers,
                cfg.recurrent_layers,
                cfg.n_loops,
                cfg.coda_layers,
                cfg.copy_dim,
                cfg.special_token_cutoff,
                1 if cfg.use_qk_norm else 0,
                1 if cfg.use_value_residual else 0,
                1 if cfg.use_pointer_copy else 0,
                quant_mode,
                float(cfg.rope_theta),
                float(cfg.norm_eps),
            )
        )
        if is_v3:
            f.write(
                struct.pack(
                    "<7I",
                    ffn_type_id,
                    1 if cfg.use_canon else 0,
                    int(cfg.canon_kernel),
                    1 if cfg.use_gated_attn else 0,
                    1 if cfg.use_norm_vr else 0,
                    1 if cfg.use_x0_skip else 0,
                    1 if cfg.use_depth_norm_scale else 0,
                )
            )

        # 2. Embedded BPE Tokenizer
        f.write(struct.pack("<I", len(tok.special_tokens)))
        for st in tok.special_tokens:
            raw = st.encode("utf-8")
            f.write(struct.pack("<H", len(raw)))
            f.write(raw)
        f.write(struct.pack("<I", len(tok.merges)))
        for a, b in tok.merges:
            f.write(struct.pack("<II", a, b))

        # 3. Tied Token Embeddings (always INT8 or Q4 matching quant_mode)
        write_qmat(f, model.tok_emb.weight, quant_mode)

        # 4. Unique Transformer Blocks in deterministic order: prelude -> recurrent -> coda
        all_blocks = list(model.prelude) + list(model.recurrent) + list(model.coda)
        for blk in all_blocks:
            write_f32_array(f, blk.norm1.weight)
            if is_v3 and cfg.use_canon:
                # Transpose (d_model, 1, K) -> (K, d_model) for contiguous AVX2 streaming conv!
                write_f32_array(f, blk.canon_a.conv.weight.squeeze(1).t().contiguous())
            write_qmat(f, blk.attn.wq.weight, quant_mode)
            write_qmat(f, blk.attn.wk.weight, quant_mode)
            write_qmat(f, blk.attn.wv.weight, quant_mode)
            write_qmat(f, blk.attn.wo.weight, quant_mode)
            if cfg.use_qk_norm:
                write_f32_array(f, blk.attn.q_norm.weight)
                write_f32_array(f, blk.attn.k_norm.weight)
            if is_v3 and cfg.use_gated_attn:
                write_f32_array(f, blk.attn.w_attn_gate.weight)
            write_f32_array(f, blk.norm2.weight)
            if is_v3 and cfg.use_canon:
                write_f32_array(f, blk.canon_c.conv.weight.squeeze(1).t().contiguous())
            if ffn_type_id == 1:
                # ReLU^2 FFN: row-major w_up + COLUMN-MAJOR transposed w_down [d_ff][d_model] for sparse zero-skipping!
                write_qmat(f, blk.ffn.w_up.weight, quant_mode)
                write_qmat(f, blk.ffn.w_down.weight.t().contiguous(), quant_mode)
            else:
                write_qmat(f, blk.ffn.w_gate.weight, quant_mode)
                write_qmat(f, blk.ffn.w_up.weight, quant_mode)
                write_qmat(f, blk.ffn.w_down.weight, quant_mode)

        # 5. Loop step embeddings, Value Residual gates, x0 skip gates, Final RMSNorm
        write_f32_array(f, model.loop_step_emb)
        if cfg.use_value_residual:
            if is_v3 and cfg.use_norm_vr:
                # Precompute exact (c_local, c_v0) = sc * (a1, a2) / sqrt(a1^2 + a2^2 + 1e-8)
                a1 = model.vr_a1.detach().cpu().float()
                a2 = model.vr_a2.detach().cpu().float()
                sc = model.vr_sc.detach().cpu().float()
                denom = torch.sqrt(a1 * a1 + a2 * a2 + 1e-8)
                write_f32_array(f, sc * a1 / denom)
                write_f32_array(f, sc * a2 / denom)
            else:
                write_f32_array(f, model.val_lambdas)
        if is_v3 and cfg.use_x0_skip:
            write_f32_array(f, model.xr_lambdas)
            write_f32_array(f, model.x0_lambdas)
        write_f32_array(f, model.norm_f.weight)

        # 6. PointerCopyHead (keep compact copy head in INT8 even in Q4 mode for razor-sharp copying!)
        if cfg.use_pointer_copy:
            pc = model.pointer_copy
            write_qmat_i8(f, pc.q_proj.weight)
            write_qmat_i8(f, pc.k_proj.weight)
            write_f32_array(f, pc.q_norm.weight)
            write_f32_array(f, pc.k_norm.weight)
            write_f32_array(f, pc.gate_proj.weight)
            write_f32_array(f, pc.gate_proj.bias)
            write_f32_array(f, pc.log_scale)

    mb = os.path.getsize(out_path) / (1024 * 1024)
    fmt = "MAGENT02" if is_v3 else "MAGENT01"
    print(f"[export] Wrote {out_path} ({fmt} {quant.upper()}) -> {mb:.3f} MB ({os.path.getsize(out_path):,} bytes)", flush=True)
    return mb


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MicroAgentLM to compact .magent binary for Rust engine")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage3_fp32.pt")
    parser.add_argument("--checkpoint-q4", type=str, default="", help="Optional separate Q4_0 QAT checkpoint for --out-q4")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--out-i8", type=str, default="checkpoints/micro_agent_i8.magent")
    parser.add_argument("--out-q4", type=str, default="checkpoints/micro_agent_q4.magent")
    args = parser.parse_args()

    if args.out_i8:
        export_model(args.checkpoint, args.tokenizer, args.out_i8, quant="i8")
    if args.out_q4:
        q4_src = args.checkpoint_q4 if args.checkpoint_q4 else args.checkpoint
        export_model(q4_src, args.tokenizer, args.out_q4, quant="q4")


if __name__ == "__main__":
    main()
