//! MicroAgentLM in pure Rust: W8A8/W4A8 AVX2 + Head-Major Contiguous KV-Cache + Recurrent Depth + Value Residuals + Pointer-Copy Head.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::simd::{
    attn_weighted_sum_f16, canon_step, dot_f32, dot_f32_f16, f16_to_f32, f32_slice_to_f16,
    matvec_w8a8, rmsnorm, rmsnorm_inplace, rmsnorm_scaled, sparse_relu2_down, QMat, QMatI8, QMatQ4,
    QuantAct, Q4_BLOCK,
};
use crate::tokenizer::ByteBPETokenizer;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub prelude_layers: usize,
    pub recurrent_layers: usize,
    pub n_loops: usize,
    pub coda_layers: usize,
    pub copy_dim: usize,
    pub special_token_cutoff: usize,
    pub use_qk_norm: bool,
    pub use_value_residual: bool,
    pub use_pointer_copy: bool,
    pub quant_mode: u32, // 1 = INT8, 2 = INT4 Q4_0
    pub rope_theta: f32,
    pub norm_eps: f32,
    // v3 Apex (MAGENT02) architectural flags (all false/0 for MAGENT01!)
    pub ffn_type: u32, // 0 = SwiGLU, 1 = Sparse Column-Major ReLU^2
    pub use_canon: bool,
    pub canon_kernel: usize,
    pub use_gated_attn: bool,
    pub use_norm_vr: bool,
    pub use_x0_skip: bool,
    pub use_depth_norm_scale: bool,
}

impl ModelConfig {
    pub fn n_unique_layers(&self) -> usize {
        self.prelude_layers + self.recurrent_layers + self.coda_layers
    }

    pub fn n_effective_layers(&self) -> usize {
        self.prelude_layers + self.recurrent_layers * self.n_loops + self.coda_layers
    }
}

pub struct BlockWeights {
    pub norm1: Vec<f32>,
    pub canon_a: Vec<f32>, // [canon_kernel * d_model] if use_canon
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub w_attn_gate: Vec<f32>, // [n_heads * d_model] if use_gated_attn
    pub norm2: Vec<f32>,
    pub canon_c: Vec<f32>, // [canon_kernel * d_model] if use_canon
    pub w_gate: Option<QMat>, // Some for SwiGLU, None for ReLU^2
    pub w_up: QMat,
    pub w_down: QMat, // Row-major for SwiGLU, COLUMN-MAJOR [d_ff][d_model] for ReLU^2
}

pub struct PointerCopyWeights {
    pub q_proj: QMatI8,
    pub k_proj: QMatI8,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub gate_b: f32,
    pub scale: f32,
}

pub struct MicroAgentModel {
    pub cfg: ModelConfig,
    pub tok_emb: QMat,
    pub blocks: Vec<BlockWeights>,
    pub loop_step_emb: Vec<f32>,
    pub vr_c_local: Vec<f32>,
    pub vr_c_v0: Vec<f32>,
    pub xr_lambdas: Vec<f32>,
    pub x0_lambdas: Vec<f32>,
    pub depth_norm_scales: Vec<f32>,
    pub norm_f: Vec<f32>,
    pub pointer_copy: Option<PointerCopyWeights>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

/// Head-major contiguous FP16 (u16) per-execution-step KV-cache + Canon-A/C ring history + FP16 Pointer-Copy cache.
/// Cuts KV memory and bandwidth in half (~4.25 MB total at 2,048 tokens) with hardware F16C acceleration!
#[derive(Clone)]
pub struct KVCache {
    pub seq_len: usize,
    pub max_seq_len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub copy_dim: usize,
    /// Layout: [exec_step][kv_h * max_seq_len * head_dim + pos * head_dim ..] stored as IEEE-754 f16 (u16)
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
    /// Streaming Canon history: [exec_step][(canon_kernel - 1) * d_model]
    pub canon_a_hist: Vec<Vec<f32>>,
    pub canon_c_hist: Vec<Vec<f32>>,
    pub copy_k: Vec<u16>,
    pub token_ids: Vec<usize>,
}

impl KVCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        Self::with_capacity(cfg, cfg.max_seq_len)
    }

    pub fn with_capacity(cfg: &ModelConfig, cap_seq_len: usize) -> Self {
        let cap_seq = cap_seq_len.min(cfg.max_seq_len).max(1);
        let n_eff = cfg.n_effective_layers();
        let cap = cfg.n_kv_heads * cap_seq * cfg.head_dim;
        let copy_dim = if cfg.use_pointer_copy { cfg.copy_dim } else { 0 };
        let canon_cap = if cfg.use_canon {
            cfg.canon_kernel.saturating_sub(1) * cfg.d_model
        } else {
            0
        };
        Self {
            seq_len: 0,
            max_seq_len: cap_seq,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            copy_dim,
            k: (0..n_eff).map(|_| vec![0u16; cap]).collect(),
            v: (0..n_eff).map(|_| vec![0u16; cap]).collect(),
            canon_a_hist: if canon_cap > 0 {
                (0..n_eff).map(|_| vec![0.0f32; canon_cap]).collect()
            } else {
                Vec::new()
            },
            canon_c_hist: if canon_cap > 0 {
                (0..n_eff).map(|_| vec![0.0f32; canon_cap]).collect()
            } else {
                Vec::new()
            },
            copy_k: vec![0u16; cap_seq * copy_dim],
            token_ids: vec![0usize; cap_seq],
        }
    }

    pub fn copy_from(&mut self, src: &KVCache) {
        assert!(src.seq_len <= self.max_seq_len, "Destination KVCache capacity too small");
        self.seq_len = src.seq_len;
        if src.seq_len > 0 {
            let src_stride = src.max_seq_len * src.head_dim;
            let dst_stride = self.max_seq_len * self.head_dim;
            let active_len = src.seq_len * self.head_dim;
            for i in 0..self.k.len() {
                for h in 0..self.n_kv_heads {
                    let s_base = h * src_stride;
                    let d_base = h * dst_stride;
                    self.k[i][d_base..d_base + active_len]
                        .copy_from_slice(&src.k[i][s_base..s_base + active_len]);
                    self.v[i][d_base..d_base + active_len]
                        .copy_from_slice(&src.v[i][s_base..s_base + active_len]);
                }
            }
            if self.copy_dim > 0 {
                let cn = src.seq_len * self.copy_dim;
                self.copy_k[..cn].copy_from_slice(&src.copy_k[..cn]);
                self.token_ids[..src.seq_len].copy_from_slice(&src.token_ids[..src.seq_len]);
            }
        }
        // Always copy Canon history (tiny ~18 KB total; ensures clean zero state if src.seq_len == 0!)
        for i in 0..self.canon_a_hist.len() {
            self.canon_a_hist[i].copy_from_slice(&src.canon_a_hist[i]);
            self.canon_c_hist[i].copy_from_slice(&src.canon_c_hist[i]);
        }
    }
}

/// Reusable zero-allocation scratchpad arena (including L1-resident INT8 activation buffer!).
pub struct Scratch {
    pub x: Vec<f32>,
    pub x0: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub v0: Vec<f32>,
    pub att: Vec<f32>,
    pub attn_gates: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub h_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub copy_q: Vec<f32>,
    pub copy_k: Vec<f32>,
    pub copy_scores: Vec<f32>,
    pub qact: QuantAct,
}

impl Scratch {
    pub fn new(cfg: &ModelConfig) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_act = cfg.d_model.max(cfg.d_ff);
        Self {
            x: vec![0.0; cfg.d_model],
            x0: vec![0.0; cfg.d_model],
            xb: vec![0.0; cfg.d_model],
            xb2: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            v0: vec![0.0; kv_dim],
            att: vec![0.0; cfg.max_seq_len],
            attn_gates: vec![1.0; cfg.n_heads],
            gate: vec![0.0; cfg.d_ff],
            up: vec![0.0; cfg.d_ff],
            h_final: vec![0.0; cfg.d_model],
            logits: vec![0.0; cfg.vocab_size],
            copy_q: vec![0.0; cfg.copy_dim],
            copy_k: vec![0.0; cfg.copy_dim],
            copy_scores: vec![0.0; cfg.max_seq_len],
            qact: QuantAct::with_capacity(max_act),
        }
    }
}

// --- Binary Readers ---

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u16<R: Read>(r: &mut R) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R, n: usize) -> std::io::Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn read_qmat_i8<R: Read>(r: &mut R) -> std::io::Result<QMatI8> {
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let scales = read_f32_vec(r, rows)?;
    let mut raw = vec![0u8; rows * cols];
    r.read_exact(&mut raw)?;
    let data: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
    Ok(QMatI8 {
        rows,
        cols,
        scales,
        data,
    })
}

fn read_qmat_q4<R: Read>(r: &mut R) -> std::io::Result<QMatQ4> {
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let blocks_per_row = cols / Q4_BLOCK;
    let total_blocks = rows * blocks_per_row;
    let mut raw = vec![0u8; total_blocks * 18];
    r.read_exact(&mut raw)?;
    let mut scales = Vec::with_capacity(total_blocks);
    let mut nibbles = Vec::with_capacity(total_blocks * 16);
    for blk in raw.chunks_exact(18) {
        let sc_u16 = u16::from_le_bytes([blk[0], blk[1]]);
        scales.push(f16_to_f32(sc_u16));
        nibbles.extend_from_slice(&blk[2..18]);
    }
    Ok(QMatQ4 {
        rows,
        cols,
        blocks_per_row,
        scales,
        nibbles,
    })
}

fn read_qmat<R: Read>(r: &mut R, quant_mode: u32) -> std::io::Result<QMat> {
    if quant_mode == 1 {
        Ok(QMat::I8(read_qmat_i8(r)?))
    } else {
        Ok(QMat::Q4(read_qmat_q4(r)?))
    }
}

impl MicroAgentModel {
    pub fn load<P: AsRef<Path>>(path: P) -> std::io::Result<(Self, ByteBPETokenizer)> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let is_v3 = if &magic == b"MAGENT02" {
            true
        } else if &magic == b"MAGENT01" {
            false
        } else {
            panic!("Invalid .magent magic header (expected MAGENT01 or MAGENT02)");
        };

        let vocab_size = read_u32(&mut r)? as usize;
        let max_seq_len = read_u32(&mut r)? as usize;
        let d_model = read_u32(&mut r)? as usize;
        let n_heads = read_u32(&mut r)? as usize;
        let n_kv_heads = read_u32(&mut r)? as usize;
        let d_ff = read_u32(&mut r)? as usize;
        let prelude_layers = read_u32(&mut r)? as usize;
        let recurrent_layers = read_u32(&mut r)? as usize;
        let n_loops = read_u32(&mut r)? as usize;
        let coda_layers = read_u32(&mut r)? as usize;
        let copy_dim = read_u32(&mut r)? as usize;
        let special_token_cutoff = read_u32(&mut r)? as usize;
        let use_qk_norm = read_u32(&mut r)? != 0;
        let use_value_residual = read_u32(&mut r)? != 0;
        let use_pointer_copy = read_u32(&mut r)? != 0;
        let quant_mode = read_u32(&mut r)?;
        let rope_theta = read_f32(&mut r)?;
        let norm_eps = read_f32(&mut r)?;

        let (ffn_type, use_canon, canon_kernel, use_gated_attn, use_norm_vr, use_x0_skip, use_depth_norm_scale) =
            if is_v3 {
                (
                    read_u32(&mut r)?,
                    read_u32(&mut r)? != 0,
                    read_u32(&mut r)? as usize,
                    read_u32(&mut r)? != 0,
                    read_u32(&mut r)? != 0,
                    read_u32(&mut r)? != 0,
                    read_u32(&mut r)? != 0,
                )
            } else {
                (0u32, false, 4usize, false, false, false, false)
            };

        let cfg = ModelConfig {
            vocab_size,
            max_seq_len,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim: d_model / n_heads,
            d_ff,
            prelude_layers,
            recurrent_layers,
            n_loops,
            coda_layers,
            copy_dim,
            special_token_cutoff,
            use_qk_norm,
            use_value_residual,
            use_pointer_copy,
            quant_mode,
            rope_theta,
            norm_eps,
            ffn_type,
            use_canon,
            canon_kernel,
            use_gated_attn,
            use_norm_vr,
            use_x0_skip,
            use_depth_norm_scale,
        };

        let n_special = read_u32(&mut r)? as usize;
        let mut special_tokens = Vec::with_capacity(n_special);
        for _ in 0..n_special {
            let slen = read_u16(&mut r)? as usize;
            let mut buf = vec![0u8; slen];
            r.read_exact(&mut buf)?;
            special_tokens.push(String::from_utf8(buf).unwrap());
        }
        let n_merges = read_u32(&mut r)? as usize;
        let mut merges = Vec::with_capacity(n_merges);
        for _ in 0..n_merges {
            let a = read_u32(&mut r)? as usize;
            let b = read_u32(&mut r)? as usize;
            merges.push((a, b));
        }
        let ascii_only = vocab_size == n_special + crate::tokenizer::ASCII_BASE_LEN + n_merges;
        let tokenizer = ByteBPETokenizer::new(special_tokens, merges, ascii_only);

        let tok_emb = read_qmat(&mut r, quant_mode)?;

        let n_unique = cfg.n_unique_layers();
        let mut blocks = Vec::with_capacity(n_unique);
        for _ in 0..n_unique {
            let norm1 = read_f32_vec(&mut r, cfg.d_model)?;
            let canon_a = if cfg.use_canon {
                read_f32_vec(&mut r, cfg.canon_kernel * cfg.d_model)?
            } else {
                Vec::new()
            };
            let wq = read_qmat(&mut r, quant_mode)?;
            let wk = read_qmat(&mut r, quant_mode)?;
            let wv = read_qmat(&mut r, quant_mode)?;
            let wo = read_qmat(&mut r, quant_mode)?;
            let (q_norm, k_norm) = if cfg.use_qk_norm {
                (
                    read_f32_vec(&mut r, cfg.head_dim)?,
                    read_f32_vec(&mut r, cfg.head_dim)?,
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let w_attn_gate = if cfg.use_gated_attn {
                read_f32_vec(&mut r, cfg.n_heads * cfg.d_model)?
            } else {
                Vec::new()
            };
            let norm2 = read_f32_vec(&mut r, cfg.d_model)?;
            let canon_c = if cfg.use_canon {
                read_f32_vec(&mut r, cfg.canon_kernel * cfg.d_model)?
            } else {
                Vec::new()
            };
            let (w_gate, w_up, w_down) = if cfg.ffn_type == 1 {
                (
                    None,
                    read_qmat(&mut r, quant_mode)?,
                    read_qmat(&mut r, quant_mode)?,
                )
            } else {
                (
                    Some(read_qmat(&mut r, quant_mode)?),
                    read_qmat(&mut r, quant_mode)?,
                    read_qmat(&mut r, quant_mode)?,
                )
            };
            blocks.push(BlockWeights {
                norm1,
                canon_a,
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                w_attn_gate,
                norm2,
                canon_c,
                w_gate,
                w_up,
                w_down,
            });
        }

        let n_eff = cfg.n_effective_layers();
        let loop_step_emb = read_f32_vec(&mut r, cfg.n_loops * cfg.d_model)?;
        let (vr_c_local, vr_c_v0) = if cfg.use_value_residual {
            if cfg.use_norm_vr {
                (read_f32_vec(&mut r, n_eff)?, read_f32_vec(&mut r, n_eff)?)
            } else {
                let lambdas = read_f32_vec(&mut r, n_eff)?;
                let mut cl = Vec::with_capacity(n_eff);
                let mut cv = Vec::with_capacity(n_eff);
                for v in lambdas {
                    let alpha = 1.0 / (1.0 + (-v).exp());
                    cl.push(1.0 - alpha);
                    cv.push(alpha);
                }
                (cl, cv)
            }
        } else {
            (Vec::new(), Vec::new())
        };
        let (xr_lambdas, x0_lambdas) = if cfg.use_x0_skip {
            (read_f32_vec(&mut r, n_eff)?, read_f32_vec(&mut r, n_eff)?)
        } else {
            (Vec::new(), Vec::new())
        };
        let depth_norm_scales: Vec<f32> = (0..n_eff)
            .map(|step| {
                if cfg.use_depth_norm_scale {
                    1.0 / ((step + 1) as f32).sqrt()
                } else {
                    1.0
                }
            })
            .collect();
        let norm_f = read_f32_vec(&mut r, cfg.d_model)?;

        let pointer_copy = if cfg.use_pointer_copy {
            let q_proj = read_qmat_i8(&mut r)?;
            let k_proj = read_qmat_i8(&mut r)?;
            let q_norm = read_f32_vec(&mut r, cfg.copy_dim)?;
            let k_norm = read_f32_vec(&mut r, cfg.copy_dim)?;
            let gate_w = read_f32_vec(&mut r, cfg.d_model)?;
            let gate_b = read_f32(&mut r)?;
            let log_scale = read_f32(&mut r)?;
            let scale = log_scale.exp().min(32.0) / (cfg.copy_dim as f32).sqrt();
            Some(PointerCopyWeights {
                q_proj,
                k_proj,
                q_norm,
                k_norm,
                gate_w,
                gate_b,
                scale,
            })
        } else {
            None
        };

        let half = cfg.head_dim / 2;
        let mut rope_cos = vec![0.0f32; cfg.max_seq_len * half];
        let mut rope_sin = vec![0.0f32; cfg.max_seq_len * half];
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32))
            .collect();
        for pos in 0..cfg.max_seq_len {
            let base = pos * half;
            for i in 0..half {
                let angle = (pos as f32) * inv_freq[i];
                rope_cos[base + i] = angle.cos();
                rope_sin[base + i] = angle.sin();
            }
        }

        Ok((
            Self {
                cfg,
                tok_emb,
                blocks,
                loop_step_emb,
                vr_c_local,
                vr_c_v0,
                xr_lambdas,
                x0_lambdas,
                depth_norm_scales,
                norm_f,
                pointer_copy,
                rope_cos,
                rope_sin,
            },
            tokenizer,
        ))
    }

    #[inline(always)]
    fn apply_rope_heads(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
        for h in 0..n_heads {
            let head = &mut vec[h * hd..(h + 1) * hd];
            for i in 0..half {
                let x1 = head[2 * i];
                let x2 = head[2 * i + 1];
                let c = cos[i];
                let s = sin[i];
                head[2 * i] = x1 * c - x2 * s;
                head[2 * i + 1] = x1 * s + x2 * c;
            }
        }
    }

    fn run_block(
        &self,
        blk: &BlockWeights,
        exec_step: usize,
        pos: usize,
        cache: &mut KVCache,
        sc: &mut Scratch,
    ) {
        let d = self.cfg.d_model;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let n_rep = nh / nkv;
        let kv_dim = nkv * hd;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let head_stride = cache.max_seq_len * hd;
        let dscale = self.depth_norm_scales[exec_step];

        // 0. Optional x0 Residual Anchor (Modded-NanoGPT / v3 Apex)
        if self.cfg.use_x0_skip {
            let xr = self.xr_lambdas[exec_step];
            let x0w = self.x0_lambdas[exec_step];
            for i in 0..d {
                sc.x[i] = xr * sc.x[i] + x0w * sc.x0[i];
            }
        }

        // 1. Pre-Norm (with fused Depth Norm Scale) + Optional Canon-A + Optional Per-Head Gate precompute
        rmsnorm_scaled(&mut sc.xb, &sc.x, &blk.norm1, self.cfg.norm_eps, dscale);
        if self.cfg.use_canon {
            canon_step(&mut sc.xb, &mut cache.canon_a_hist[exec_step], &blk.canon_a, self.cfg.canon_kernel);
        }
        if self.cfg.use_gated_attn {
            for h in 0..nh {
                let g_logit = dot_f32(&blk.w_attn_gate[h * d..(h + 1) * d], &sc.xb);
                sc.attn_gates[h] = 2.0 / (1.0 + (-g_logit).exp());
            }
        }

        // Quantize activation ONCE for all 3 Q, K, V projections!
        sc.qact.quantize_from(&sc.xb);
        blk.wq.matvec_quant(&mut sc.q, &sc.qact);
        blk.wk.matvec_quant(&mut sc.k, &sc.qact);
        blk.wv.matvec_quant(&mut sc.v, &sc.qact);

        // 2. QK-Norm
        if self.cfg.use_qk_norm {
            for h in 0..nh {
                rmsnorm_inplace(&mut sc.q[h * hd..(h + 1) * hd], &blk.q_norm, self.cfg.norm_eps);
            }
            for h in 0..nkv {
                rmsnorm_inplace(&mut sc.k[h * hd..(h + 1) * hd], &blk.k_norm, self.cfg.norm_eps);
            }
        }

        // 3. RoPE
        self.apply_rope_heads(&mut sc.q, nh, pos);
        self.apply_rope_heads(&mut sc.k, nkv, pos);

        // 4. Value Residual Connection (unified for v2 standard VR & v3 Normalized VR!)
        if exec_step == 0 {
            sc.v0.copy_from_slice(&sc.v);
        } else if self.cfg.use_value_residual {
            let cl = self.vr_c_local[exec_step];
            let cv = self.vr_c_v0[exec_step];
            for i in 0..kv_dim {
                sc.v[i] = cl * sc.v[i] + cv * sc.v0[i];
            }
        }

        // 5. Write K, V into HEAD-MAJOR contiguous FP16 cache[exec_step][kv_h][pos]
        for kv_h in 0..nkv {
            let dst_off = kv_h * head_stride + pos * hd;
            let src_off = kv_h * hd;
            f32_slice_to_f16(&mut cache.k[exec_step][dst_off..dst_off + hd], &sc.k[src_off..src_off + hd]);
            f32_slice_to_f16(&mut cache.v[exec_step][dst_off..dst_off + hd], &sc.v[src_off..src_off + hd]);
        }

        // 6. Contiguous Head-Major FP16 GQA Attention with F16C/AVX2 register-pinned V accumulation + Per-Head Gate
        let k_all = &cache.k[exec_step];
        let v_all = &cache.v[exec_step];
        let seq_end = pos + 1;

        for h in 0..nh {
            let kv_h = h / n_rep;
            let q_head = &sc.q[h * hd..(h + 1) * hd];
            let h_base = kv_h * head_stride;
            let k_head_slice = &k_all[h_base..h_base + seq_end * hd];
            let v_head_slice = &v_all[h_base..h_base + seq_end * hd];

            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_end {
                let s = dot_f32_f16(q_head, &k_head_slice[t * hd..(t + 1) * hd]) * inv_sqrt_hd;
                sc.att[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for t in 0..seq_end {
                let e = (sc.att[t] - max_s).exp();
                sc.att[t] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            for t in 0..seq_end {
                sc.att[t] *= inv_sum;
            }

            let out_head = &mut sc.xb[h * hd..(h + 1) * hd];
            attn_weighted_sum_f16(out_head, &sc.att, v_head_slice, seq_end, hd);
            if self.cfg.use_gated_attn {
                let gh = sc.attn_gates[h];
                for v in out_head.iter_mut() {
                    *v *= gh;
                }
            }
        }

        // 7. Output projection + residual (per-head Q8_0 quantization!)
        sc.qact.quantize_q8_0_from(&sc.xb);
        blk.wo.matvec_quant(&mut sc.xb2, &sc.qact);
        for i in 0..d {
            sc.x[i] += sc.xb2[i];
        }

        // 8. Pre-Norm (with fused Depth Norm Scale) + Optional Canon-C + FFN (Sparse ReLU^2 or SwiGLU)
        rmsnorm_scaled(&mut sc.xb, &sc.x, &blk.norm2, self.cfg.norm_eps, dscale);
        if self.cfg.use_canon {
            canon_step(&mut sc.xb, &mut cache.canon_c_hist[exec_step], &blk.canon_c, self.cfg.canon_kernel);
        }
        sc.qact.quantize_from(&sc.xb);
        if self.cfg.ffn_type == 1 {
            // v3 Apex: ReLU^2 + Sparse Column-Major w_down (skips ~71-85% zeros, exact FP32 squared act!)
            blk.w_up.matvec_quant(&mut sc.up, &sc.qact);
            sparse_relu2_down(&mut sc.xb2, &sc.up, &blk.w_down);
        } else {
            // v2 SwiGLU backward compatibility
            blk.w_gate.as_ref().unwrap().matvec_quant(&mut sc.gate, &sc.qact);
            blk.w_up.matvec_quant(&mut sc.up, &sc.qact);
            for i in 0..self.cfg.d_ff {
                let g = sc.gate[i];
                sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
            }
            sc.qact.quantize_q8_0_from(&sc.gate);
            blk.w_down.matvec_quant(&mut sc.xb2, &sc.qact);
        }
        for i in 0..d {
            sc.x[i] += sc.xb2[i];
        }
    }

    pub fn forward_token(
        &self,
        token_id: usize,
        cache: &mut KVCache,
        sc: &mut Scratch,
        compute_logits: bool,
    ) {
        let pos = cache.seq_len;
        assert!(pos < cache.max_seq_len && pos < self.cfg.max_seq_len, "KVCache overflow");

        self.tok_emb.dequant_row(token_id, &mut sc.x);
        if self.cfg.use_x0_skip {
            sc.x0.copy_from_slice(&sc.x);
        }

        let mut exec_step = 0usize;
        let pre_end = self.cfg.prelude_layers;
        let rec_end = pre_end + self.cfg.recurrent_layers;

        for b in 0..pre_end {
            self.run_block(&self.blocks[b], exec_step, pos, cache, sc);
            exec_step += 1;
        }
        for loop_idx in 0..self.cfg.n_loops {
            let emb_off = loop_idx * self.cfg.d_model;
            for i in 0..self.cfg.d_model {
                sc.x[i] += self.loop_step_emb[emb_off + i];
            }
            for b in pre_end..rec_end {
                self.run_block(&self.blocks[b], exec_step, pos, cache, sc);
                exec_step += 1;
            }
        }
        for b in rec_end..self.blocks.len() {
            self.run_block(&self.blocks[b], exec_step, pos, cache, sc);
            exec_step += 1;
        }

        // Final RMSNorm + Quantize h_final ONCE for PointerCopy (k, q) AND Tied LM Head!
        rmsnorm(&mut sc.h_final, &sc.x, &self.norm_f, self.cfg.norm_eps);
        sc.qact.quantize_from(&sc.h_final);

        if let Some(ref pc) = self.pointer_copy {
            let cd = self.cfg.copy_dim;
            matvec_w8a8(&mut sc.copy_k, &sc.qact, &pc.k_proj);
            rmsnorm_inplace(&mut sc.copy_k, &pc.k_norm, self.cfg.norm_eps);
            f32_slice_to_f16(&mut cache.copy_k[pos * cd..(pos + 1) * cd], &sc.copy_k);
            cache.token_ids[pos] = token_id;
        }

        cache.seq_len = pos + 1;
        if !compute_logits {
            return;
        }

        // Tied LM Head (reuses already-quantized h_final!)
        self.tok_emb.matvec_quant(&mut sc.logits, &sc.qact);

        // Pointer-Copy Head blending into final log-probabilities
        if let Some(ref pc) = self.pointer_copy {
            let cd = self.cfg.copy_dim;
            let seq_len = cache.seq_len;
            matvec_w8a8(&mut sc.copy_q, &sc.qact, &pc.q_proj);
            rmsnorm_inplace(&mut sc.copy_q, &pc.q_norm, self.cfg.norm_eps);

            let mut max_cs = f32::NEG_INFINITY;
            let mut has_any = false;
            for j in 0..seq_len {
                if cache.token_ids[j] >= self.cfg.special_token_cutoff {
                    let s = dot_f32_f16(&sc.copy_q, &cache.copy_k[j * cd..(j + 1) * cd]) * pc.scale;
                    sc.copy_scores[j] = s;
                    if s > max_cs {
                        max_cs = s;
                    }
                    has_any = true;
                } else {
                    sc.copy_scores[j] = f32::NEG_INFINITY;
                }
            }

            let mut max_v = f32::NEG_INFINITY;
            for &v in sc.logits.iter() {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_v = 0.0f32;
            for v in sc.logits.iter_mut() {
                let e = (*v - max_v).exp();
                *v = e;
                sum_v += e;
            }
            let inv_v = 1.0 / sum_v;

            if !has_any {
                for v in sc.logits.iter_mut() {
                    *v = (*v * inv_v).max(1e-9).ln();
                }
                return;
            }

            let gate_logit = dot_f32(&pc.gate_w, &sc.h_final) + pc.gate_b;
            let gate = 1.0 / (1.0 + (-gate_logit).exp());
            let one_m_g = 1.0 - gate;

            for v in sc.logits.iter_mut() {
                *v = one_m_g * (*v * inv_v);
            }

            let mut sum_c = 0.0f32;
            for j in 0..seq_len {
                if sc.copy_scores[j].is_finite() {
                    let e = (sc.copy_scores[j] - max_cs).exp();
                    sc.copy_scores[j] = e;
                    sum_c += e;
                } else {
                    sc.copy_scores[j] = 0.0;
                }
            }
            let scale_c = gate / sum_c;
            for j in 0..seq_len {
                let w = sc.copy_scores[j];
                if w > 0.0 {
                    sc.logits[cache.token_ids[j]] += w * scale_c;
                }
            }

            for v in sc.logits.iter_mut() {
                *v = (*v).max(1e-9).ln();
            }
        }
    }
}
