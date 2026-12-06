//! MicroAgentLM in pure Rust: Recurrent Depth + Value Residuals + Pointer-Copy Head + RoPE + QK-Norm + SwiGLU + GQA + Zero-Alloc Arena.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::simd::{dot_f32, f16_to_f32, matvec_i8, rmsnorm, rmsnorm_inplace, QMat, QMatI8, QMatQ4, Q4_BLOCK};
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
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub norm2: Vec<f32>,
    pub w_gate: QMat,
    pub w_up: QMat,
    pub w_down: QMat,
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
    pub loop_step_emb: Vec<f32>, // [n_loops * d_model]
    pub val_alphas: Vec<f32>,    // precomputed sigmoid(val_lambdas) [n_effective_layers]
    pub norm_f: Vec<f32>,
    pub pointer_copy: Option<PointerCopyWeights>,
    pub rope_cos: Vec<f32>, // [max_seq_len * (head_dim / 2)]
    pub rope_sin: Vec<f32>,
}

/// Pre-allocated per-session KV-cache + Pointer-Copy key/ID cache (zero heap allocations during decode).
#[derive(Clone)]
pub struct KVCache {
    pub seq_len: usize,
    pub max_seq_len: usize,
    pub kv_dim: usize,
    pub copy_dim: usize,
    /// Layout: [exec_step][pos * kv_dim .. (pos + 1) * kv_dim]
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub copy_k: Vec<f32>,
    pub token_ids: Vec<usize>,
}

impl KVCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        let n_eff = cfg.n_effective_layers();
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let cap = cfg.max_seq_len * kv_dim;
        let copy_dim = if cfg.use_pointer_copy { cfg.copy_dim } else { 0 };
        Self {
            seq_len: 0,
            max_seq_len: cfg.max_seq_len,
            kv_dim,
            copy_dim,
            k: (0..n_eff).map(|_| vec![0.0f32; cap]).collect(),
            v: (0..n_eff).map(|_| vec![0.0f32; cap]).collect(),
            copy_k: vec![0.0f32; cfg.max_seq_len * copy_dim],
            token_ids: vec![0usize; cfg.max_seq_len],
        }
    }

    pub fn copy_from(&mut self, src: &KVCache) {
        self.seq_len = src.seq_len;
        let n = src.seq_len * self.kv_dim;
        if n > 0 {
            for i in 0..self.k.len() {
                self.k[i][..n].copy_from_slice(&src.k[i][..n]);
                self.v[i][..n].copy_from_slice(&src.v[i][..n]);
            }
            if self.copy_dim > 0 {
                let cn = src.seq_len * self.copy_dim;
                self.copy_k[..cn].copy_from_slice(&src.copy_k[..cn]);
                self.token_ids[..src.seq_len].copy_from_slice(&src.token_ids[..src.seq_len]);
            }
        }
    }
}

/// Reusable zero-allocation scratchpad arena for single-token forward passes.
pub struct Scratch {
    pub x: Vec<f32>,
    pub xb: Vec<f32>,
    pub xb2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub v0: Vec<f32>,
    pub att: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub h_final: Vec<f32>,
    pub logits: Vec<f32>,
    pub copy_q: Vec<f32>,
    pub copy_k: Vec<f32>,
    pub copy_scores: Vec<f32>,
}

impl Scratch {
    pub fn new(cfg: &ModelConfig) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        Self {
            x: vec![0.0; cfg.d_model],
            xb: vec![0.0; cfg.d_model],
            xb2: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            v0: vec![0.0; kv_dim],
            att: vec![0.0; cfg.max_seq_len],
            gate: vec![0.0; cfg.d_ff],
            up: vec![0.0; cfg.d_ff],
            h_final: vec![0.0; cfg.d_model],
            logits: vec![0.0; cfg.vocab_size],
            copy_q: vec![0.0; cfg.copy_dim],
            copy_k: vec![0.0; cfg.copy_dim],
            copy_scores: vec![0.0; cfg.max_seq_len],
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
        assert_eq!(&magic, b"MAGENT01", "Invalid .magent magic header");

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
        };

        // Tokenizer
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
        let tokenizer = ByteBPETokenizer::new(special_tokens, merges);

        // Tied embeddings
        let tok_emb = read_qmat(&mut r, quant_mode)?;

        // Unique Transformer blocks
        let n_unique = cfg.n_unique_layers();
        let mut blocks = Vec::with_capacity(n_unique);
        for _ in 0..n_unique {
            let norm1 = read_f32_vec(&mut r, cfg.d_model)?;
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
            let norm2 = read_f32_vec(&mut r, cfg.d_model)?;
            let w_gate = read_qmat(&mut r, quant_mode)?;
            let w_up = read_qmat(&mut r, quant_mode)?;
            let w_down = read_qmat(&mut r, quant_mode)?;
            blocks.push(BlockWeights {
                norm1,
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                norm2,
                w_gate,
                w_up,
                w_down,
            });
        }

        let loop_step_emb = read_f32_vec(&mut r, cfg.n_loops * cfg.d_model)?;
        let val_alphas = if cfg.use_value_residual {
            let lambdas = read_f32_vec(&mut r, cfg.n_effective_layers())?;
            lambdas.into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect()
        } else {
            Vec::new()
        };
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

        // Precompute RoPE cos/sin table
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
                val_alphas,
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

        // 1. Pre-Norm + QKV projections
        rmsnorm(&mut sc.xb, &sc.x, &blk.norm1, self.cfg.norm_eps);
        blk.wq.matvec(&mut sc.q, &sc.xb);
        blk.wk.matvec(&mut sc.k, &sc.xb);
        blk.wv.matvec(&mut sc.v, &sc.xb);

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

        // 4. Value Residual Connection
        if exec_step == 0 {
            sc.v0.copy_from_slice(&sc.v);
        } else if self.cfg.use_value_residual {
            let alpha = self.val_alphas[exec_step];
            let one_m = 1.0 - alpha;
            for i in 0..kv_dim {
                sc.v[i] = one_m * sc.v[i] + alpha * sc.v0[i];
            }
        }

        // 5. Write K, V to cache[exec_step] at position `pos`
        let off = pos * kv_dim;
        cache.k[exec_step][off..off + kv_dim].copy_from_slice(&sc.k);
        cache.v[exec_step][off..off + kv_dim].copy_from_slice(&sc.v);

        // 6. GQA Multi-Head Causal Attention over 0..=pos
        let k_all = &cache.k[exec_step];
        let v_all = &cache.v[exec_step];
        let seq_end = pos + 1;

        for h in 0..nh {
            let kv_h = h / n_rep;
            let q_head = &sc.q[h * hd..(h + 1) * hd];
            let kv_head_off = kv_h * hd;

            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_end {
                let k_off = t * kv_dim + kv_head_off;
                let s = dot_f32(q_head, &k_all[k_off..k_off + hd]) * inv_sqrt_hd;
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

            let out_head = &mut sc.xb[h * hd..(h + 1) * hd];
            for j in 0..hd {
                out_head[j] = 0.0;
            }
            for t in 0..seq_end {
                let w = sc.att[t] * inv_sum;
                let v_off = t * kv_dim + kv_head_off;
                let v_head = &v_all[v_off..v_off + hd];
                for j in 0..hd {
                    out_head[j] += w * v_head[j];
                }
            }
        }

        // 7. Output projection + residual
        blk.wo.matvec(&mut sc.xb2, &sc.xb);
        for i in 0..d {
            sc.x[i] += sc.xb2[i];
        }

        // 8. Pre-Norm + SwiGLU FFN + residual
        rmsnorm(&mut sc.xb, &sc.x, &blk.norm2, self.cfg.norm_eps);
        blk.w_gate.matvec(&mut sc.gate, &sc.xb);
        blk.w_up.matvec(&mut sc.up, &sc.xb);
        for i in 0..self.cfg.d_ff {
            let g = sc.gate[i];
            sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
        }
        blk.w_down.matvec(&mut sc.xb2, &sc.gate);
        for i in 0..d {
            sc.x[i] += sc.xb2[i];
        }
    }

    /// Forward a single token at `cache.seq_len`, updating KV-cache and optionally computing final logits.
    /// Set `compute_logits = false` during prompt/observation prefill for non-final tokens to skip lm_head!
    pub fn forward_token(
        &self,
        token_id: usize,
        cache: &mut KVCache,
        sc: &mut Scratch,
        compute_logits: bool,
    ) {
        let pos = cache.seq_len;
        assert!(pos < self.cfg.max_seq_len, "KVCache overflow");

        // 1. Token embedding lookup
        self.tok_emb.dequant_row(token_id, &mut sc.x);

        let mut exec_step = 0usize;
        let pre_end = self.cfg.prelude_layers;
        let rec_end = pre_end + self.cfg.recurrent_layers;

        // 2. Prelude layers
        for b in 0..pre_end {
            self.run_block(&self.blocks[b], exec_step, pos, cache, sc);
            exec_step += 1;
        }

        // 3. Recurrent reasoning core looped n_loops times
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

        // 4. Coda layers
        for b in rec_end..self.blocks.len() {
            self.run_block(&self.blocks[b], exec_step, pos, cache, sc);
            exec_step += 1;
        }

        // 5. Final RMSNorm
        rmsnorm(&mut sc.h_final, &sc.x, &self.norm_f, self.cfg.norm_eps);

        // 6. Always update PointerCopy key/token cache at `pos`!
        if let Some(ref pc) = self.pointer_copy {
            let cd = self.cfg.copy_dim;
            matvec_i8(&mut sc.copy_k, &sc.h_final, &pc.k_proj);
            rmsnorm_inplace(&mut sc.copy_k, &pc.k_norm, self.cfg.norm_eps);
            cache.copy_k[pos * cd..(pos + 1) * cd].copy_from_slice(&sc.copy_k);
            cache.token_ids[pos] = token_id;
        }

        cache.seq_len = pos + 1;

        if !compute_logits {
            return;
        }

        // 7. Tied LM head projection
        self.tok_emb.matvec(&mut sc.logits, &sc.h_final);

        // 8. Differentiable Pointer-Copy Head blending into final log-probabilities
        if let Some(ref pc) = self.pointer_copy {
            let cd = self.cfg.copy_dim;
            let seq_len = cache.seq_len;
            matvec_i8(&mut sc.copy_q, &sc.h_final, &pc.q_proj);
            rmsnorm_inplace(&mut sc.copy_q, &pc.q_norm, self.cfg.norm_eps);

            let mut max_cs = f32::NEG_INFINITY;
            let mut has_any = false;
            for j in 0..seq_len {
                if cache.token_ids[j] >= self.cfg.special_token_cutoff {
                    let s = dot_f32(&sc.copy_q, &cache.copy_k[j * cd..(j + 1) * cd]) * pc.scale;
                    sc.copy_scores[j] = s;
                    if s > max_cs {
                        max_cs = s;
                    }
                    has_any = true;
                } else {
                    sc.copy_scores[j] = f32::NEG_INFINITY;
                }
            }

            // Softmax over vocab logits -> P_vocab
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

            // Learned copy gate g_t = sigmoid(w_gate . h + b)
            let gate_logit = dot_f32(&pc.gate_w, &sc.h_final) + pc.gate_b;
            let gate = 1.0 / (1.0 + (-gate_logit).exp());
            let one_m_g = 1.0 - gate;

            for v in sc.logits.iter_mut() {
                *v = one_m_g * (*v * inv_v);
            }

            // Softmax copy_scores and scatter-add gate * alpha_j onto sc.logits[token_ids[j]]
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
