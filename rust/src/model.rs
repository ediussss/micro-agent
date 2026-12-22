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

// Deterministic 31-bit-safe odd primes matching microagent/model.py BIT-FOR-BIT!
const ENGRAM_HASH_M0: [u64; 16] = [
    2654435761, 1597334677, 2246822519, 3266489917,
    1103515245, 1664525131, 2147483629, 1846887523,
    1327217885, 2038074743, 1794246731, 2097152011,
    1402946737, 1938475621, 1618033989, 2113929221,
];
const ENGRAM_HASH_M1: [u64; 16] = [
    1914728197, 2131131137, 1456789123, 1739284751,
    2019283747, 1298374651, 1876543219, 1538291047,
    2089172639, 1647382913, 1987654321, 1423567891,
    1765432109, 2109876543, 1357924681, 1891234567,
];
const ENGRAM_HASH_M2: [u64; 16] = [
    1234567891, 1982736451, 1654321097, 2048192837,
    1777777779, 1398765431, 2123456789, 1512345679,
    1834567891, 1476543217, 2065432109, 1698765433,
    1954321097, 1312345673, 1789012349, 2001234569,
];
const ENGRAM_HASH_C0: [u64; 16] = [
    1013904223, 1442695041, 1680712349, 1966134567,
    1258291721, 1548586319, 1824261409, 2038072819,
    1122334457, 1399999997, 1611111113, 1888888881,
    1299709123, 1500450271, 1733333339, 1999999973,
];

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
    // v6-Pro (MAGENT03) Frontier flags (all false/0 for MAGENT01/MAGENT02!)
    pub use_moe: bool,
    pub n_routed_experts: usize,
    pub n_active_experts: usize,
    pub d_shared_ff: usize,
    pub d_expert_ff: usize,
    pub use_engram: bool,
    pub engram_buckets: usize,
    pub engram_heads: usize,
    pub engram_dim: usize,
    pub engram_exec_steps: Vec<usize>,
    pub local_window: usize,
    pub local_rope_theta: f32,
    pub global_exec_steps: Vec<usize>,
    // v7-Agent (MAGENT04) LoopMoE information flow (arXiv:2611.34276)
    pub use_loop_fusion: bool,
}

impl ModelConfig {
    pub fn n_unique_layers(&self) -> usize {
        self.prelude_layers + self.recurrent_layers + self.coda_layers
    }

    pub fn n_effective_layers(&self) -> usize {
        self.prelude_layers + self.recurrent_layers * self.n_loops + self.coda_layers
    }

    #[inline(always)]
    pub fn is_global_step(&self, exec_step: usize) -> bool {
        self.local_window == 0 || self.global_exec_steps.contains(&exec_step)
    }

    #[inline(always)]
    pub fn kv_cap_for_step(&self, exec_step: usize, cap_seq: usize) -> usize {
        if self.is_global_step(exec_step) {
            cap_seq
        } else {
            cap_seq.min(self.local_window)
        }
    }
}

pub struct MoeWeights {
    pub shared_up: QMat,
    pub shared_down: QMat,      // COLUMN-MAJOR [d_shared_ff][d_model]
    pub w_router: Vec<f32>,     // [n_routed_experts * d_model]
    pub expert_bias: Vec<f32>,  // [n_routed_experts]
    pub experts_up: Vec<QMat>,
    pub experts_down: Vec<QMat>, // COLUMN-MAJOR [d_expert_ff][d_model]
}

pub struct EngramLayerWeights {
    pub tables: Vec<QMatI8>, // 2 * engram_heads tables of [engram_buckets, engram_dim]
    pub w_k: QMatI8,         // [d_model, d_model]
    pub w_v: QMatI8,         // [d_model, d_model]
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub canon: Vec<f32>,     // [canon_kernel * d_model]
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
    pub w_gate: Option<QMat>, // Some for SwiGLU, None for ReLU^2/MoE
    pub w_up: Option<QMat>,
    pub w_down: Option<QMat>, // Row-major for SwiGLU, COLUMN-MAJOR [d_ff][d_model] for ReLU^2
    pub moe: Option<MoeWeights>,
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
    pub engram_canon_map: Vec<u16>,
    pub engram_layers: Vec<EngramLayerWeights>,
    pub loop_ret_gate: Vec<f32>, // sigmoid-activated retention gate [d_model]
    pub loop_in_gate: Vec<f32>,  // sigmoid-activated input injection gate [d_model]
    pub pc_alpha: Vec<f32>,      // Prelude->Coda residual weight [d_model]
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub rope_cos_local: Vec<f32>,
    pub rope_sin_local: Vec<f32>,
}

/// Head-major contiguous FP16 (u16) per-execution-step KV-cache (Hybrid Local Ring + Global 2K)
/// + Canon-A/C ring history + Engram suffix/canon streaming state + FP16 Pointer-Copy cache.
#[derive(Clone)]
pub struct KVCache {
    pub seq_len: usize,
    pub max_seq_len: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub copy_dim: usize,
    pub step_kv_cap: Vec<usize>,
    /// Layout: [exec_step][kv_h * step_kv_cap[exec_step] * head_dim + slot * head_dim ..] stored as IEEE-754 f16 (u16)
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
    /// Streaming Canon history: [exec_step][(canon_kernel - 1) * d_model]
    pub canon_a_hist: Vec<Vec<f32>>,
    pub canon_c_hist: Vec<Vec<f32>>,
    /// Streaming Engram history: [engram_slot][(canon_kernel - 1) * d_model] + last 2 canonical token IDs
    pub engram_canon_hist: Vec<Vec<f32>>,
    pub engram_prev1: u64,
    pub engram_prev2: u64,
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
        let copy_dim = if cfg.use_pointer_copy { cfg.copy_dim } else { 0 };
        let canon_cap = if cfg.use_canon {
            cfg.canon_kernel.saturating_sub(1) * cfg.d_model
        } else {
            0
        };
        let engram_canon_cap = if cfg.use_engram {
            cfg.canon_kernel.saturating_sub(1) * cfg.d_model
        } else {
            0
        };
        let step_kv_cap: Vec<usize> = (0..n_eff)
            .map(|step| cfg.kv_cap_for_step(step, cap_seq))
            .collect();
        let k = (0..n_eff)
            .map(|step| vec![0u16; cfg.n_kv_heads * step_kv_cap[step] * cfg.head_dim])
            .collect();
        let v = (0..n_eff)
            .map(|step| vec![0u16; cfg.n_kv_heads * step_kv_cap[step] * cfg.head_dim])
            .collect();
        Self {
            seq_len: 0,
            max_seq_len: cap_seq,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            copy_dim,
            step_kv_cap,
            k,
            v,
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
            engram_canon_hist: if engram_canon_cap > 0 {
                (0..cfg.engram_exec_steps.len())
                    .map(|_| vec![0.0f32; engram_canon_cap])
                    .collect()
            } else {
                Vec::new()
            },
            engram_prev1: 0,
            engram_prev2: 0,
            copy_k: vec![0u16; cap_seq * copy_dim],
            token_ids: vec![0usize; cap_seq],
        }
    }

    pub fn copy_from(&mut self, src: &KVCache) {
        assert!(src.seq_len <= self.max_seq_len, "Destination KVCache capacity too small");
        self.seq_len = src.seq_len;
        if src.seq_len > 0 {
            for i in 0..self.k.len() {
                let s_cap = src.step_kv_cap[i];
                let d_cap = self.step_kv_cap[i];
                let copy_slots = src.seq_len.min(s_cap).min(d_cap);
                let src_stride = s_cap * self.head_dim;
                let dst_stride = d_cap * self.head_dim;
                let active_len = copy_slots * self.head_dim;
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
        for i in 0..self.canon_a_hist.len() {
            self.canon_a_hist[i].copy_from_slice(&src.canon_a_hist[i]);
            self.canon_c_hist[i].copy_from_slice(&src.canon_c_hist[i]);
        }
        for i in 0..self.engram_canon_hist.len() {
            self.engram_canon_hist[i].copy_from_slice(&src.engram_canon_hist[i]);
        }
        self.engram_prev1 = src.engram_prev1;
        self.engram_prev2 = src.engram_prev2;
    }
}

/// Reusable zero-allocation scratchpad arena (including L1-resident INT8 activation buffer!).
pub struct Scratch {
    pub x: Vec<f32>,
    pub x0: Vec<f32>,
    pub h_prelude: Vec<f32>,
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
    pub moe_tmp: Vec<f32>,
    pub router_raw: Vec<f32>,
    pub router_sel: Vec<f32>,
    pub engram_e: Vec<f32>,
    pub engram_k: Vec<f32>,
    pub engram_v: Vec<f32>,
    pub engram_qn: Vec<f32>,
    pub engram_kn: Vec<f32>,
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
        let max_ff = cfg.d_ff.max(cfg.d_shared_ff).max(cfg.d_expert_ff);
        let max_act = cfg.d_model.max(max_ff);
        Self {
            x: vec![0.0; cfg.d_model],
            x0: vec![0.0; cfg.d_model],
            h_prelude: vec![0.0; if cfg.use_loop_fusion { cfg.d_model } else { 0 }],
            xb: vec![0.0; cfg.d_model],
            xb2: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            v0: vec![0.0; kv_dim],
            att: vec![0.0; cfg.max_seq_len],
            attn_gates: vec![1.0; cfg.n_heads],
            gate: vec![0.0; max_ff],
            up: vec![0.0; max_ff],
            moe_tmp: vec![0.0; cfg.d_model],
            router_raw: vec![0.0; cfg.n_routed_experts.max(1)],
            router_sel: vec![0.0; cfg.n_routed_experts.max(1)],
            engram_e: vec![0.0; cfg.d_model],
            engram_k: vec![0.0; cfg.d_model],
            engram_v: vec![0.0; cfg.d_model],
            engram_qn: vec![0.0; cfg.d_model],
            engram_kn: vec![0.0; cfg.d_model],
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
        let (is_v3, is_v6, is_v7) = if &magic == b"MAGENT04" {
            (true, true, true)
        } else if &magic == b"MAGENT03" {
            (true, true, false)
        } else if &magic == b"MAGENT02" {
            (true, false, false)
        } else if &magic == b"MAGENT01" {
            (false, false, false)
        } else {
            panic!("Invalid .magent magic header (expected MAGENT01, MAGENT02, MAGENT03, or MAGENT04)");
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

        let (
            use_moe,
            n_routed_experts,
            n_active_experts,
            d_shared_ff,
            d_expert_ff,
            use_engram,
            engram_buckets,
            engram_heads,
            engram_dim,
            local_window,
            local_rope_theta,
            engram_exec_steps,
            global_exec_steps,
        ) = if is_v6 {
            let um = read_u32(&mut r)? != 0;
            let nre = read_u32(&mut r)? as usize;
            let nae = read_u32(&mut r)? as usize;
            let dsf = read_u32(&mut r)? as usize;
            let def = read_u32(&mut r)? as usize;
            let ue = read_u32(&mut r)? != 0;
            let eb = read_u32(&mut r)? as usize;
            let eh = read_u32(&mut r)? as usize;
            let ed = read_u32(&mut r)? as usize;
            let lw = read_u32(&mut r)? as usize;
            let lrt = read_f32(&mut r)?;
            let n_es = read_u32(&mut r)? as usize;
            let mut es = Vec::with_capacity(n_es);
            for _ in 0..n_es {
                es.push(read_u32(&mut r)? as usize);
            }
            let n_gs = read_u32(&mut r)? as usize;
            let mut gs = Vec::with_capacity(n_gs);
            for _ in 0..n_gs {
                gs.push(read_u32(&mut r)? as usize);
            }
            (um, nre, nae, dsf, def, ue, eb, eh, ed, lw, lrt, es, gs)
        } else {
            (false, 0, 0, 0, 0, false, 0, 0, 0, 0, 10000.0f32, Vec::new(), Vec::new())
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
            use_moe,
            n_routed_experts,
            n_active_experts,
            d_shared_ff,
            d_expert_ff,
            use_engram,
            engram_buckets,
            engram_heads,
            engram_dim,
            engram_exec_steps,
            local_window,
            local_rope_theta,
            global_exec_steps,
            use_loop_fusion: is_v7,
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
            let (w_gate, w_up, w_down, moe) = if cfg.use_moe {
                let shared_up = QMat::I8(read_qmat_i8(&mut r)?);
                let shared_down = QMat::I8(read_qmat_i8(&mut r)?);
                let w_router = read_f32_vec(&mut r, cfg.n_routed_experts * cfg.d_model)?;
                let expert_bias = read_f32_vec(&mut r, cfg.n_routed_experts)?;
                let mut experts_up = Vec::with_capacity(cfg.n_routed_experts);
                let mut experts_down = Vec::with_capacity(cfg.n_routed_experts);
                for _ in 0..cfg.n_routed_experts {
                    experts_up.push(QMat::I8(read_qmat_i8(&mut r)?));
                    experts_down.push(QMat::I8(read_qmat_i8(&mut r)?));
                }
                (
                    None,
                    None,
                    None,
                    Some(MoeWeights {
                        shared_up,
                        shared_down,
                        w_router,
                        expert_bias,
                        experts_up,
                        experts_down,
                    }),
                )
            } else if cfg.ffn_type == 1 {
                (
                    None,
                    Some(read_qmat(&mut r, quant_mode)?),
                    Some(read_qmat(&mut r, quant_mode)?),
                    None,
                )
            } else {
                (
                    Some(read_qmat(&mut r, quant_mode)?),
                    Some(read_qmat(&mut r, quant_mode)?),
                    Some(read_qmat(&mut r, quant_mode)?),
                    None,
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
                moe,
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

        let (engram_canon_map, engram_layers) = if is_v6 && cfg.use_engram {
            let mut cmap = Vec::with_capacity(cfg.vocab_size);
            for _ in 0..cfg.vocab_size {
                cmap.push(read_u16(&mut r)?);
            }
            let n_el = cfg.engram_exec_steps.len();
            let mut elayers = Vec::with_capacity(n_el);
            for _ in 0..n_el {
                let mut tables = Vec::with_capacity(2 * cfg.engram_heads);
                for _ in 0..(2 * cfg.engram_heads) {
                    tables.push(read_qmat_i8(&mut r)?);
                }
                let w_k = read_qmat_i8(&mut r)?;
                let w_v = read_qmat_i8(&mut r)?;
                let q_norm = read_f32_vec(&mut r, cfg.d_model)?;
                let k_norm = read_f32_vec(&mut r, cfg.d_model)?;
                let canon = read_f32_vec(&mut r, cfg.canon_kernel * cfg.d_model)?;
                elayers.push(EngramLayerWeights {
                    tables,
                    w_k,
                    w_v,
                    q_norm,
                    k_norm,
                    canon,
                });
            }
            (cmap, elayers)
        } else {
            (Vec::new(), Vec::new())
        };

        let (loop_ret_gate, loop_in_gate, pc_alpha) = if is_v7 {
            let ret_raw = read_f32_vec(&mut r, cfg.d_model)?;
            let in_raw = read_f32_vec(&mut r, cfg.d_model)?;
            let pca = read_f32_vec(&mut r, cfg.d_model)?;
            let ret_sig = ret_raw.into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let in_sig = in_raw.into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            (ret_sig, in_sig, pca)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let build_rope = |theta: f32| -> (Vec<f32>, Vec<f32>) {
            let half = cfg.head_dim / 2;
            let mut rc = vec![0.0f32; cfg.max_seq_len * half];
            let mut rs = vec![0.0f32; cfg.max_seq_len * half];
            let inv_freq: Vec<f32> = (0..half)
                .map(|i| 1.0 / theta.powf((2 * i) as f32 / cfg.head_dim as f32))
                .collect();
            for pos in 0..cfg.max_seq_len {
                let base = pos * half;
                for i in 0..half {
                    let angle = (pos as f32) * inv_freq[i];
                    rc[base + i] = angle.cos();
                    rs[base + i] = angle.sin();
                }
            }
            (rc, rs)
        };
        let (rope_cos, rope_sin) = build_rope(cfg.rope_theta);
        let (rope_cos_local, rope_sin_local) = if cfg.local_window > 0 {
            build_rope(cfg.local_rope_theta)
        } else {
            (Vec::new(), Vec::new())
        };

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
                engram_canon_map,
                engram_layers,
                loop_ret_gate,
                loop_in_gate,
                pc_alpha,
                rope_cos,
                rope_sin,
                rope_cos_local,
                rope_sin_local,
            },
            tokenizer,
        ))
    }

    #[inline(always)]
    fn apply_rope_heads(&self, vec: &mut [f32], n_heads: usize, pos: usize, is_global: bool) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        let (rc, rs) = if is_global || self.rope_cos_local.is_empty() {
            (&self.rope_cos, &self.rope_sin)
        } else {
            (&self.rope_cos_local, &self.rope_sin_local)
        };
        let cos = &rc[pos * half..(pos + 1) * half];
        let sin = &rs[pos * half..(pos + 1) * half];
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

    fn run_engram(
        &self,
        slot: usize,
        c0: u64,
        c1: u64,
        c2: u64,
        cache: &mut KVCache,
        sc: &mut Scratch,
    ) {
        let el = &self.engram_layers[slot];
        let d = self.cfg.d_model;
        let nh = self.cfg.engram_heads;
        let ed = self.cfg.engram_dim;
        let p = self.cfg.engram_buckets as u64;
        let base_s = (slot * 8) % 16;

        // O(1) Multi-head 2-gram + 3-gram INT8 table lookups -> concatenated sc.engram_e[0..d]
        for hi in 0..nh {
            let s = base_s + hi;
            let b_idx = (((c1 * ENGRAM_HASH_M1[s]) ^ (c0 * ENGRAM_HASH_M0[s]) ^ ENGRAM_HASH_C0[s]) % p) as usize;
            let tbl = &el.tables[hi];
            let scale = tbl.scales[b_idx];
            let src = &tbl.data[b_idx * ed..(b_idx + 1) * ed];
            let dst = &mut sc.engram_e[hi * ed..(hi + 1) * ed];
            for j in 0..ed {
                dst[j] = (src[j] as f32) * scale;
            }
        }
        for hi in 0..nh {
            let s = base_s + 4 + hi;
            let b_idx = (((c2 * ENGRAM_HASH_M2[s]) ^ (c1 * ENGRAM_HASH_M1[s]) ^ (c0 * ENGRAM_HASH_M0[s]) ^ ENGRAM_HASH_C0[s]) % p) as usize;
            let tbl = &el.tables[nh + hi];
            let scale = tbl.scales[b_idx];
            let src = &tbl.data[b_idx * ed..(b_idx + 1) * ed];
            let dst = &mut sc.engram_e[(nh + hi) * ed..(nh + hi + 1) * ed];
            for j in 0..ed {
                dst[j] = (src[j] as f32) * scale;
            }
        }

        // Quantize sc.engram_e ONCE for both W_K and W_V!
        sc.qact.quantize_from(&sc.engram_e);
        matvec_w8a8(&mut sc.engram_k, &sc.qact, &el.w_k);
        matvec_w8a8(&mut sc.engram_v, &sc.qact, &el.w_v);

        // Context-aware RMSNorm dot-product gate
        rmsnorm(&mut sc.engram_qn, &sc.x, &el.q_norm, self.cfg.norm_eps);
        rmsnorm(&mut sc.engram_kn, &sc.engram_k, &el.k_norm, self.cfg.norm_eps);
        let gate_logit = dot_f32(&sc.engram_qn, &sc.engram_kn) / (d as f32).sqrt();
        let alpha = 1.0 / (1.0 + (-gate_logit).exp());
        for i in 0..d {
            sc.engram_v[i] *= alpha;
        }
        // Causal Canon-1D residual
        canon_step(&mut sc.engram_v, &mut cache.engram_canon_hist[slot], &el.canon, self.cfg.canon_kernel);
        for i in 0..d {
            sc.x[i] += sc.engram_v[i];
        }
    }

    fn run_block(
        &self,
        blk: &BlockWeights,
        exec_step: usize,
        pos: usize,
        c0: u64,
        c1: u64,
        c2: u64,
        cache: &mut KVCache,
        sc: &mut Scratch,
    ) {
        // -1. Optional DeepSeek Engram O(1) Conditional Memory right before this execution step
        if self.cfg.use_engram {
            for (slot, &step_num) in self.cfg.engram_exec_steps.iter().enumerate() {
                if step_num == exec_step {
                    self.run_engram(slot, c0, c1, c2, cache, sc);
                }
            }
        }

        let d = self.cfg.d_model;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let n_rep = nh / nkv;
        let kv_dim = nkv * hd;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let is_global = self.cfg.is_global_step(exec_step);
        let cap_len = cache.step_kv_cap[exec_step];
        let head_stride = cap_len * hd;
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

        // 3. RoPE (Global 50K or Local 10K!)
        self.apply_rope_heads(&mut sc.q, nh, pos, is_global);
        self.apply_rope_heads(&mut sc.k, nkv, pos, is_global);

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

        // 5. Write K, V into HEAD-MAJOR contiguous FP16 cache (Ring slot for Local SWA, linear for Global!)
        let write_slot = if is_global { pos } else { pos % cap_len };
        for kv_h in 0..nkv {
            let dst_off = kv_h * head_stride + write_slot * hd;
            let src_off = kv_h * hd;
            f32_slice_to_f16(&mut cache.k[exec_step][dst_off..dst_off + hd], &sc.k[src_off..src_off + hd]);
            f32_slice_to_f16(&mut cache.v[exec_step][dst_off..dst_off + hd], &sc.v[src_off..src_off + hd]);
        }

        // 6. Contiguous Head-Major FP16 GQA Attention (Permutation-invariant ring scan for Local W=256!)
        let k_all = &cache.k[exec_step];
        let v_all = &cache.v[exec_step];
        let seq_end = if is_global { pos + 1 } else { (pos + 1).min(cap_len) };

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

        // 8. Pre-Norm (with fused Depth Norm Scale) + Optional Canon-C + FFN (DeepSeekMoE, ReLU^2, or SwiGLU)
        rmsnorm_scaled(&mut sc.xb, &sc.x, &blk.norm2, self.cfg.norm_eps, dscale);
        if self.cfg.use_canon {
            canon_step(&mut sc.xb, &mut cache.canon_c_hist[exec_step], &blk.canon_c, self.cfg.canon_kernel);
        }
        sc.qact.quantize_from(&sc.xb);
        if let Some(ref moe) = blk.moe {
            // v6-Pro Fine-Grained ReLU^2 DeepSeekMoE: 1 Shared + Top-K Routed Experts!
            let ds = self.cfg.d_shared_ff;
            let de = self.cfg.d_expert_ff;
            let ne = self.cfg.n_routed_experts;
            let tk = self.cfg.n_active_experts;

            // Always-on shared expert -> sc.xb2
            moe.shared_up.matvec_quant(&mut sc.up[..ds], &sc.qact);
            sparse_relu2_down(&mut sc.xb2, &sc.up[..ds], &moe.shared_down);

            // Router logits -> sigmoid + aux-free bias selection -> Top-K normalized sigmoid weights
            for e in 0..ne {
                let logit = dot_f32(&moe.w_router[e * d..(e + 1) * d], &sc.xb);
                let sig = 1.0 / (1.0 + (-logit).exp());
                sc.router_raw[e] = sig;
                sc.router_sel[e] = sig + moe.expert_bias[e];
            }
            // Select top-K distinct experts (stack array, zero heap alloc)
            let mut chosen_idx = [0usize; 8];
            let mut chosen_w = [0.0f32; 8];
            let mut sum_w = 0.0f32;
            for k in 0..tk {
                let mut best_e = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for e in 0..ne {
                    let s = sc.router_sel[e];
                    if s > best_s {
                        best_s = s;
                        best_e = e;
                    }
                }
                sc.router_sel[best_e] = f32::NEG_INFINITY;
                chosen_idx[k] = best_e;
                let rw = sc.router_raw[best_e];
                chosen_w[k] = rw;
                sum_w += rw;
            }
            let inv_w = 1.0 / (sum_w + 1e-8);
            for k in 0..tk {
                let e = chosen_idx[k];
                let wk = chosen_w[k] * inv_w;
                moe.experts_up[e].matvec_quant(&mut sc.up[..de], &sc.qact);
                sparse_relu2_down(&mut sc.moe_tmp, &sc.up[..de], &moe.experts_down[e]);
                for i in 0..d {
                    sc.xb2[i] += wk * sc.moe_tmp[i];
                }
            }
        } else if self.cfg.ffn_type == 1 {
            // v3/v5 Apex: ReLU^2 + Sparse Column-Major w_down (skips ~71-85% zeros, exact FP32 squared act!)
            let df = self.cfg.d_ff;
            blk.w_up.as_ref().unwrap().matvec_quant(&mut sc.up[..df], &sc.qact);
            sparse_relu2_down(&mut sc.xb2, &sc.up[..df], blk.w_down.as_ref().unwrap());
        } else {
            // v2 SwiGLU backward compatibility
            let df = self.cfg.d_ff;
            blk.w_gate.as_ref().unwrap().matvec_quant(&mut sc.gate[..df], &sc.qact);
            blk.w_up.as_ref().unwrap().matvec_quant(&mut sc.up[..df], &sc.qact);
            for i in 0..df {
                let g = sc.gate[i];
                sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
            }
            sc.qact.quantize_q8_0_from(&sc.gate[..df]);
            blk.w_down.as_ref().unwrap().matvec_quant(&mut sc.xb2, &sc.qact);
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

        let (c0, c1, c2) = if self.cfg.use_engram {
            let cur_c = self.engram_canon_map[token_id] as u64;
            let prev1 = if pos >= 1 { cache.engram_prev1 } else { 0 };
            let prev2 = if pos >= 2 { cache.engram_prev2 } else { 0 };
            cache.engram_prev2 = prev1;
            cache.engram_prev1 = cur_c;
            (cur_c, prev1, prev2)
        } else {
            (0, 0, 0)
        };

        self.tok_emb.dequant_row(token_id, &mut sc.x);
        if self.cfg.use_x0_skip {
            sc.x0.copy_from_slice(&sc.x);
        }

        let mut exec_step = 0usize;
        let pre_end = self.cfg.prelude_layers;
        let rec_end = pre_end + self.cfg.recurrent_layers;

        for b in 0..pre_end {
            self.run_block(&self.blocks[b], exec_step, pos, c0, c1, c2, cache, sc);
            exec_step += 1;
        }
        if self.cfg.use_loop_fusion {
            sc.h_prelude.copy_from_slice(&sc.x);
        }
        for loop_idx in 0..self.cfg.n_loops {
            if loop_idx > 0 && self.cfg.use_loop_fusion {
                for i in 0..self.cfg.d_model {
                    sc.x[i] = self.loop_ret_gate[i] * sc.x[i] + self.loop_in_gate[i] * sc.h_prelude[i];
                }
            }
            let emb_off = loop_idx * self.cfg.d_model;
            for i in 0..self.cfg.d_model {
                sc.x[i] += self.loop_step_emb[emb_off + i];
            }
            for b in pre_end..rec_end {
                self.run_block(&self.blocks[b], exec_step, pos, c0, c1, c2, cache, sc);
                exec_step += 1;
            }
        }
        if self.cfg.use_loop_fusion {
            for i in 0..self.cfg.d_model {
                sc.x[i] += self.pc_alpha[i] * sc.h_prelude[i];
            }
        }
        for b in rec_end..self.blocks.len() {
            self.run_block(&self.blocks[b], exec_step, pos, c0, c1, c2, cache, sc);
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
