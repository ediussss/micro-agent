//! Ultra-fast AVX2/FMA W8A8 (vpmaddubsw/vpmaddwd) & W4A8 integer SIMD kernels with Q8_0 block quantization & 4-row register tiling.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const Q4_BLOCK: usize = 32;
pub const Q8_BLOCK: usize = 32;

/// Convert IEEE-754 binary16 (u16) to f32.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Convert f32 to IEEE-754 binary16 (u16) with round-to-nearest-even (portable scalar fallback).
#[inline(always)]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF; // Clamp finite overflow to max finite f16 (65504.0) instead of Inf!
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        let round = (m >> 13) + ((m >> 12) & 1);
        return sign | (round as u16);
    }
    let half_mant = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (half_mant & 0x0080_0000) != 0 {
        let e2 = e + 1;
        if e2 >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e2 as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((half_mant >> 13) as u16)
}

/// Convert a slice of f32 values to IEEE-754 f16 (u16) using hardware F16C when available.
#[inline(always)]
pub fn f32_slice_to_f16(dst: &mut [u16], src: &[f32]) {
    let n = src.len();
    #[cfg(target_arch = "x86_64")]
    {
        if (n & 7) == 0 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
            unsafe {
                f32_slice_to_f16_f16c(dst, src);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] = f32_to_f16(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f32_slice_to_f16_f16c(dst: &mut [u16], src: &[f32]) {
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let vf = _mm256_loadu_ps(sp.add(i));
        let vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dp.add(i) as *mut __m128i, vh);
        i += 8;
    }
}

pub struct QMatI8 {
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub data: Vec<i8>,
}

pub struct QMatQ4 {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub scales: Vec<f32>,
    pub nibbles: Vec<u8>,
}

pub enum QMat {
    I8(QMatI8),
    Q4(QMatQ4),
}

/// Pre-quantized L1-resident activation vector supporting BOTH fast per-vector INT8 and outlier-safe Q8_0 (block-32)!
pub struct QuantAct {
    pub q: Vec<i8>,
    pub abs_q: Vec<u8>,
    pub scale: f32,
    pub blk_scales: Vec<f32>,
    pub len: usize,
    pub is_blocked: bool,
}

impl QuantAct {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            q: vec![0i8; cap],
            abs_q: vec![0u8; cap],
            scale: 1.0,
            blk_scales: vec![1.0; (cap + Q8_BLOCK - 1) / Q8_BLOCK],
            len: 0,
            is_blocked: false,
        }
    }

    /// Fast per-vector symmetric INT8 quantization (AVX2 vectorized for 32-aligned vectors!).
    #[inline]
    pub fn quantize_from(&mut self, x: &[f32]) {
        let n = x.len();
        self.len = n;
        self.is_blocked = false;
        #[cfg(target_arch = "x86_64")]
        {
            if (n & 31) == 0 && is_x86_feature_detected!("avx2") {
                unsafe {
                    self.scale = quantize_vec_avx2(x.as_ptr(), self.q.as_mut_ptr(), self.abs_q.as_mut_ptr(), n);
                }
                return;
            }
        }
        let mut max_abs = 0.0f32;
        for i in 0..n {
            let a = x[i].abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = (max_abs / 127.0).max(1e-8);
        let inv = 1.0 / scale;
        self.scale = scale;
        for i in 0..n {
            let v = (x[i] * inv).round().clamp(-127.0, 127.0) as i32;
            self.q[i] = v as i8;
            self.abs_q[i] = v.unsigned_abs() as u8;
        }
    }

    /// Outlier-safe block-32 Q8_0 quantization (AVX2 vectorized!).
    #[inline]
    pub fn quantize_q8_0_from(&mut self, x: &[f32]) {
        let n = x.len();
        self.len = n;
        self.is_blocked = true;
        let nb = n / Q8_BLOCK;
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    let xp = x.as_ptr();
                    let qp = self.q.as_mut_ptr();
                    let ap = self.abs_q.as_mut_ptr();
                    let bp = self.blk_scales.as_mut_ptr();
                    for b in 0..nb {
                        let off = b * Q8_BLOCK;
                        *bp.add(b) = quantize_blk32_avx2(xp.add(off), qp.add(off), ap.add(off));
                    }
                }
                return;
            }
        }
        for b in 0..nb {
            let off = b * Q8_BLOCK;
            let mut max_abs = 0.0f32;
            for i in 0..Q8_BLOCK {
                let a = x[off + i].abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let sc = (max_abs / 127.0).max(1e-8);
            let inv = 1.0 / sc;
            self.blk_scales[b] = sc;
            for i in 0..Q8_BLOCK {
                let v = (x[off + i] * inv).round().clamp(-127.0, 127.0) as i32;
                self.q[off + i] = v as i8;
                self.abs_q[off + i] = v.unsigned_abs() as u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(m128);
    let m2 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, m2);
    _mm_cvtss_f32(_mm_max_ss(m2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_store_32_i8(v0: __m256, v1: __m256, v2: __m256, v3: __m256, vinv: __m256, qp: *mut i8, ap: *mut u8) {
    let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv));
    let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv));
    let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv));
    let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv));
    let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
    let packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    let q = _mm256_max_epi8(packed, _mm256_set1_epi8(-127));
    let aq = _mm256_abs_epi8(q);
    _mm256_storeu_si256(qp as *mut __m256i, q);
    _mm256_storeu_si256(ap as *mut __m256i, aq);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_blk32_avx2(xp: *const f32, qp: *mut i8, ap: *mut u8) -> f32 {
    let sign_mask = _mm256_set1_ps(-0.0);
    let v0 = _mm256_loadu_ps(xp);
    let v1 = _mm256_loadu_ps(xp.add(8));
    let v2 = _mm256_loadu_ps(xp.add(16));
    let v3 = _mm256_loadu_ps(xp.add(24));
    let m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    let m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    let max_abs = hmax256_ps(_mm256_max_ps(m01, m23));
    let scale = (max_abs / 127.0).max(1e-8);
    let vinv = _mm256_set1_ps(1.0 / scale);
    pack_store_32_i8(v0, v1, v2, v3, vinv, qp, ap);
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_vec_avx2(xp: *const f32, qp: *mut i8, ap: *mut u8, n: usize) -> f32 {
    let sign_mask = _mm256_set1_ps(-0.0);
    let mut vmax0 = _mm256_setzero_ps();
    let mut vmax1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        let a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(i)));
        let a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(i + 8)));
        let a2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(i + 16)));
        let a3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(i + 24)));
        vmax0 = _mm256_max_ps(vmax0, _mm256_max_ps(a0, a1));
        vmax1 = _mm256_max_ps(vmax1, _mm256_max_ps(a2, a3));
        i += 32;
    }
    let max_abs = hmax256_ps(_mm256_max_ps(vmax0, vmax1));
    let scale = (max_abs / 127.0).max(1e-8);
    let vinv = _mm256_set1_ps(1.0 / scale);
    let mut j = 0;
    while j + 32 <= n {
        pack_store_32_i8(
            _mm256_loadu_ps(xp.add(j)),
            _mm256_loadu_ps(xp.add(j + 8)),
            _mm256_loadu_ps(xp.add(j + 16)),
            _mm256_loadu_ps(xp.add(j + 24)),
            vinv,
            qp.add(j),
            ap.add(j),
        );
        j += 32;
    }
    scale
}

impl QMat {
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            QMat::I8(m) => m.rows,
            QMat::Q4(m) => m.rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            QMat::I8(m) => m.cols,
            QMat::Q4(m) => m.cols,
        }
    }

    pub fn dequant_row(&self, row: usize, dst: &mut [f32]) {
        match self {
            QMat::I8(m) => {
                let s = m.scales[row];
                let off = row * m.cols;
                let src = &m.data[off..off + m.cols];
                for i in 0..m.cols {
                    dst[i] = (src[i] as f32) * s;
                }
            }
            QMat::Q4(m) => {
                let nb = m.blocks_per_row;
                let sb = row * nb;
                for b in 0..nb {
                    let sc = m.scales[sb + b];
                    let p_off = (sb + b) * 16;
                    let d_off = b * Q4_BLOCK;
                    for k in 0..16 {
                        let byte = m.nibbles[p_off + k];
                        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        dst[d_off + 2 * k] = q0 * sc;
                        dst[d_off + 2 * k + 1] = q1 * sc;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn matvec_quant(&self, out: &mut [f32], qx: &QuantAct) {
        match self {
            QMat::I8(m) => matvec_w8a8(out, qx, m),
            QMat::Q4(m) => matvec_w4a8(out, qx, m),
        }
    }
}

#[inline(always)]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline(always)]
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * weight[i];
    }
}

/// RMSNorm with fused scalar multiplier (e.g. Depth Norm Scale 1/sqrt(exec_step + 1) at zero extra cost!).
#[inline(always)]
pub fn rmsnorm_scaled(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32, scale: f32) {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = scale / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Streaming causal depthwise 1D residual conv (Canon-A / Canon-C):
/// Computes x_out = x + sum_{k=0..K-1} w[k] * hist[k] (with hist[K-1] = x_in) and shifts the (K-1)-slot history buffer.
#[inline(always)]
pub fn canon_step(x: &mut [f32], hist: &mut [f32], w: &[f32], kernel_size: usize) {
    let d = x.len();
    #[cfg(target_arch = "x86_64")]
    {
        if kernel_size == 4 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                canon_step_k4_avx2(x, hist, w);
            }
            return;
        }
    }
    let km1 = kernel_size - 1;
    for i in 0..d {
        let cur = x[i];
        let mut acc = cur + w[km1 * d + i] * cur;
        for k in 0..km1 {
            acc += w[k * d + i] * hist[k * d + i];
        }
        for k in 0..km1.saturating_sub(1) {
            hist[k * d + i] = hist[(k + 1) * d + i];
        }
        if km1 > 0 {
            hist[(km1 - 1) * d + i] = cur;
        }
        x[i] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn canon_step_k4_avx2(x: &mut [f32], hist: &mut [f32], w: &[f32]) {
    let d = x.len();
    let xp = x.as_mut_ptr();
    let hp0 = hist.as_mut_ptr();
    let hp1 = hp0.add(d);
    let hp2 = hp0.add(2 * d);
    let wp0 = w.as_ptr();
    let wp1 = wp0.add(d);
    let wp2 = wp0.add(2 * d);
    let wp3 = wp0.add(3 * d);

    let mut i = 0;
    while i + 8 <= d {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vh0 = _mm256_loadu_ps(hp0.add(i));
        let vh1 = _mm256_loadu_ps(hp1.add(i));
        let vh2 = _mm256_loadu_ps(hp2.add(i));

        _mm256_storeu_ps(hp0.add(i), vh1);
        _mm256_storeu_ps(hp1.add(i), vh2);
        _mm256_storeu_ps(hp2.add(i), vx);

        let mut acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp3.add(i)), vx, vx);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp2.add(i)), vh2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp1.add(i)), vh1, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(wp0.add(i)), vh0, acc);
        _mm256_storeu_ps(xp.add(i), acc);
        i += 8;
    }
    while i < d {
        let cur = *xp.add(i);
        let h0 = *hp0.add(i);
        let h1 = *hp1.add(i);
        let h2 = *hp2.add(i);
        *hp0.add(i) = h1;
        *hp1.add(i) = h2;
        *hp2.add(i) = cur;
        *xp.add(i) = cur + *wp3.add(i) * cur + *wp2.add(i) * h2 + *wp1.add(i) * h1 + *wp0.add(i) * h0;
        i += 1;
    }
}

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[inline(always)]
pub fn attn_weighted_sum(out: &mut [f32], weights: &[f32], v_head_base: &[f32], seq_end: usize, hd: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if hd == 32 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                attn_weighted_sum_hd32_avx2(out, weights, v_head_base, seq_end);
            }
            return;
        }
    }
    for j in 0..hd {
        out[j] = 0.0;
    }
    for t in 0..seq_end {
        let w = weights[t];
        let v_row = &v_head_base[t * hd..(t + 1) * hd];
        for j in 0..hd {
            out[j] += w * v_row[j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attn_weighted_sum_hd32_avx2(out: &mut [f32], weights: &[f32], v_head_base: &[f32], seq_end: usize) {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let vp = v_head_base.as_ptr();
    let wp = weights.as_ptr();
    for t in 0..seq_end {
        let wv = _mm256_set1_ps(*wp.add(t));
        let row = vp.add(t * 32);
        acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row), acc0);
        acc1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row.add(8)), acc1);
        acc2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row.add(16)), acc2);
        acc3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row.add(24)), acc3);
    }

    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, acc0);
    _mm256_storeu_ps(op.add(8), acc1);
    _mm256_storeu_ps(op.add(16), acc2);
    _mm256_storeu_ps(op.add(24), acc3);
}

/// Dot product of FP32 query vector with FP16 (u16) KV/copy key vector (hardware F16C + AVX2/FMA).
#[inline(always)]
pub fn dot_f32_f16(a: &[f32], b_f16: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f32_f16_avx2(a, b_f16) };
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * f16_to_f32(b_f16[i]);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2(a: &[f32], b_f16: &[u16]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b_f16.as_ptr();
    if n == 32 {
        // Exact 1-cache-line unrolled fast path for head_dim == 32!
        let b0 = _mm256_cvtph_ps(_mm_loadu_si128(bp as *const __m128i));
        let b1 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(8) as *const __m128i));
        let b2 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(16) as *const __m128i));
        let b3 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(24) as *const __m128i));
        let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(ap), b0);
        let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(ap.add(8)), b1);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(16)), b2, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(24)), b3, acc1);
        return hsum256_ps(_mm256_add_ps(acc0, acc1));
    }
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let b0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
        let b1 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), b0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), b1, acc1);
        i += 16;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let b0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i) as *const __m128i));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), b0, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *ap.add(i) * f16_to_f32(*bp.add(i));
        i += 1;
    }
    sum
}

/// Weighted attention V-sum over FP16 (u16) head-major KV cache (exact 1 cache line / token for hd == 32!).
#[inline(always)]
pub fn attn_weighted_sum_f16(
    out: &mut [f32],
    weights: &[f32],
    v_head_base: &[u16],
    seq_end: usize,
    hd: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if hd == 32
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            unsafe {
                attn_weighted_sum_f16_hd32_avx2(out, weights, v_head_base, seq_end);
            }
            return;
        }
    }
    for j in 0..hd {
        out[j] = 0.0;
    }
    for t in 0..seq_end {
        let w = weights[t];
        let v_row = &v_head_base[t * hd..(t + 1) * hd];
        for j in 0..hd {
            out[j] += w * f16_to_f32(v_row[j]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attn_weighted_sum_f16_hd32_avx2(
    out: &mut [f32],
    weights: &[f32],
    v_head_base: &[u16],
    seq_end: usize,
) {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let vp = v_head_base.as_ptr();
    let wp = weights.as_ptr();
    for t in 0..seq_end {
        if t + 4 < seq_end {
            _mm_prefetch(vp.add((t + 4) * 32) as *const i8, _MM_HINT_T0);
        }
        let wv = _mm256_set1_ps(*wp.add(t));
        let row = vp.add(t * 32);
        acc0 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128(row as *const __m128i)), acc0);
        acc1 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128(row.add(8) as *const __m128i)), acc1);
        acc2 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128(row.add(16) as *const __m128i)), acc2);
        acc3 = _mm256_fmadd_ps(wv, _mm256_cvtph_ps(_mm_loadu_si128(row.add(24) as *const __m128i)), acc3);
    }

    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, acc0);
    _mm256_storeu_ps(op.add(8), acc1);
    _mm256_storeu_ps(op.add(16), acc2);
    _mm256_storeu_ps(op.add(24), acc3);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x55);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        i += 16;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

pub fn matvec_w8a8(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            let has_fma = is_x86_feature_detected!("fma");
            unsafe {
                if qx.is_blocked && has_fma && w.cols == 192 && (w.rows & 3) == 0 {
                    matvec_w8a8_q80_c192_avx2(out, qx, w);
                } else if qx.is_blocked && has_fma && w.cols == 128 && (w.rows & 3) == 0 {
                    matvec_w8a8_q80_c128_avx2(out, qx, w);
                } else if qx.is_blocked && has_fma && (w.cols & 31) == 0 {
                    matvec_w8a8_q80_avx2(out, qx, w);
                } else if !qx.is_blocked && w.cols == 192 && (w.rows & 3) == 0 {
                    matvec_w8a8_c192_avx2(out, qx, w);
                } else if !qx.is_blocked && w.cols == 128 && (w.rows & 3) == 0 {
                    matvec_w8a8_c128_avx2(out, qx, w);
                } else if !qx.is_blocked {
                    matvec_w8a8_generic_avx2(out, qx, w);
                } else {
                    // Fallback to scalar if blocked without FMA
                    let cols = w.cols;
                    let nb = cols / Q8_BLOCK;
                    for r in 0..w.rows {
                        let mut total = 0.0f32;
                        for b in 0..nb {
                            let off = b * Q8_BLOCK;
                            let mut sum = 0i32;
                            for i in 0..Q8_BLOCK {
                                sum += (w.data[r * cols + off + i] as i32) * (qx.q[off + i] as i32);
                            }
                            total += (sum as f32) * qx.blk_scales[b];
                        }
                        out[r] = total * w.scales[r];
                    }
                }
            }
            return;
        }
    }
    let cols = w.cols;
    if qx.is_blocked {
        let nb = cols / Q8_BLOCK;
        for r in 0..w.rows {
            let mut total = 0.0f32;
            for b in 0..nb {
                let off = b * Q8_BLOCK;
                let mut sum = 0i32;
                for i in 0..Q8_BLOCK {
                    sum += (w.data[r * cols + off + i] as i32) * (qx.q[off + i] as i32);
                }
                total += (sum as f32) * qx.blk_scales[b];
            }
            out[r] = total * w.scales[r];
        }
    } else {
        let x_scale = qx.scale;
        for r in 0..w.rows {
            let row = &w.data[r * cols..(r + 1) * cols];
            let mut sum: i32 = 0;
            for c in 0..cols {
                sum += (row[c] as i32) * (qx.q[c] as i32);
            }
            out[r] = (sum as f32) * (w.scales[r] * x_scale);
        }
    }
}

/// Register-pinned block-32 Q8_0 W8A8 AVX2 kernel for cols == 128 (e.g. per-head quantized attention output wo!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_w8a8_q80_c128_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    let rows = w.rows;
    let wp = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();

    let xq = qx.q.as_ptr() as *const __m256i;
    let xa = qx.abs_q.as_ptr() as *const __m256i;
    let vx0 = _mm256_loadu_si256(xq);
    let vx1 = _mm256_loadu_si256(xq.add(1));
    let vx2 = _mm256_loadu_si256(xq.add(2));
    let vx3 = _mm256_loadu_si256(xq.add(3));
    let va0 = _mm256_loadu_si256(xa);
    let va1 = _mm256_loadu_si256(xa.add(1));
    let va2 = _mm256_loadu_si256(xa.add(2));
    let va3 = _mm256_loadu_si256(xa.add(3));
    let bs0 = _mm256_set1_ps(qx.blk_scales[0]);
    let bs1 = _mm256_set1_ps(qx.blk_scales[1]);
    let bs2 = _mm256_set1_ps(qx.blk_scales[2]);
    let bs3 = _mm256_set1_ps(qx.blk_scales[3]);
    let ones = _mm256_set1_epi16(1);

    macro_rules! dot_row_q80_128 {
        ($row_idx:expr) => {{
            let rp = wp.add($row_idx * 128) as *const __m256i;
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_sign_epi8(_mm256_loadu_si256(rp), vx0)), ones);
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(va1, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(1)), vx1)), ones);
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(va2, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(2)), vx2)), ones);
            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(va3, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(3)), vx3)), ones);
            let mut acc = _mm256_mul_ps(_mm256_cvtepi32_ps(p0), bs0);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), bs1, acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), bs2, acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), bs3, acc);
            hsum256_ps(acc) * *sp.add($row_idx)
        }};
    }

    let mut r = 0;
    while r + 4 <= rows {
        *op.add(r) = dot_row_q80_128!(r);
        *op.add(r + 1) = dot_row_q80_128!(r + 1);
        *op.add(r + 2) = dot_row_q80_128!(r + 2);
        *op.add(r + 3) = dot_row_q80_128!(r + 3);
        r += 4;
    }
}

/// 4-row tiled outlier-safe block-32 Q8_0 W8A8 AVX2 kernel (used for SwiGLU w_down & any blocked activation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_w8a8_q80_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    let rows = w.rows;
    let cols = w.cols;
    let nb = cols / 32;
    let wp_base = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let xq = qx.q.as_ptr();
    let xa = qx.abs_q.as_ptr();
    let bs = qx.blk_scales.as_ptr();
    let ones = _mm256_set1_epi16(1);

    let mut r = 0;
    while r + 4 <= rows {
        let rp0 = wp_base.add(r * cols);
        let rp1 = wp_base.add((r + 1) * cols);
        let rp2 = wp_base.add((r + 2) * cols);
        let rp3 = wp_base.add((r + 3) * cols);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let c = b * 32;
            let vx = _mm256_loadu_si256(xq.add(c) as *const __m256i);
            let va = _mm256_loadu_si256(xa.add(c) as *const __m256i);
            let sc = _mm256_set1_ps(*bs.add(b));

            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(_mm256_loadu_si256(rp0.add(c) as *const __m256i), vx)), ones);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), sc, acc0);

            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(_mm256_loadu_si256(rp1.add(c) as *const __m256i), vx)), ones);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), sc, acc1);

            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(_mm256_loadu_si256(rp2.add(c) as *const __m256i), vx)), ones);
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), sc, acc2);

            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(_mm256_loadu_si256(rp3.add(c) as *const __m256i), vx)), ones);
            acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), sc, acc3);
        }

        *op.add(r) = hsum256_ps(acc0) * *sp.add(r);
        *op.add(r + 1) = hsum256_ps(acc1) * *sp.add(r + 1);
        *op.add(r + 2) = hsum256_ps(acc2) * *sp.add(r + 2);
        *op.add(r + 3) = hsum256_ps(acc3) * *sp.add(r + 3);
        r += 4;
    }
    while r < rows {
        let rp = wp_base.add(r * cols);
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let c = b * 32;
            let vx = _mm256_loadu_si256(xq.add(c) as *const __m256i);
            let va = _mm256_loadu_si256(xa.add(c) as *const __m256i);
            let sc = _mm256_set1_ps(*bs.add(b));
            let vw = _mm256_loadu_si256(rp.add(c) as *const __m256i);
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(vw, vx)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), sc, acc);
        }
        *op.add(r) = hsum256_ps(acc) * *sp.add(r);
        r += 1;
    }
}

/// Register-pinned W8A8 kernel for cols == 128: keeps ALL 128 bytes of x & |x| in 8 YMM registers!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_w8a8_c128_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    let rows = w.rows;
    let wp = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let x_scale = qx.scale;

    let xq = qx.q.as_ptr() as *const __m256i;
    let xa = qx.abs_q.as_ptr() as *const __m256i;

    let vx0 = _mm256_loadu_si256(xq);
    let vx1 = _mm256_loadu_si256(xq.add(1));
    let vx2 = _mm256_loadu_si256(xq.add(2));
    let vx3 = _mm256_loadu_si256(xq.add(3));

    let va0 = _mm256_loadu_si256(xa);
    let va1 = _mm256_loadu_si256(xa.add(1));
    let va2 = _mm256_loadu_si256(xa.add(2));
    let va3 = _mm256_loadu_si256(xa.add(3));

    let ones = _mm256_set1_epi16(1);

    let mut r = 0;
    while r + 4 <= rows {
        if r + 8 <= rows {
            _mm_prefetch(wp.add((r + 4) * 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 4) * 128 + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 5) * 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 5) * 128 + 64) as *const i8, _MM_HINT_T0);
        }

        macro_rules! dot_row_128 {
            ($row_idx:expr) => {{
                let rp = wp.add($row_idx * 128) as *const __m256i;
                let p0 = _mm256_maddubs_epi16(va0, _mm256_sign_epi8(_mm256_loadu_si256(rp), vx0));
                let p1 = _mm256_maddubs_epi16(va1, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(1)), vx1));
                let p2 = _mm256_maddubs_epi16(va2, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(2)), vx2));
                let p3 = _mm256_maddubs_epi16(va3, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(3)), vx3));
                let s01 = _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
                let s23 = _mm256_add_epi32(_mm256_madd_epi16(p2, ones), _mm256_madd_epi16(p3, ones));
                hsum256_epi32(_mm256_add_epi32(s01, s23))
            }};
        }

        let d0 = dot_row_128!(r);
        let d1 = dot_row_128!(r + 1);
        let d2 = dot_row_128!(r + 2);
        let d3 = dot_row_128!(r + 3);

        *op.add(r) = (d0 as f32) * (*sp.add(r) * x_scale);
        *op.add(r + 1) = (d1 as f32) * (*sp.add(r + 1) * x_scale);
        *op.add(r + 2) = (d2 as f32) * (*sp.add(r + 2) * x_scale);
        *op.add(r + 3) = (d3 as f32) * (*sp.add(r + 3) * x_scale);

        r += 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_w8a8_generic_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    let rows = w.rows;
    let cols = w.cols;
    let wp_base = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let xq = qx.q.as_ptr();
    let xa = qx.abs_q.as_ptr();
    let x_scale = qx.scale;
    let ones = _mm256_set1_epi16(1);

    for r in 0..rows {
        let rp = wp_base.add(r * cols);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut c = 0;
        while c + 64 <= cols {
            let vw0 = _mm256_loadu_si256(rp.add(c) as *const __m256i);
            let vx0 = _mm256_loadu_si256(xq.add(c) as *const __m256i);
            let va0 = _mm256_loadu_si256(xa.add(c) as *const __m256i);
            let p0 = _mm256_maddubs_epi16(va0, _mm256_sign_epi8(vw0, vx0));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));

            let vw1 = _mm256_loadu_si256(rp.add(c + 32) as *const __m256i);
            let vx1 = _mm256_loadu_si256(xq.add(c + 32) as *const __m256i);
            let va1 = _mm256_loadu_si256(xa.add(c + 32) as *const __m256i);
            let p1 = _mm256_maddubs_epi16(va1, _mm256_sign_epi8(vw1, vx1));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));

            c += 64;
        }
        let mut acc = _mm256_add_epi32(acc0, acc1);
        while c + 32 <= cols {
            let vw = _mm256_loadu_si256(rp.add(c) as *const __m256i);
            let vx = _mm256_loadu_si256(xq.add(c) as *const __m256i);
            let va = _mm256_loadu_si256(xa.add(c) as *const __m256i);
            let p = _mm256_maddubs_epi16(va, _mm256_sign_epi8(vw, vx));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
            c += 32;
        }
        let mut sum = hsum256_epi32(acc);
        while c < cols {
            sum += (*rp.add(c) as i32) * (*xq.add(c) as i32);
            c += 1;
        }
        *op.add(r) = (sum as f32) * (*sp.add(r) * x_scale);
    }
}

/// Register-pinned block-32 Q8_0 W8A8 AVX2 kernel for cols == 192 (6 heads x 32 dims: ALL 192 bytes of x & |x| pinned in 12 YMM regs!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_w8a8_q80_c192_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    let rows = w.rows;
    let wp = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let bs = qx.blk_scales.as_ptr();

    let xq = qx.q.as_ptr() as *const __m256i;
    let xa = qx.abs_q.as_ptr() as *const __m256i;
    let vx0 = _mm256_loadu_si256(xq);
    let vx1 = _mm256_loadu_si256(xq.add(1));
    let vx2 = _mm256_loadu_si256(xq.add(2));
    let vx3 = _mm256_loadu_si256(xq.add(3));
    let vx4 = _mm256_loadu_si256(xq.add(4));
    let vx5 = _mm256_loadu_si256(xq.add(5));
    let va0 = _mm256_loadu_si256(xa);
    let va1 = _mm256_loadu_si256(xa.add(1));
    let va2 = _mm256_loadu_si256(xa.add(2));
    let va3 = _mm256_loadu_si256(xa.add(3));
    let va4 = _mm256_loadu_si256(xa.add(4));
    let va5 = _mm256_loadu_si256(xa.add(5));
    let ones = _mm256_set1_epi16(1);

    macro_rules! dot_row_q80_192 {
        ($row_idx:expr) => {{
            let rp = wp.add($row_idx * 192) as *const __m256i;
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_sign_epi8(_mm256_loadu_si256(rp), vx0)), ones);
            let mut acc = _mm256_mul_ps(_mm256_cvtepi32_ps(p0), _mm256_broadcast_ss(&*bs));
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(va1, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(1)), vx1)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_broadcast_ss(&*bs.add(1)), acc);
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(va2, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(2)), vx2)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_broadcast_ss(&*bs.add(2)), acc);
            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(va3, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(3)), vx3)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_broadcast_ss(&*bs.add(3)), acc);
            let p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(va4, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(4)), vx4)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p4), _mm256_broadcast_ss(&*bs.add(4)), acc);
            let p5 = _mm256_madd_epi16(_mm256_maddubs_epi16(va5, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(5)), vx5)), ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p5), _mm256_broadcast_ss(&*bs.add(5)), acc);
            hsum256_ps(acc) * *sp.add($row_idx)
        }};
    }

    let mut r = 0;
    while r + 4 <= rows {
        *op.add(r) = dot_row_q80_192!(r);
        *op.add(r + 1) = dot_row_q80_192!(r + 1);
        *op.add(r + 2) = dot_row_q80_192!(r + 2);
        *op.add(r + 3) = dot_row_q80_192!(r + 3);
        r += 4;
    }
}

/// Register-pinned W8A8 kernel for cols == 192: ALL 192 bytes of x & |x| stay pinned in 12 YMM registers with ZERO spills!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_w8a8_c192_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatI8) {
    let rows = w.rows;
    let wp = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let x_scale = qx.scale;

    let xq = qx.q.as_ptr() as *const __m256i;
    let xa = qx.abs_q.as_ptr() as *const __m256i;

    let vx0 = _mm256_loadu_si256(xq);
    let vx1 = _mm256_loadu_si256(xq.add(1));
    let vx2 = _mm256_loadu_si256(xq.add(2));
    let vx3 = _mm256_loadu_si256(xq.add(3));
    let vx4 = _mm256_loadu_si256(xq.add(4));
    let vx5 = _mm256_loadu_si256(xq.add(5));

    let va0 = _mm256_loadu_si256(xa);
    let va1 = _mm256_loadu_si256(xa.add(1));
    let va2 = _mm256_loadu_si256(xa.add(2));
    let va3 = _mm256_loadu_si256(xa.add(3));
    let va4 = _mm256_loadu_si256(xa.add(4));
    let va5 = _mm256_loadu_si256(xa.add(5));

    let ones = _mm256_set1_epi16(1);

    let mut r = 0;
    while r + 4 <= rows {
        if r + 8 <= rows {
            _mm_prefetch(wp.add((r + 4) * 192) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 4) * 192 + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 4) * 192 + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 5) * 192) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 5) * 192 + 64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wp.add((r + 5) * 192 + 128) as *const i8, _MM_HINT_T0);
        }

        macro_rules! dot_row_192 {
            ($row_idx:expr) => {{
                let rp = wp.add($row_idx * 192) as *const __m256i;
                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(va0, _mm256_sign_epi8(_mm256_loadu_si256(rp), vx0)), ones);
                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(va1, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(1)), vx1)), ones);
                let mut s0 = _mm256_add_epi32(p0, p1);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(va2, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(2)), vx2)), ones);
                s0 = _mm256_add_epi32(s0, p2);
                let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(va3, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(3)), vx3)), ones);
                let p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(va4, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(4)), vx4)), ones);
                let mut s1 = _mm256_add_epi32(p3, p4);
                let p5 = _mm256_madd_epi16(_mm256_maddubs_epi16(va5, _mm256_sign_epi8(_mm256_loadu_si256(rp.add(5)), vx5)), ones);
                s1 = _mm256_add_epi32(s1, p5);
                hsum256_epi32(_mm256_add_epi32(s0, s1))
            }};
        }

        let d0 = dot_row_192!(r);
        let d1 = dot_row_192!(r + 1);
        let d2 = dot_row_192!(r + 2);
        let d3 = dot_row_192!(r + 3);

        *op.add(r) = (d0 as f32) * (*sp.add(r) * x_scale);
        *op.add(r + 1) = (d1 as f32) * (*sp.add(r + 1) * x_scale);
        *op.add(r + 2) = (d2 as f32) * (*sp.add(r + 2) * x_scale);
        *op.add(r + 3) = (d3 as f32) * (*sp.add(r + 3) * x_scale);

        r += 4;
    }
}

pub fn matvec_w4a8(out: &mut [f32], qx: &QuantAct, w: &QMatQ4) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                if w.blocks_per_row == 6 && (w.rows & 1) == 0 {
                    matvec_w4a8_c192_avx2(out, qx, w);
                } else if w.blocks_per_row == 4 {
                    matvec_w4a8_c128_avx2(out, qx, w);
                } else {
                    matvec_w4a8_generic_avx2(out, qx, w);
                }
            }
            return;
        }
    }
    let nb = w.blocks_per_row;
    for r in 0..w.rows {
        let mut total = 0.0f32;
        let sb = r * nb;
        for b in 0..nb {
            let x_sc = if qx.is_blocked { qx.blk_scales[b] } else { qx.scale };
            let sc = w.scales[sb + b] * x_sc;
            let p_off = (sb + b) * 16;
            let x_off = b * Q4_BLOCK;
            let mut bsum: i32 = 0;
            for k in 0..16 {
                let byte = w.nibbles[p_off + k];
                let q0 = (byte & 0x0F) as i32 - 8;
                let q1 = ((byte >> 4) & 0x0F) as i32 - 8;
                bsum += q0 * (qx.q[x_off + 2 * k] as i32) + q1 * (qx.q[x_off + 2 * k + 1] as i32);
            }
            total += (bsum as f32) * sc;
        }
        out[r] = total;
    }
}

/// Register-pinned W4A8 kernel for cols == 128 (4 Q4 blocks/row) supporting BOTH Q8_0 blocked and per-vector activations!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_w4a8_c128_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatQ4) {
    let rows = w.rows;
    let np = w.nibbles.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let (bs0, bs1, bs2, bs3) = if qx.is_blocked {
        (qx.blk_scales[0], qx.blk_scales[1], qx.blk_scales[2], qx.blk_scales[3])
    } else {
        (qx.scale, qx.scale, qx.scale, qx.scale)
    };

    let xq = qx.q.as_ptr() as *const __m256i;
    let xa = qx.abs_q.as_ptr() as *const __m256i;
    let vx0 = _mm256_loadu_si256(xq);
    let vx1 = _mm256_loadu_si256(xq.add(1));
    let vx2 = _mm256_loadu_si256(xq.add(2));
    let vx3 = _mm256_loadu_si256(xq.add(3));
    let va0 = _mm256_loadu_si256(xa);
    let va1 = _mm256_loadu_si256(xa.add(1));
    let va2 = _mm256_loadu_si256(xa.add(2));
    let va3 = _mm256_loadu_si256(xa.add(3));

    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);

    macro_rules! unpack_dot_q4 {
        ($blk_ptr:expr, $vx:expr, $va:expr) => {{
            let raw = _mm_loadu_si128($blk_ptr as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), eight);
            let vw = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16($va, _mm256_sign_epi8(vw, $vx)), ones))
        }};
    }

    for r in 0..rows {
        let sb = r * 4;
        let bp = np.add(sb * 16);
        let mut acc = _mm256_mul_ps(unpack_dot_q4!(bp, vx0, va0), _mm256_set1_ps(*sp.add(sb) * bs0));
        acc = _mm256_fmadd_ps(unpack_dot_q4!(bp.add(16), vx1, va1), _mm256_set1_ps(*sp.add(sb + 1) * bs1), acc);
        acc = _mm256_fmadd_ps(unpack_dot_q4!(bp.add(32), vx2, va2), _mm256_set1_ps(*sp.add(sb + 2) * bs2), acc);
        acc = _mm256_fmadd_ps(unpack_dot_q4!(bp.add(48), vx3, va3), _mm256_set1_ps(*sp.add(sb + 3) * bs3), acc);
        *op.add(r) = hsum256_ps(acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_w4a8_generic_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatQ4) {
    let rows = w.rows;
    let nb = w.blocks_per_row;
    let np_base = w.nibbles.as_ptr();
    let sp_base = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let xq = qx.q.as_ptr();
    let xa = qx.abs_q.as_ptr();
    let bs = qx.blk_scales.as_ptr();
    let is_blk = qx.is_blocked;
    let x_scale = qx.scale;

    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);

    for r in 0..rows {
        let sb = r * nb;
        let mut acc = _mm256_setzero_ps();
        for b in 0..nb {
            let raw = _mm_loadu_si128(np_base.add((sb + b) * 16) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), eight);
            let vw = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));

            let xb = b * 32;
            let vx = _mm256_loadu_si256(xq.add(xb) as *const __m256i);
            let va = _mm256_loadu_si256(xa.add(xb) as *const __m256i);

            let prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(va, _mm256_sign_epi8(vw, vx)), ones);
            let sc = if is_blk { *sp_base.add(sb + b) * *bs.add(b) } else { *sp_base.add(sb + b) };
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), _mm256_set1_ps(sc), acc);
        }
        *op.add(r) = if is_blk { hsum256_ps(acc) } else { hsum256_ps(acc) * x_scale };
    }
}

/// 4-row tiled W4A8 AVX2 kernel for cols == 192 (6 Q4 blocks/row): halves activation loads & saturates both FMA ports!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_w4a8_c192_avx2(out: &mut [f32], qx: &QuantAct, w: &QMatQ4) {
    let rows = w.rows;
    let np = w.nibbles.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let xq = qx.q.as_ptr() as *const __m256i;
    let xa = qx.abs_q.as_ptr() as *const __m256i;
    let is_blk = qx.is_blocked;
    let bs: [f32; 6] = if is_blk {
        [
            qx.blk_scales[0],
            qx.blk_scales[1],
            qx.blk_scales[2],
            qx.blk_scales[3],
            qx.blk_scales[4],
            qx.blk_scales[5],
        ]
    } else {
        [1.0; 6]
    };
    let x_scale = qx.scale;

    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);
    let ones = _mm256_set1_epi16(1);

    macro_rules! q4_blk_acc {
        ($bp:expr, $sp_idx:expr, $b:expr, $vx:expr, $va:expr, $b_sc:expr, $acc:expr) => {{
            let raw = _mm_loadu_si128($bp.add($b * 16) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), eight);
            let vw = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            let p = _mm256_madd_epi16(_mm256_maddubs_epi16($va, _mm256_sign_epi8(vw, $vx)), ones);
            $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(*sp.add($sp_idx + $b) * $b_sc), $acc);
        }};
    }

    let mut r = 0;
    while r + 4 <= rows {
        if r + 8 <= rows {
            _mm_prefetch(np.add((r + 4) * 96) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add((r + 5) * 96) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add((r + 6) * 96) as *const i8, _MM_HINT_T0);
            _mm_prefetch(np.add((r + 7) * 96) as *const i8, _MM_HINT_T0);
        }
        let sb0 = r * 6;
        let sb1 = (r + 1) * 6;
        let sb2 = (r + 2) * 6;
        let sb3 = (r + 3) * 6;
        let bp0 = np.add(sb0 * 16);
        let bp1 = np.add(sb1 * 16);
        let bp2 = np.add(sb2 * 16);
        let bp3 = np.add(sb3 * 16);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..6 {
            let vx = _mm256_loadu_si256(xq.add(b));
            let va = _mm256_loadu_si256(xa.add(b));
            let b_sc = bs[b];
            q4_blk_acc!(bp0, sb0, b, vx, va, b_sc, acc0);
            q4_blk_acc!(bp1, sb1, b, vx, va, b_sc, acc1);
            q4_blk_acc!(bp2, sb2, b, vx, va, b_sc, acc2);
            q4_blk_acc!(bp3, sb3, b, vx, va, b_sc, acc3);
        }

        if is_blk {
            *op.add(r) = hsum256_ps(acc0);
            *op.add(r + 1) = hsum256_ps(acc1);
            *op.add(r + 2) = hsum256_ps(acc2);
            *op.add(r + 3) = hsum256_ps(acc3);
        } else {
            *op.add(r) = hsum256_ps(acc0) * x_scale;
            *op.add(r + 1) = hsum256_ps(acc1) * x_scale;
            *op.add(r + 2) = hsum256_ps(acc2) * x_scale;
            *op.add(r + 3) = hsum256_ps(acc3) * x_scale;
        }
        r += 4;
    }
    while r + 2 <= rows {
        let sb0 = r * 6;
        let sb1 = (r + 1) * 6;
        let bp0 = np.add(sb0 * 16);
        let bp1 = np.add(sb1 * 16);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        for b in 0..6 {
            let vx = _mm256_loadu_si256(xq.add(b));
            let va = _mm256_loadu_si256(xa.add(b));
            let b_sc = bs[b];
            q4_blk_acc!(bp0, sb0, b, vx, va, b_sc, acc0);
            q4_blk_acc!(bp1, sb1, b, vx, va, b_sc, acc1);
        }
        if is_blk {
            *op.add(r) = hsum256_ps(acc0);
            *op.add(r + 1) = hsum256_ps(acc1);
        } else {
            *op.add(r) = hsum256_ps(acc0) * x_scale;
            *op.add(r + 1) = hsum256_ps(acc1) * x_scale;
        }
        r += 2;
    }
}

/// Fused Sparse ReLU^2 + Column-Major w_down matvec:
/// Skips all ~71-85% neurons where up_pre_act[j] <= 0.0 AND keeps active ReLU(x)^2 in exact FP32!
/// Expects w_down_col stored transposed as [d_ff][d_model].
pub fn sparse_relu2_down(out: &mut [f32], up_pre_act: &[f32], w_down_col: &QMat) {
    let d_ff = up_pre_act.len();
    // Compact active indices & exact FP32 squared activations on stack (up to 2048 d_ff zero-alloc!)
    let mut stack_idx = [0u16; 2048];
    let mut stack_val = [0.0f32; 2048];
    let mut heap_idx: Vec<u16> = Vec::new();
    let mut heap_val: Vec<f32> = Vec::new();

    let (act_idx, act_val): (&[u16], &[f32]) = if d_ff <= 2048 {
        let mut n_act = 0usize;
        for j in 0..d_ff {
            let v = up_pre_act[j];
            if v > 0.0 {
                stack_idx[n_act] = j as u16;
                stack_val[n_act] = v * v;
                n_act += 1;
            }
        }
        (&stack_idx[..n_act], &stack_val[..n_act])
    } else {
        for j in 0..d_ff {
            let v = up_pre_act[j];
            if v > 0.0 {
                heap_idx.push(j as u16);
                heap_val.push(v * v);
            }
        }
        (&heap_idx[..], &heap_val[..])
    };

    if act_idx.is_empty() {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }

    match w_down_col {
        QMat::I8(m) => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe {
                        if m.cols == 192 {
                            sparse_col_i8_c192_avx2(out, act_idx, act_val, m);
                        } else {
                            sparse_col_i8_generic_avx2(out, act_idx, act_val, m);
                        }
                    }
                    return;
                }
            }
            for v in out.iter_mut() {
                *v = 0.0;
            }
            let d = m.cols;
            for (&j_u16, &val) in act_idx.iter().zip(act_val.iter()) {
                let j = j_u16 as usize;
                let sc = val * m.scales[j];
                let col = &m.data[j * d..(j + 1) * d];
                for i in 0..d {
                    out[i] += (col[i] as f32) * sc;
                }
            }
        }
        QMat::Q4(m) => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    unsafe {
                        if m.blocks_per_row == 6 {
                            sparse_col_q4_c192_avx2(out, act_idx, act_val, m);
                        } else {
                            sparse_col_q4_generic_avx2(out, act_idx, act_val, m);
                        }
                    }
                    return;
                }
            }
            for v in out.iter_mut() {
                *v = 0.0;
            }
            let nb = m.blocks_per_row;
            for (&j_u16, &val) in act_idx.iter().zip(act_val.iter()) {
                let j = j_u16 as usize;
                let sb = j * nb;
                for b in 0..nb {
                    let sc = val * m.scales[sb + b];
                    let p_off = (sb + b) * 16;
                    let d_off = b * Q4_BLOCK;
                    for k in 0..16 {
                        let byte = m.nibbles[p_off + k];
                        let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        out[d_off + 2 * k] += q0 * sc;
                        out[d_off + 2 * k + 1] += q1 * sc;
                    }
                }
            }
        }
    }
}

/// Register-pinned Sparse Column-Major INT8 AVX2 kernel for d_model == 192:
/// Accumulates 96 outputs in 12 YMM registers per half using 16-byte loads + software prefetch on irregular strides!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sparse_col_i8_c192_avx2(out: &mut [f32], act_idx: &[u16], act_val: &[f32], w: &QMatI8) {
    let wp = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let n_act = act_idx.len();

    for half in 0..2usize {
        let base_off = half * 96;
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        let mut a8 = _mm256_setzero_ps();
        let mut a9 = _mm256_setzero_ps();
        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();

        for k in 0..n_act {
            if k + 2 < n_act {
                let nj = *act_idx.get_unchecked(k + 2) as usize;
                let np = wp.add(nj * 192 + base_off);
                _mm_prefetch(np as *const i8, _MM_HINT_T0);
                _mm_prefetch(np.add(64) as *const i8, _MM_HINT_T0);
            }
            let j = *act_idx.get_unchecked(k) as usize;
            let vs = _mm256_set1_ps(*act_val.get_unchecked(k) * *sp.add(j));
            let cp = wp.add(j * 192 + base_off);

            let v01 = _mm_loadu_si128(cp as *const __m128i);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v01)), vs, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v01, 8))), vs, a1);

            let v23 = _mm_loadu_si128(cp.add(16) as *const __m128i);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v23)), vs, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v23, 8))), vs, a3);

            let v45 = _mm_loadu_si128(cp.add(32) as *const __m128i);
            a4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v45)), vs, a4);
            a5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v45, 8))), vs, a5);

            let v67 = _mm_loadu_si128(cp.add(48) as *const __m128i);
            a6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v67)), vs, a6);
            a7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v67, 8))), vs, a7);

            let v89 = _mm_loadu_si128(cp.add(64) as *const __m128i);
            a8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v89)), vs, a8);
            a9 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v89, 8))), vs, a9);

            let vab = _mm_loadu_si128(cp.add(80) as *const __m128i);
            a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vab)), vs, a10);
            a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vab, 8))), vs, a11);
        }

        let dst = op.add(base_off);
        _mm256_storeu_ps(dst, a0);
        _mm256_storeu_ps(dst.add(8), a1);
        _mm256_storeu_ps(dst.add(16), a2);
        _mm256_storeu_ps(dst.add(24), a3);
        _mm256_storeu_ps(dst.add(32), a4);
        _mm256_storeu_ps(dst.add(40), a5);
        _mm256_storeu_ps(dst.add(48), a6);
        _mm256_storeu_ps(dst.add(56), a7);
        _mm256_storeu_ps(dst.add(64), a8);
        _mm256_storeu_ps(dst.add(72), a9);
        _mm256_storeu_ps(dst.add(80), a10);
        _mm256_storeu_ps(dst.add(88), a11);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sparse_col_i8_generic_avx2(out: &mut [f32], act_idx: &[u16], act_val: &[f32], w: &QMatI8) {
    let d = w.cols;
    for i in 0..d {
        *out.get_unchecked_mut(i) = 0.0;
    }
    let wp = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    for k in 0..act_idx.len() {
        let j = *act_idx.get_unchecked(k) as usize;
        let sc = *act_val.get_unchecked(k) * *sp.add(j);
        let vs = _mm256_set1_ps(sc);
        let cp = wp.add(j * d);
        let mut i = 0;
        while i + 8 <= d {
            let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(cp.add(i) as *const __m128i)));
            let cur = _mm256_loadu_ps(op.add(i));
            _mm256_storeu_ps(op.add(i), _mm256_fmadd_ps(vf, vs, cur));
            i += 8;
        }
        while i < d {
            *op.add(i) += (*cp.add(i) as f32) * sc;
            i += 1;
        }
    }
}

/// Register-pinned Sparse Column-Major Q4_0 AVX2 kernel for d_model == 192 (3 passes x 64 outputs = 8 YMM accumulators + prefetch!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sparse_col_q4_c192_avx2(out: &mut [f32], act_idx: &[u16], act_val: &[f32], w: &QMatQ4) {
    let np = w.nibbles.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let n_act = act_idx.len();
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);

    for seg in 0..3usize {
        let b0 = seg * 2;
        let b1 = b0 + 1;
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();

        for k in 0..n_act {
            if k + 2 < n_act {
                let nj = *act_idx.get_unchecked(k + 2) as usize;
                _mm_prefetch(np.add((nj * 6 + b0) * 16) as *const i8, _MM_HINT_T0);
            }
            let j = *act_idx.get_unchecked(k) as usize;
            let val = *act_val.get_unchecked(k);
            let sb = j * 6;

            // Block b0 (32 weights -> a0..a3)
            let raw0 = _mm_loadu_si128(np.add((sb + b0) * 16) as *const __m128i);
            let lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask), eight);
            let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask), eight);
            let w0_lo = _mm_unpacklo_epi8(lo0, hi0);
            let w0_hi = _mm_unpackhi_epi8(lo0, hi0);
            let vs0 = _mm256_set1_ps(val * *sp.add(sb + b0));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_lo)), vs0, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_lo, 8))), vs0, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_hi)), vs0, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_hi, 8))), vs0, a3);

            // Block b1 (32 weights -> a4..a7)
            let raw1 = _mm_loadu_si128(np.add((sb + b1) * 16) as *const __m128i);
            let lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask), eight);
            let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask), eight);
            let w1_lo = _mm_unpacklo_epi8(lo1, hi1);
            let w1_hi = _mm_unpackhi_epi8(lo1, hi1);
            let vs1 = _mm256_set1_ps(val * *sp.add(sb + b1));
            a4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1_lo)), vs1, a4);
            a5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1_lo, 8))), vs1, a5);
            a6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1_hi)), vs1, a6);
            a7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1_hi, 8))), vs1, a7);
        }

        let dst = op.add(seg * 64);
        _mm256_storeu_ps(dst, a0);
        _mm256_storeu_ps(dst.add(8), a1);
        _mm256_storeu_ps(dst.add(16), a2);
        _mm256_storeu_ps(dst.add(24), a3);
        _mm256_storeu_ps(dst.add(32), a4);
        _mm256_storeu_ps(dst.add(40), a5);
        _mm256_storeu_ps(dst.add(48), a6);
        _mm256_storeu_ps(dst.add(56), a7);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sparse_col_q4_generic_avx2(out: &mut [f32], act_idx: &[u16], act_val: &[f32], w: &QMatQ4) {
    let nb = w.blocks_per_row;
    let d = w.cols;
    for i in 0..d {
        *out.get_unchecked_mut(i) = 0.0;
    }
    let np = w.nibbles.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);

    for k in 0..act_idx.len() {
        let j = *act_idx.get_unchecked(k) as usize;
        let val = *act_val.get_unchecked(k);
        let sb = j * nb;
        for b in 0..nb {
            let raw = _mm_loadu_si128(np.add((sb + b) * 16) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), eight);
            let w_lo = _mm_unpacklo_epi8(lo, hi);
            let w_hi = _mm_unpackhi_epi8(lo, hi);
            let vs = _mm256_set1_ps(val * *sp.add(sb + b));
            let dst = op.add(b * 32);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), vs, _mm256_loadu_ps(dst)));
            _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_lo, 8))), vs, _mm256_loadu_ps(dst.add(8))));
            _mm256_storeu_ps(dst.add(16), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), vs, _mm256_loadu_ps(dst.add(16))));
            _mm256_storeu_ps(dst.add(24), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w_hi, 8))), vs, _mm256_loadu_ps(dst.add(24))));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w8a8_and_q80_exact_vs_scalar() {
        for &(rows, cols, blocked) in &[
            (12, 128, false),
            (12, 128, true),
            (12, 192, false),
            (12, 192, true),
            (12, 384, true),
            (7, 64, false),
        ] {
            let mut data = vec![0i8; rows * cols];
            for (i, d) in data.iter_mut().enumerate() {
                *d = (((i * 37 + 13) % 253) as i32 - 126) as i8;
            }
            let scales: Vec<f32> = (0..rows).map(|r| 0.01 * ((r % 5) as f32 + 1.0)).collect();
            let w = QMatI8 { rows, cols, scales: scales.clone(), data: data.clone() };
            let x: Vec<f32> = (0..cols).map(|c| ((c as f32 * 0.37).sin()) * if c < 32 { 8.0 } else { 0.4 }).collect();
            let mut qx = QuantAct::with_capacity(cols);
            if blocked { qx.quantize_q8_0_from(&x); } else { qx.quantize_from(&x); }

            let mut out = vec![0.0f32; rows];
            matvec_w8a8(&mut out, &qx, &w);

            for r in 0..rows {
                let expected = if blocked {
                    let nb = cols / 32;
                    let mut tot = 0.0f32;
                    for b in 0..nb {
                        let mut s = 0i32;
                        for k in 0..32 {
                            s += (data[r * cols + b * 32 + k] as i32) * (qx.q[b * 32 + k] as i32);
                        }
                        tot += (s as f32) * qx.blk_scales[b];
                    }
                    tot * scales[r]
                } else {
                    let mut s = 0i32;
                    for c in 0..cols {
                        s += (data[r * cols + c] as i32) * (qx.q[c] as i32);
                    }
                    (s as f32) * (scales[r] * qx.scale)
                };
                assert!(
                    (out[r] - expected).abs() < 1e-3,
                    "W8A8 mismatch rows={} cols={} blk={} r={}: got={} exp={}",
                    rows, cols, blocked, r, out[r], expected
                );
            }
        }
    }

    #[test]
    fn test_w4a8_exact_vs_scalar() {
        for &(rows, cols, blocked) in &[
            (8, 128, false),
            (8, 128, true),
            (8, 192, false),
            (8, 192, true),
            (8, 384, true),
        ] {
            let nb = cols / Q4_BLOCK;
            let mut nibbles = vec![0u8; rows * nb * 16];
            for (i, b) in nibbles.iter_mut().enumerate() {
                let lo = ((i * 7 + 1) % 15) as u8 + 1;
                let hi = ((i * 11 + 3) % 15) as u8 + 1;
                *b = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
            let scales: Vec<f32> = (0..rows * nb).map(|i| 0.02 * ((i % 7) as f32 + 1.0)).collect();
            let w = QMatQ4 { rows, cols, blocks_per_row: nb, scales: scales.clone(), nibbles: nibbles.clone() };
            let x: Vec<f32> = (0..cols).map(|c| ((c as f32 * 0.29).cos()) * 3.0).collect();
            let mut qx = QuantAct::with_capacity(cols);
            if blocked { qx.quantize_q8_0_from(&x); } else { qx.quantize_from(&x); }

            let mut out = vec![0.0f32; rows];
            matvec_w4a8(&mut out, &qx, &w);

            for r in 0..rows {
                let mut expected = 0.0f32;
                let sb = r * nb;
                for b in 0..nb {
                    let x_sc = if blocked { qx.blk_scales[b] } else { qx.scale };
                    let mut bsum = 0i32;
                    for k in 0..16 {
                        let byte = nibbles[(sb + b) * 16 + k];
                        let q0 = (byte & 0x0F) as i32 - 8;
                        let q1 = ((byte >> 4) & 0x0F) as i32 - 8;
                        bsum += q0 * (qx.q[b * 32 + 2 * k] as i32) + q1 * (qx.q[b * 32 + 2 * k + 1] as i32);
                    }
                    expected += (bsum as f32) * (scales[sb + b] * x_sc);
                }
                assert!(
                    (out[r] - expected).abs() < 1e-3,
                    "W4A8 mismatch rows={} cols={} blk={} r={}: got={} exp={}",
                    rows, cols, blocked, r, out[r], expected
                );
            }
        }
    }

    #[test]
    fn test_sparse_relu2_down_i8_and_q4_exact() {
        for &(d_ff, d_model) in &[(128usize, 192usize), (96usize, 64usize)] {
            // ~75% negative -> skipped!
            let up: Vec<f32> = (0..d_ff)
                .map(|j| if j % 4 == 0 { ((j as f32) * 0.17).sin().abs() * 2.5 } else { -0.5 })
                .collect();

            // INT8 test
            let mut data = vec![0i8; d_ff * d_model];
            for (i, d) in data.iter_mut().enumerate() {
                *d = (((i * 29 + 7) % 251) as i32 - 125) as i8;
            }
            let scales: Vec<f32> = (0..d_ff).map(|j| 0.005 * ((j % 5) as f32 + 1.0)).collect();
            let w_i8 = QMat::I8(QMatI8 { rows: d_ff, cols: d_model, scales: scales.clone(), data: data.clone() });
            let mut out_i8 = vec![0.0f32; d_model];
            sparse_relu2_down(&mut out_i8, &up, &w_i8);

            let mut exp_i8 = vec![0.0f32; d_model];
            for j in 0..d_ff {
                let a = up[j].max(0.0);
                let a2 = a * a;
                if a2 > 0.0 {
                    for i in 0..d_model {
                        exp_i8[i] += a2 * (data[j * d_model + i] as f32) * scales[j];
                    }
                }
            }
            for i in 0..d_model {
                assert!(
                    (out_i8[i] - exp_i8[i]).abs() < 1e-3,
                    "sparse_relu2 I8 mismatch d={} i={}: got={} exp={}",
                    d_model, i, out_i8[i], exp_i8[i]
                );
            }

            // Q4_0 test
            let nb = d_model / Q4_BLOCK;
            let mut nibbles = vec![0u8; d_ff * nb * 16];
            for (i, b) in nibbles.iter_mut().enumerate() {
                let lo = ((i * 5 + 2) % 15) as u8 + 1;
                let hi = ((i * 13 + 4) % 15) as u8 + 1;
                *b = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
            let qscales: Vec<f32> = (0..d_ff * nb).map(|i| 0.015 * ((i % 7) as f32 + 1.0)).collect();
            let w_q4 = QMat::Q4(QMatQ4 {
                rows: d_ff,
                cols: d_model,
                blocks_per_row: nb,
                scales: qscales.clone(),
                nibbles: nibbles.clone(),
            });
            let mut out_q4 = vec![0.0f32; d_model];
            sparse_relu2_down(&mut out_q4, &up, &w_q4);

            let mut exp_q4 = vec![0.0f32; d_model];
            for j in 0..d_ff {
                let a = up[j].max(0.0);
                let a2 = a * a;
                if a2 > 0.0 {
                    let sb = j * nb;
                    for b in 0..nb {
                        let sc = a2 * qscales[sb + b];
                        for k in 0..16 {
                            let byte = nibbles[(sb + b) * 16 + k];
                            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                            exp_q4[b * 32 + 2 * k] += q0 * sc;
                            exp_q4[b * 32 + 2 * k + 1] += q1 * sc;
                        }
                    }
                }
            }
            for i in 0..d_model {
                assert!(
                    (out_q4[i] - exp_q4[i]).abs() < 1e-3,
                    "sparse_relu2 Q4 mismatch d={} i={}: got={} exp={}",
                    d_model, i, out_q4[i], exp_q4[i]
                );
            }
        }
    }

    #[test]
    fn test_canon_step_streaming_exact() {
        let d = 192usize;
        let k = 4usize;
        let w: Vec<f32> = (0..k * d).map(|i| ((i as f32) * 0.07).sin() * 0.1).collect();
        let seq: Vec<Vec<f32>> = (0..6)
            .map(|t| (0..d).map(|c| (((t * d + c) as f32) * 0.11).cos()).collect())
            .collect();
        let mut hist = vec![0.0f32; (k - 1) * d];
        for t in 0..seq.len() {
            let mut cur = seq[t].clone();
            canon_step(&mut cur, &mut hist, &w, k);
            for c in 0..d {
                let mut exp = seq[t][c];
                for tap in 0..k {
                    let src_t = t as isize - (k as isize - 1 - tap as isize);
                    let hv = if src_t >= 0 { seq[src_t as usize][c] } else { 0.0 };
                    exp += w[tap * d + c] * hv;
                }
                assert!(
                    (cur[c] - exp).abs() < 1e-5,
                    "canon_step mismatch t={} c={}: got={} exp={}",
                    t, c, cur[c], exp
                );
            }
        }
    }

    #[test]
    fn test_attn_weighted_sum_hd32() {
        let seq = 25usize;
        let hd = 32usize;
        let weights: Vec<f32> = (0..seq).map(|t| 1.0 / (t as f32 + 2.0)).collect();
        let v: Vec<f32> = (0..seq * hd).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut out = vec![0.0f32; hd];
        attn_weighted_sum(&mut out, &weights, &v, seq, hd);
        for j in 0..hd {
            let mut exp = 0.0f32;
            for t in 0..seq {
                exp += weights[t] * v[t * hd + j];
            }
            assert!((out[j] - exp).abs() < 1e-4, "attn mismatch j={}: got={} exp={}", j, out[j], exp);
        }
    }

    #[test]
    fn test_f16_kv_kernels_exact() {
        let seq = 48usize;
        let hd = 32usize;
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.23).cos() * 1.5).collect();
        let k_f32: Vec<f32> = (0..seq * hd).map(|i| ((i as f32) * 0.17).sin() * 2.0).collect();
        let mut k_f16 = vec![0u16; seq * hd];
        f32_slice_to_f16(&mut k_f16, &k_f32);
        for t in 0..seq {
            let got = dot_f32_f16(&q, &k_f16[t * hd..(t + 1) * hd]);
            let exp = dot_f32(&q, &k_f32[t * hd..(t + 1) * hd]);
            assert!((got - exp).abs() < 2e-2, "dot_f32_f16 mismatch t={}: got={} exp={}", t, got, exp);
        }
        // Also verify copy_dim = 64 path
        let q64: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.19).sin()).collect();
        let k64: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.31).cos()).collect();
        let mut k64_h = vec![0u16; 64];
        f32_slice_to_f16(&mut k64_h, &k64);
        assert!((dot_f32_f16(&q64, &k64_h) - dot_f32(&q64, &k64)).abs() < 2e-2);

        let weights: Vec<f32> = (0..seq).map(|_t| 1.0 / (seq as f32)).collect();
        let mut out_f16 = vec![0.0f32; hd];
        let mut out_f32 = vec![0.0f32; hd];
        attn_weighted_sum_f16(&mut out_f16, &weights, &k_f16, seq, hd);
        attn_weighted_sum(&mut out_f32, &weights, &k_f32, seq, hd);
        for j in 0..hd {
            assert!((out_f16[j] - out_f32[j]).abs() < 5e-3, "attn_f16 mismatch j={}", j);
        }
    }
}

