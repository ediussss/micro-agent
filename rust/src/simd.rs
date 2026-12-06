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

    /// Fast per-vector symmetric INT8 quantization (ideal for RMSNorm-normalized activations!).
    #[inline]
    pub fn quantize_from(&mut self, x: &[f32]) {
        let n = x.len();
        self.len = n;
        self.is_blocked = false;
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

    /// Outlier-safe block-32 Q8_0 quantization (ideal for unnormalized SwiGLU intermediate activations!).
    #[inline]
    pub fn quantize_q8_0_from(&mut self, x: &[f32]) {
        let n = x.len();
        self.len = n;
        self.is_blocked = true;
        let nb = n / Q8_BLOCK;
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
            unsafe {
                if qx.is_blocked && w.cols == 128 && (w.rows & 3) == 0 {
                    matvec_w8a8_q80_c128_avx2(out, qx, w);
                } else if qx.is_blocked && (w.cols & 31) == 0 {
                    matvec_w8a8_q80_avx2(out, qx, w);
                } else if w.cols == 128 && (w.rows & 3) == 0 {
                    matvec_w8a8_c128_avx2(out, qx, w);
                } else {
                    matvec_w8a8_generic_avx2(out, qx, w);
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

pub fn matvec_w4a8(out: &mut [f32], qx: &QuantAct, w: &QMatQ4) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                if w.blocks_per_row == 4 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w8a8_and_q80_exact_vs_scalar() {
        for &(rows, cols, blocked) in &[(12, 128, false), (12, 128, true), (12, 384, true), (7, 64, false)] {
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
        for &(rows, cols, blocked) in &[(8, 128, false), (8, 128, true), (8, 384, true)] {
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
}

