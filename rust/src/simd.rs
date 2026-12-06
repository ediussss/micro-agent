//! Zero-allocation AVX2/FMA SIMD kernels for INT8 and INT4 (Q4_0) quantized MatVec + RMSNorm.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const Q4_BLOCK: usize = 32;
pub const Q4_BLOCK_BYTES: usize = 18; // 2-byte f16 scale + 16 packed nibble bytes

/// Convert IEEE-754 binary16 (u16) to f32 (exact pure-Rust implementation).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal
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
    /// Pre-decoded f32 block scales for zero-overhead inner loops (tiny: ~160 KB total)
    pub scales: Vec<f32>,
    /// Packed 16-byte nibble blocks: rows * blocks_per_row * 16 bytes
    pub nibbles: Vec<u8>,
}

pub enum QMat {
    I8(QMatI8),
    Q4(QMatQ4),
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

    /// Decode a single row (e.g. token embedding lookup) into `dst` of length `cols`.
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
    pub fn matvec(&self, out: &mut [f32], x: &[f32]) {
        match self {
            QMat::I8(m) => matvec_i8(out, x, m),
            QMat::Q4(m) => matvec_q4(out, x, m),
        }
    }
}

#[inline(always)]
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for i in 0..n {
        ss += x[i] * x[i];
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline(always)]
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for i in 0..n {
        ss += x[i] * x[i];
    }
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
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm256_loadu_ps(ap.add(i + 8));
        let vb1 = _mm256_loadu_ps(bp.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    let mut acc = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

pub fn matvec_i8(out: &mut [f32], x: &[f32], w: &QMatI8) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matvec_i8_avx2(out, x, w);
            }
            return;
        }
    }
    let cols = w.cols;
    for r in 0..w.rows {
        let row = &w.data[r * cols..(r + 1) * cols];
        let mut sum = 0.0f32;
        for c in 0..cols {
            sum += (row[c] as f32) * x[c];
        }
        out[r] = sum * w.scales[r];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_i8_avx2(out: &mut [f32], x: &[f32], w: &QMatI8) {
    let rows = w.rows;
    let cols = w.cols;
    let xp = x.as_ptr();
    let wp_base = w.data.as_ptr();
    let sp = w.scales.as_ptr();
    let op = out.as_mut_ptr();

    for r in 0..rows {
        let wp = wp_base.add(r * cols);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut c = 0;
        while c + 32 <= cols {
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(c) as *const __m128i)));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(c)), acc0);

            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(c + 8) as *const __m128i)));
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(c + 8)), acc1);

            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(c + 16) as *const __m128i)));
            acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(c + 16)), acc2);

            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(c + 24) as *const __m128i)));
            acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(c + 24)), acc3);

            c += 32;
        }
        let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while c + 8 <= cols {
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wp.add(c) as *const __m128i)));
            acc = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(c)), acc);
            c += 8;
        }
        let mut sum = hsum256_ps(acc);
        while c < cols {
            sum += (*wp.add(c) as f32) * *xp.add(c);
            c += 1;
        }
        *op.add(r) = sum * *sp.add(r);
    }
}

pub fn matvec_q4(out: &mut [f32], x: &[f32], w: &QMatQ4) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matvec_q4_avx2(out, x, w);
            }
            return;
        }
    }
    let nb = w.blocks_per_row;
    for r in 0..w.rows {
        let mut total = 0.0f32;
        let sb = r * nb;
        for b in 0..nb {
            let sc = w.scales[sb + b];
            let p_off = (sb + b) * 16;
            let x_off = b * Q4_BLOCK;
            let mut bsum = 0.0f32;
            for k in 0..16 {
                let byte = w.nibbles[p_off + k];
                let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                bsum += q0 * x[x_off + 2 * k] + q1 * x[x_off + 2 * k + 1];
            }
            total += bsum * sc;
        }
        out[r] = total;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_q4_avx2(out: &mut [f32], x: &[f32], w: &QMatQ4) {
    let rows = w.rows;
    let nb = w.blocks_per_row;
    let xp = x.as_ptr();
    let np_base = w.nibbles.as_ptr();
    let sp_base = w.scales.as_ptr();
    let op = out.as_mut_ptr();
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8);

    for r in 0..rows {
        let sb = r * nb;
        let mut row_acc = _mm256_setzero_ps();
        for b in 0..nb {
            let raw = _mm_loadu_si128(np_base.add((sb + b) * 16) as *const __m128i);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), eight);

            // Re-interleave into exact original order [q0..q15] and [q16..q31]
            let w01 = _mm_unpacklo_epi8(lo, hi);
            let w23 = _mm_unpackhi_epi8(lo, hi);

            let xb = xp.add(b * 32);
            let mut bacc = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w01)),
                _mm256_loadu_ps(xb),
            );
            bacc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w01, 8))),
                _mm256_loadu_ps(xb.add(8)),
                bacc,
            );
            bacc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w23)),
                _mm256_loadu_ps(xb.add(16)),
                bacc,
            );
            bacc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w23, 8))),
                _mm256_loadu_ps(xb.add(24)),
                bacc,
            );
            let sc = _mm256_set1_ps(*sp_base.add(sb + b));
            row_acc = _mm256_fmadd_ps(bacc, sc, row_acc);
        }
        *op.add(r) = hsum256_ps(row_acc);
    }
}
