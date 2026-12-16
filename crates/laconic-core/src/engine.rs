//! Integer-only transformer inference.
//!
//! Numerics (all exact integer operations, hence bit-identical everywhere):
//!
//! * Activations are Q16.16 `i32`. The residual stream is added with saturation.
//! * Every matmul input is quantised **per vector** to int8 by its absolute
//!   maximum `m`. Weights are int8 with per-row scales. Dot products accumulate
//!   in `i32` (`|acc| < 127 * 127 * 4096 < 2^26`).
//! * RMSNorm costs one integer square root. Absmax quantisation is
//!   scale-invariant (`quant(x / rms) == quant(x)`), so normalisation reduces
//!   to dividing the matmul's rescale factor by `rms`. Norm gains are folded
//!   into the next weights at export time.
//! * The rescale per output is one `i128` multiply-shift:
//!   `y = acc * scale_row * f >> (shift + 24)` with `f = m * 2^40 / (127 * D)`,
//!   where `D` is `rms` (normalised input) or `2^16` (plain input).
//! * Attention: `q` and `k` are reduced to Q12 before the dot product
//!   (`2^27 * 2^27 * 64 < 2^61`, cannot overflow `i64`). Softmax weights are Q0.24
//!   and sum to at most `2^24`, so the weighted sum of values is a convex
//!   combination bounded by `2^55`. Overflow is impossible, not merely unlikely.
//! * MLP activation is ReLU^2, exact in integers.
//!
//! Integer addition is associative, so these kernels may be vectorised in any
//! order (SSE, AVX, NEON, WASM SIMD) without changing a single output bit.

use crate::fixed::{exp_q16, isqrt_u128, FRAC};
use crate::model::{Model, QMatrix};
use alloc::vec;
use alloc::vec::Vec;

/// Quantise `x` (Q16.16) to int8 by absolute maximum, rounding half away from
/// zero. Returns the absolute maximum `m` (0 if `x` is all zero).
#[inline]
pub fn quantize(x: &[i32], q: &mut [i8]) -> u64 {
    let m = x
        .iter()
        .map(|&v| (v as i64).unsigned_abs())
        .max()
        .unwrap_or(0);
    if m == 0 {
        q.iter_mut().for_each(|v| *v = 0);
        return 0;
    }
    let half = (m / 2) as i64;
    let mi = m as i64;
    for (o, &v) in q.iter_mut().zip(x) {
        let n = 127 * v as i64;
        let r = if n >= 0 {
            (n + half) / mi
        } else {
            (n - half) / mi
        };
        *o = r as i8;
    }
    m
}

/// Root-mean-square of `x` in Q16.16 units, with epsilon in units of 2^-32.
#[inline]
pub fn rms(x: &[i32], eps_q32: u32) -> u64 {
    let ss: u128 = x.iter().map(|&v| (v as i64 * v as i64) as u128).sum();
    isqrt_u128(ss / x.len() as u128 + eps_q32 as u128).max(1)
}

/// Per-vector rescale factor `f = m * 2^40 / (127 * denom)`.
#[inline]
pub fn factor(m: u64, denom: u64) -> u64 {
    ((m as u128) << 40)
        .checked_div(127 * denom as u128)
        .unwrap_or(0) as u64
}

/// `out[j] = round(sum_i q[i] * w[j][i] * scale[j] * f / 2^(shift+24))`, saturated.
#[inline]
pub fn matvec(w: &QMatrix, q: &[i8], f: u64, out: &mut [i32]) {
    debug_assert_eq!(q.len(), w.cols);
    debug_assert_eq!(out.len(), w.rows);
    let sh = w.shift + 24;
    let round = 1i128 << (sh - 1);
    for (j, o) in out.iter_mut().enumerate() {
        let row = w.row(j);
        let acc: i32 = row
            .iter()
            .zip(q)
            .map(|(&a, &b)| (a as i8 as i32) * (b as i32))
            .sum();
        let p = acc as i128 * w.scales[j] as i128 * f as i128;
        let y = (p + round) >> sh;
        *o = y.clamp(i32::MIN as i128, i32::MAX as i128) as i32;
    }
}

/// Embedding row `r` of `e`, dequantised to Q16.16 and added into `out`.
#[inline]
fn add_embedding(e: &QMatrix, r: usize, out: &mut [i32]) {
    let sh = e.shift - FRAC;
    let s = e.scales[r] as i64;
    let round = if sh > 0 { 1i64 << (sh - 1) } else { 0 };
    for (o, &b) in out.iter_mut().zip(e.row(r)) {
        let v = (b as i8 as i64 * s + round) >> sh;
        *o = o.saturating_add(v.clamp(i32::MIN as i64, i32::MAX as i64) as i32);
    }
}

/// A decoding session: one message, processed one symbol at a time.
///
/// Feed [`crate::model::BOS`] first, then each byte; after every step the
/// session exposes Q16.16 logits for the next symbol.
pub struct Session<'m> {
    model: &'m Model<'m>,
    pos: usize,
    kc: Vec<i32>,
    vc: Vec<i32>,
    x: Vec<i32>,
    qkv: Vec<i32>,
    att: Vec<i32>,
    tmp: Vec<i32>,
    hid: Vec<i32>,
    q8: Vec<i8>,
    w: Vec<u64>,
    acc: Vec<i64>,
    logits: Vec<i32>,
}

impl<'m> Session<'m> {
    /// Allocate a session for `model` (KV cache sized to the model's context).
    pub fn new(model: &'m Model<'m>) -> Self {
        let c = model.config;
        let d = c.d_model;
        Self {
            model,
            pos: 0,
            kc: vec![0; c.n_layer * c.ctx * d],
            vc: vec![0; c.n_layer * c.ctx * d],
            x: vec![0; d],
            qkv: vec![0; 3 * d],
            att: vec![0; d],
            tmp: vec![0; d],
            hid: vec![0; c.d_ff],
            q8: vec![0; d.max(c.d_ff)],
            w: vec![0; c.ctx],
            acc: vec![0; d / c.n_head],
            logits: vec![0; c.vocab_out],
        }
    }

    /// Forget the current message.
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Rewind to `pos` consumed symbols, keeping the KV cache for positions
    /// before it. Stepping onward gives exactly the logits a fresh session
    /// fed the same symbols would give.
    ///
    /// # Panics
    /// If `pos` is beyond the current position.
    pub fn truncate(&mut self, pos: usize) {
        assert!(pos <= self.pos, "cannot rewind forward");
        self.pos = pos;
    }

    /// Number of symbols consumed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// True when the context window is full.
    pub fn is_full(&self) -> bool {
        self.pos >= self.model.config.ctx
    }

    /// Consume `token` and return Q16.16 logits over the next output symbol.
    ///
    /// # Panics
    /// If the context is full or `token` is not a valid input symbol.
    pub fn step(&mut self, token: u16) -> &[i32] {
        let m = self.model;
        let c = m.config;
        let (d, nh) = (c.d_model, c.n_head);
        let dh = d / nh;
        let p = self.pos;
        assert!(p < c.ctx, "context full");
        assert!((token as usize) < c.vocab_in, "bad token");

        self.x.iter_mut().for_each(|v| *v = 0);
        add_embedding(&m.tok_emb, token as usize, &mut self.x);
        add_embedding(&m.pos_emb, p, &mut self.x);

        for (l, layer) in m.layers.iter().enumerate() {
            // --- attention ---
            let q8 = &mut self.q8[..d];
            let mx = quantize(&self.x, q8);
            let f = factor(mx, rms(&self.x, c.rms_eps_q32));
            matvec(&layer.wqkv, q8, f, &mut self.qkv);
            let base = l * c.ctx * d;
            self.kc[base + p * d..base + (p + 1) * d].copy_from_slice(&self.qkv[d..2 * d]);
            self.vc[base + p * d..base + (p + 1) * d].copy_from_slice(&self.qkv[2 * d..3 * d]);
            for h in 0..nh {
                let q = &self.qkv[h * dh..(h + 1) * dh];
                // scores in Q16.16 (q, k reduced to Q12 first)
                let mut best = i64::MIN;
                for t in 0..=p {
                    let k = &self.kc[base + t * d + h * dh..base + t * d + (h + 1) * dh];
                    let s: i64 = q
                        .iter()
                        .zip(k)
                        .map(|(&a, &b)| (a as i64 >> 4) * (b as i64 >> 4))
                        .sum();
                    let s = s >> 8; // Q24 -> Q16
                    best = best.max(s);
                    self.w[t] = s as u64; // bit-cast: reuse the buffer for raw scores
                }
                let mut sum: u64 = 0;
                for t in 0..=p {
                    let s = self.w[t] as i64;
                    let dlt = (s - best).max(i32::MIN as i64 + 1) as i32;
                    let e = exp_q16(dlt) as u64;
                    self.w[t] = e;
                    sum += e;
                }
                // normalise to Q0.24, then convex combination of values
                for t in 0..=p {
                    self.w[t] = (self.w[t] << 24) / sum;
                }
                // row-major over the value cache (contiguous reads); integer sums
                // are order-independent, so this equals the column-wise loop exactly
                let acc = &mut self.acc[..dh];
                acc.iter_mut().for_each(|a| *a = 0);
                for t in 0..=p {
                    let wt = self.w[t] as i64;
                    let v = &self.vc[base + t * d + h * dh..base + t * d + (h + 1) * dh];
                    for (a, &x) in acc.iter_mut().zip(v) {
                        *a += wt * x as i64;
                    }
                }
                for (o, &a) in self.att[h * dh..(h + 1) * dh].iter_mut().zip(acc.iter()) {
                    *o = ((a + (1 << 23)) >> 24) as i32;
                }
            }
            let q8 = &mut self.q8[..d];
            let mx = quantize(&self.att, q8);
            matvec(&layer.wo, q8, factor(mx, 1 << FRAC), &mut self.tmp);
            for (a, b) in self.x.iter_mut().zip(&self.tmp) {
                *a = a.saturating_add(*b);
            }

            // --- MLP ---
            let q8 = &mut self.q8[..d];
            let mx = quantize(&self.x, q8);
            let f = factor(mx, rms(&self.x, c.rms_eps_q32));
            matvec(&layer.w1, q8, f, &mut self.hid);
            for v in self.hid.iter_mut() {
                let r = (*v).max(0) as i64;
                *v = ((r * r + (1 << (FRAC - 1))) >> FRAC).min(i32::MAX as i64) as i32;
            }
            let q8 = &mut self.q8[..c.d_ff];
            let mx = quantize(&self.hid, q8);
            matvec(&layer.w2, q8, factor(mx, 1 << FRAC), &mut self.tmp);
            for (a, b) in self.x.iter_mut().zip(&self.tmp) {
                *a = a.saturating_add(*b);
            }
        }

        let q8 = &mut self.q8[..d];
        let mx = quantize(&self.x, q8);
        let f = factor(mx, rms(&self.x, c.rms_eps_q32));
        matvec(&m.head, q8, f, &mut self.logits);
        self.pos += 1;
        &self.logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_rounds_and_scales() {
        let x = [65536, -65536, 32768, 0, 100];
        let mut q = [0i8; 5];
        assert_eq!(quantize(&x, &mut q), 65536);
        assert_eq!(q, [127, -127, 64, 0, 0]);
        let mut z = [5i8; 3];
        assert_eq!(quantize(&[0, 0, 0], &mut z), 0);
        assert_eq!(z, [0, 0, 0]);
        // i32::MIN must not overflow
        let mut q2 = [0i8; 2];
        quantize(&[i32::MIN, i32::MAX], &mut q2);
        assert_eq!(q2, [-127, 127]);
    }

    #[test]
    fn rms_of_constant_vector() {
        let x = [3 << 16; 64];
        let r = rms(&x, 0);
        assert_eq!(r, 3 << 16);
    }
}

/// FNV-1a-64 over every logit the engine produces while reading BOS and then
/// `text` (truncated to the context). Two platforms agree on this value if and
/// only if their engines are bit-identical on this input, which makes it the
/// natural cross-platform determinism check.
pub fn logit_digest(model: &Model, text: &[u8]) -> u64 {
    let mut s = Session::new(model);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |logits: &[i32]| {
        for &l in logits {
            for b in l.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    };
    feed(s.step(crate::model::BOS));
    for &b in text {
        if s.is_full() {
            break;
        }
        feed(s.step(b as u16));
    }
    h
}
