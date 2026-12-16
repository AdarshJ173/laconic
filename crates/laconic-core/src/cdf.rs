//! Turning model logits into an integer frequency table for the arithmetic coder.
//!
//! `p_i = softmax(logits)_i` is evaluated in fixed point and quantised to
//! integer frequencies that sum to exactly `total`. Every symbol gets at least 1,
//! so any byte sequence stays encodable: a symbol the model thinks impossible
//! costs at most `log2(total)` bits instead of breaking the codec.
//!
//! Every step is integer arithmetic, so encoder and decoder build identical
//! tables on any platform.

use crate::fixed::exp_q16;
use alloc::vec::Vec;

/// Default probability resolution: frequencies sum to `2^PROB_BITS`.
pub const PROB_BITS: u32 = 16;

/// A frequency table plus its prefix sums.
#[derive(Clone, Debug, Default)]
pub struct Cdf {
    freq: Vec<u32>,
    /// `cum[i]` = sum of `freq[..i]`; `cum.len() == freq.len() + 1`.
    cum: Vec<u32>,
    total: u32,
}

impl Cdf {
    /// An empty table; call [`Cdf::set_from_logits`] before use.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build the table from Q16.16 logits (natural-log units).
    ///
    /// `total` must be at least `2 * logits.len()` and at most
    /// [`crate::coder::MAX_TOTAL`].
    pub fn set_from_logits(&mut self, logits: &[i32], total: u32) {
        let n = logits.len();
        debug_assert!(n > 0 && total as usize >= 2 * n);
        self.total = total;
        self.freq.clear();
        self.freq.reserve(n);

        let max = *logits.iter().max().expect("non-empty");
        // e_i = exp(l_i - max) in Q0.30; the maximum maps to exactly 2^30.
        let mut sum: u64 = 0;
        for &l in logits {
            let d = (l as i64 - max as i64).max(i32::MIN as i64 + 1) as i32;
            let e = exp_q16(d);
            sum += e as u64;
            self.freq.push(e);
        }
        // f_i = 1 + floor(e_i * spare / sum). The floors leave a remainder,
        // which goes to the most probable symbol (lowest index on ties).
        let spare = (total as u64) - n as u64;
        let mut used: u64 = 0;
        let mut argmax = 0usize;
        let mut best = 0u32;
        for (i, f) in self.freq.iter_mut().enumerate() {
            let e = *f;
            if e > best {
                best = e;
                argmax = i;
            }
            let q = 1 + (e as u64 * spare / sum) as u32;
            used += q as u64;
            *f = q;
        }
        self.freq[argmax] += (total as u64 - used) as u32;

        self.cum.clear();
        self.cum.reserve(n + 1);
        let mut acc = 0u32;
        self.cum.push(0);
        for &f in &self.freq {
            acc += f;
            self.cum.push(acc);
        }
        debug_assert_eq!(acc, total);
    }

    /// Number of symbols.
    #[inline]
    pub fn len(&self) -> usize {
        self.freq.len()
    }

    /// True if the table has no symbols.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.freq.is_empty()
    }

    /// Sum of all frequencies.
    #[inline]
    pub fn total(&self) -> u32 {
        self.total
    }

    /// `(cumulative_low, frequency)` of `sym`.
    #[inline]
    pub fn range(&self, sym: usize) -> (u32, u32) {
        (self.cum[sym], self.freq[sym])
    }

    /// The symbol whose interval contains `target` (from the decoder).
    #[inline]
    pub fn find(&self, target: u32) -> usize {
        // Largest i with cum[i] <= target.
        self.cum.partition_point(|&c| c <= target) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::ONE;

    #[test]
    fn sums_to_total_and_never_zero() {
        let mut c = Cdf::new();
        let logits: Vec<i32> = (0..257)
            .map(|i| ((i * 7919) % 2000 - 1000) * (ONE / 50))
            .collect();
        for bits in [10, 12, 16, 20, 24] {
            c.set_from_logits(&logits, 1 << bits);
            let s: u64 = (0..c.len()).map(|i| c.range(i).1 as u64).sum();
            assert_eq!(s, 1 << bits);
            assert!((0..c.len()).all(|i| c.range(i).1 >= 1));
        }
    }

    #[test]
    fn find_inverts_range() {
        let mut c = Cdf::new();
        let logits: Vec<i32> = (0..50).map(|i| (i % 5) * ONE).collect();
        c.set_from_logits(&logits, 1 << 16);
        for s in 0..c.len() {
            let (lo, f) = c.range(s);
            assert_eq!(c.find(lo), s);
            assert_eq!(c.find(lo + f - 1), s);
        }
    }

    #[test]
    fn matches_float_softmax() {
        let mut c = Cdf::new();
        let logits: Vec<i32> = [3.0, 1.0, 0.5, -2.0, -7.0, 0.0]
            .iter()
            .map(|&x: &f64| (x * ONE as f64) as i32)
            .collect();
        c.set_from_logits(&logits, 1 << 20);
        let z: f64 = logits.iter().map(|&l| (l as f64 / ONE as f64).exp()).sum();
        for (i, &l) in logits.iter().enumerate() {
            let p = (l as f64 / ONE as f64).exp() / z;
            let q = c.range(i).1 as f64 / (1u64 << 20) as f64;
            assert!(
                (p - q).abs() < 1e-5 + 2.0 / (1u64 << 20) as f64,
                "{i}: {p} vs {q}"
            );
        }
    }

    #[test]
    fn extreme_logits_are_safe() {
        let mut c = Cdf::new();
        c.set_from_logits(&[i32::MAX, i32::MIN, 0, i32::MIN], 1 << 16);
        assert_eq!(c.range(0).1, (1 << 16) - 3);
        assert_eq!(c.range(1).1, 1);
    }
}
