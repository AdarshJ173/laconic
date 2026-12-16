//! Binary arithmetic coder with minimal termination, built for very short messages.
//!
//! This is the classic 32-bit Witten–Neal–Cleary coder (CACM 1987) with "pending"
//! (underflow) bits, plus one change for short messages: **minimal termination**.
//!
//! The decoder reads zero bits past the end of the input. So the encoder can finish
//! on the value inside the final interval that has the most trailing zeros, emit
//! only its significant bits, and then drop every trailing zero byte. A long
//! stream pays about 2 bits of termination; here it is usually less than one byte
//! in total, and a highly probable message can encode to **zero bytes**.
//!
//! Probabilities are integer frequency tables (see [`crate::cdf`]). Every operation
//! is integer arithmetic, so the coder is bit-exact on every platform.

use alloc::vec::Vec;

const CODE_BITS: u32 = 32;
const TOP: u64 = (1 << CODE_BITS) - 1;
const HALF: u64 = 1 << (CODE_BITS - 1);
const QUARTER: u64 = 1 << (CODE_BITS - 2);
const THREE_QUARTERS: u64 = 3 * QUARTER;

/// Largest supported frequency total. The interval always holds more than a
/// quarter of the code space, so totals up to 2^(CODE_BITS-2) can never collapse
/// a symbol's sub-interval to zero width.
pub const MAX_TOTAL: u32 = 1 << (CODE_BITS - 2);

/// Writes bits most-significant first into a byte vector.
#[derive(Default, Clone, Debug)]
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    n: u8,
}

impl BitWriter {
    #[inline]
    fn push(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | bit as u8;
        self.n += 1;
        if self.n == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.n = 0;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.bytes.push(self.cur << (8 - self.n));
        }
        // The decoder reads zeros past the end, so trailing zero bytes carry no
        // information and are dropped.
        while self.bytes.last() == Some(&0) {
            self.bytes.pop();
        }
        self.bytes
    }
}

/// Arithmetic encoder. Feed it symbols as `(cumulative_low, frequency, total)`
/// triples, then call [`Encoder::finish`].
#[derive(Clone, Debug)]
pub struct Encoder {
    low: u64,
    high: u64,
    pending: u32,
    out: BitWriter,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    /// A fresh encoder covering the whole code space.
    pub fn new() -> Self {
        Self {
            low: 0,
            high: TOP,
            pending: 0,
            out: BitWriter::default(),
        }
    }

    #[inline]
    fn emit(&mut self, bit: bool) {
        self.out.push(bit);
        while self.pending > 0 {
            self.out.push(!bit);
            self.pending -= 1;
        }
    }

    /// Encode one symbol occupying `[cum, cum + freq)` out of `total`.
    ///
    /// # Panics
    /// In debug builds, if `freq == 0`, the range exceeds `total`, or
    /// `total > MAX_TOTAL`. A zero-frequency symbol cannot be coded.
    #[inline]
    pub fn encode(&mut self, cum: u32, freq: u32, total: u32) {
        debug_assert!(freq > 0 && cum as u64 + freq as u64 <= total as u64);
        debug_assert!(total <= MAX_TOTAL);
        let range = self.high - self.low + 1;
        let t = total as u64;
        self.high = self.low + range * (cum as u64 + freq as u64) / t - 1;
        self.low += range * cum as u64 / t;
        loop {
            if self.high < HALF {
                self.emit(false);
            } else if self.low >= HALF {
                self.emit(true);
                self.low -= HALF;
                self.high -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTERS {
                self.pending += 1;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }

    /// Terminate with the fewest bits that pin down a value in the final interval.
    ///
    /// After renormalisation `low < HALF <= high` always holds, so the value
    /// `HALF` (a single `1` bit followed by zeros) is always inside the interval.
    /// Its pending bits are zeros, which the decoder supplies by itself, so they
    /// are stripped along with the padding. Termination therefore costs **one bit**,
    /// or **zero** when the interval already starts at 0 with nothing pending.
    pub fn finish(mut self) -> Vec<u8> {
        debug_assert!(self.low < HALF && HALF <= self.high);
        if !(self.low == 0 && self.pending == 0) {
            self.emit(true);
        }
        self.out.finish()
    }
}

/// Arithmetic decoder over a byte slice; bits past the end read as zero.
#[derive(Clone, Debug)]
pub struct Decoder<'a> {
    low: u64,
    high: u64,
    value: u64,
    input: &'a [u8],
    bitpos: usize,
}

impl<'a> Decoder<'a> {
    /// Start decoding `input`.
    pub fn new(input: &'a [u8]) -> Self {
        let mut d = Self {
            low: 0,
            high: TOP,
            value: 0,
            input,
            bitpos: 0,
        };
        for _ in 0..CODE_BITS {
            d.value = (d.value << 1) | d.next_bit();
        }
        d
    }

    #[inline]
    fn next_bit(&mut self) -> u64 {
        let byte = self.bitpos >> 3;
        let bit = match self.input.get(byte) {
            Some(b) => (b >> (7 - (self.bitpos & 7))) & 1,
            None => 0,
        };
        self.bitpos += 1;
        bit as u64
    }

    /// The cumulative-frequency target: the symbol to decode is the one whose
    /// `[cum, cum + freq)` contains this value.
    #[inline]
    pub fn target(&self, total: u32) -> u32 {
        let range = self.high - self.low + 1;
        (((self.value - self.low + 1) * total as u64 - 1) / range) as u32
    }

    /// Consume the symbol `[cum, cum + freq)` found via [`Decoder::target`].
    #[inline]
    pub fn consume(&mut self, cum: u32, freq: u32, total: u32) {
        let range = self.high - self.low + 1;
        let t = total as u64;
        self.high = self.low + range * (cum as u64 + freq as u64) / t - 1;
        self.low += range * cum as u64 / t;
        loop {
            if self.high < HALF {
            } else if self.low >= HALF {
                self.value -= HALF;
                self.low -= HALF;
                self.high -= HALF;
            } else if self.low >= QUARTER && self.high < THREE_QUARTERS {
                self.value -= QUARTER;
                self.low -= QUARTER;
                self.high -= QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.value = (self.value << 1) | self.next_bit();
        }
    }

    /// Number of input bits consumed beyond the real input (diagnostic).
    pub fn overrun_bits(&self) -> usize {
        self.bitpos.saturating_sub(self.input.len() * 8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Tiny deterministic PRNG (SplitMix64) so tests need no dependencies.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
    }

    /// Random frequency table with every entry >= 1, summing to `total`.
    fn table(rng: &mut Rng, n: usize, total: u32, skew: u32) -> Vec<u32> {
        let mut w: Vec<u64> = (0..n).map(|_| (rng.next() % 1000).pow(skew) + 1).collect();
        let s: u64 = w.iter().sum();
        let spare = total as u64 - n as u64;
        let mut f: Vec<u32> = w
            .iter_mut()
            .map(|x| 1 + (*x as u128 * spare as u128 / s as u128) as u32)
            .collect();
        let used: u32 = f.iter().sum();
        f[0] += total - used;
        f
    }

    fn cum(f: &[u32], s: usize) -> u32 {
        f[..s].iter().sum()
    }

    fn roundtrip(seed: u64, n_sym: usize, len: usize, total: u32, skew: u32) -> (usize, f64) {
        let mut rng = Rng(seed);
        let tables: Vec<Vec<u32>> = (0..len)
            .map(|_| table(&mut rng, n_sym, total, skew))
            .collect();
        // Sample symbols from each table so the stream is typical.
        let syms: Vec<usize> = tables
            .iter()
            .map(|f| {
                let r = (rng.next() % total as u64) as u32;
                let mut acc = 0;
                f.iter()
                    .position(|&x| {
                        acc += x;
                        r < acc
                    })
                    .unwrap()
            })
            .collect();
        let mut enc = Encoder::new();
        let mut ideal = 0.0f64;
        for (f, &s) in tables.iter().zip(&syms) {
            enc.encode(cum(f, s), f[s], total);
            ideal += -libm_log2(f[s] as f64 / total as f64);
        }
        let bytes = enc.finish();
        let mut dec = Decoder::new(&bytes);
        for (f, &s) in tables.iter().zip(&syms) {
            let t = dec.target(total);
            let mut acc = 0;
            let got = f
                .iter()
                .position(|&x| {
                    acc += x;
                    t < acc
                })
                .unwrap();
            assert_eq!(got, s, "seed {seed} mismatch");
            dec.consume(cum(f, got), f[got], total);
        }
        (bytes.len(), ideal)
    }

    fn libm_log2(x: f64) -> f64 {
        // std-only helper for tests
        x.log2()
    }

    #[test]
    fn roundtrips_random_streams() {
        for seed in 0..400 {
            let len = (seed as usize * 7) % 200;
            let skew = 1 + (seed % 4) as u32;
            let total = [1 << 10, 1 << 16, 1 << 20, MAX_TOTAL][seed as usize % 4];
            roundtrip(seed, 2 + (seed as usize % 300), len, total, skew);
        }
    }

    #[test]
    fn overhead_is_under_one_byte_plus_rounding() {
        // Termination should cost < 8 bits over the ideal information content
        // (plus the sub-bit coding loss of 32-bit arithmetic).
        let mut worst = 0.0f64;
        for seed in 0..300 {
            let (bytes, ideal) = roundtrip(1000 + seed, 257, 40, 1 << 16, 3);
            let over = bytes as f64 * 8.0 - ideal;
            worst = worst.max(over);
        }
        assert!(worst < 9.0, "worst termination overhead {worst} bits");
    }

    #[test]
    fn certain_symbols_cost_nothing() {
        // A symbol with probability ~1 (total - 1 out of total) repeated many times
        // should encode to (almost) nothing.
        let total = 1 << 16;
        let mut enc = Encoder::new();
        for _ in 0..50 {
            enc.encode(0, total - 1, total);
        }
        let bytes = enc.finish();
        assert!(bytes.len() <= 1, "got {} bytes", bytes.len());
        let mut dec = Decoder::new(&bytes);
        for _ in 0..50 {
            assert!(dec.target(total) < total - 1);
            dec.consume(0, total - 1, total);
        }
    }

    #[test]
    fn empty_stream_is_empty() {
        assert_eq!(Encoder::new().finish(), vec![]);
    }

    #[test]
    fn last_symbol_of_alphabet_roundtrips() {
        // Exercise the top edge of the interval repeatedly.
        let total = 1 << 16;
        let mut enc = Encoder::new();
        for _ in 0..100 {
            enc.encode(total - 1, 1, total);
        }
        let bytes = enc.finish();
        let mut dec = Decoder::new(&bytes);
        for _ in 0..100 {
            assert_eq!(dec.target(total), total - 1);
            dec.consume(total - 1, 1, total);
        }
    }
}
