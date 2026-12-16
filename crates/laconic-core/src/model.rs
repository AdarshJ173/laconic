//! The `.lcm` model file format, parsed zero-copy.
//!
//! A model is a small byte-level transformer whose weights are int8 with one u32
//! scale per output row. The parsed [`Model`] borrows weight bytes straight from
//! the file buffer, so a microcontroller can run directly from flash.
//!
//! ```text
//! magic            4  b"LCN1"
//! arch             u8 1 = pre-norm transformer, ReLU^2 MLP, learned positions
//! reserved         u8
//! d_model          u16
//! n_layer          u16
//! n_head           u16
//! d_ff             u16
//! ctx              u16 maximum sequence length, BOS included
//! vocab_in         u16 input symbols  (256 bytes + EOS + BOS = 258)
//! vocab_out        u16 output symbols (256 bytes + EOS = 257)
//! rms_eps_q32      u32 RMSNorm epsilon in units of 2^-32 (mean-square scale)
//! tensors          tok_emb [vocab_in, d], pos_emb [ctx, d],
//!                  per layer: wqkv [3d, d], wo [d, d], w1 [ff, d], w2 [d, ff],
//!                  head [vocab_out, d]
//! hash             u64 FNV-1a 64 of every preceding byte
//! ```
//!
//! Each tensor is `rows u32, cols u32, shift u8, scales [u32; rows], data [i8; rows*cols]`.
//! Real weight `= data[r][c] * scales[r] / 2^shift`. RMSNorm gains and the
//! attention `1/sqrt(d_head)` are folded into the weights at export time.

use alloc::vec::Vec;
use core::fmt;

/// Model file magic.
pub const MAGIC: &[u8; 4] = b"LCN1";
/// Input symbol for "beginning of message".
pub const BOS: u16 = 257;
/// Output symbol for "end of message".
pub const EOS: u16 = 256;

/// Why a model file was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// The file does not start with [`MAGIC`].
    BadMagic,
    /// Unknown architecture id.
    UnsupportedArch(u8),
    /// The file ended before a field could be read.
    Truncated,
    /// A tensor has the wrong shape for the declared hyperparameters.
    Shape(&'static str),
    /// A hyperparameter is out of range.
    Invalid(&'static str),
    /// The trailing hash does not match the content.
    HashMismatch,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::BadMagic => write!(f, "not a Laconic model (bad magic)"),
            ModelError::UnsupportedArch(a) => write!(f, "unsupported architecture {a}"),
            ModelError::Truncated => write!(f, "model file truncated"),
            ModelError::Shape(t) => write!(f, "tensor {t} has the wrong shape"),
            ModelError::Invalid(w) => write!(f, "invalid hyperparameter: {w}"),
            ModelError::HashMismatch => write!(f, "model hash mismatch (corrupted file)"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ModelError {}

/// FNV-1a, 64-bit. Small, dependency-free, deterministic; used for integrity
/// and as the model's identity, not for security.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// An int8 matrix with per-row scales, borrowed from the model file.
#[derive(Clone, Debug)]
pub struct QMatrix<'a> {
    /// Number of rows (outputs).
    pub rows: usize,
    /// Number of columns (inputs).
    pub cols: usize,
    /// Fixed-point exponent: real scale = `scales[r] / 2^shift`.
    pub shift: u32,
    /// Per-row scale mantissas.
    pub scales: Vec<u32>,
    /// Row-major int8 data stored as raw bytes (reinterpret each as `i8`).
    pub data: &'a [u8],
}

impl QMatrix<'_> {
    /// Row `r` as raw bytes.
    #[inline]
    pub fn row(&self, r: usize) -> &[u8] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// Weights of one transformer block.
#[derive(Clone, Debug)]
pub struct Layer<'a> {
    /// Fused query/key/value projection `[3d, d]` (input RMSNorm gain folded in).
    pub wqkv: QMatrix<'a>,
    /// Attention output projection `[d, d]`.
    pub wo: QMatrix<'a>,
    /// MLP up projection `[ff, d]` (input RMSNorm gain folded in).
    pub w1: QMatrix<'a>,
    /// MLP down projection `[d, ff]`.
    pub w2: QMatrix<'a>,
}

/// Hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Residual width.
    pub d_model: usize,
    /// Number of blocks.
    pub n_layer: usize,
    /// Attention heads.
    pub n_head: usize,
    /// MLP hidden width.
    pub d_ff: usize,
    /// Maximum positions (BOS included).
    pub ctx: usize,
    /// Input vocabulary (bytes + EOS + BOS).
    pub vocab_in: usize,
    /// Output vocabulary (bytes + EOS).
    pub vocab_out: usize,
    /// RMSNorm epsilon, in units of 2^-32 of the mean square.
    pub rms_eps_q32: u32,
}

/// A parsed model.
#[derive(Clone, Debug)]
pub struct Model<'a> {
    /// Hyperparameters.
    pub config: Config,
    /// Token embedding `[vocab_in, d]`.
    pub tok_emb: QMatrix<'a>,
    /// Position embedding `[ctx, d]`.
    pub pos_emb: QMatrix<'a>,
    /// Transformer blocks.
    pub layers: Vec<Layer<'a>>,
    /// Output head `[vocab_out, d]` (final RMSNorm gain folded in).
    pub head: QMatrix<'a>,
    /// FNV-1a 64 of the file: the model's identity.
    pub hash: u64,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ModelError> {
        let end = self.pos.checked_add(n).ok_or(ModelError::Truncated)?;
        let s = self.buf.get(self.pos..end).ok_or(ModelError::Truncated)?;
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, ModelError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, ModelError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, ModelError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn matrix(
        &mut self,
        name: &'static str,
        rows: usize,
        cols: usize,
    ) -> Result<QMatrix<'a>, ModelError> {
        let r = self.u32()? as usize;
        let c = self.u32()? as usize;
        if r != rows || c != cols {
            return Err(ModelError::Shape(name));
        }
        let shift = self.u8()? as u32;
        if !(16..=62).contains(&shift) {
            return Err(ModelError::Shape(name));
        }
        let raw = self.take(rows.checked_mul(4).ok_or(ModelError::Truncated)?)?;
        let scales = raw
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let data = self.take(rows.checked_mul(cols).ok_or(ModelError::Truncated)?)?;
        Ok(QMatrix {
            rows,
            cols,
            shift,
            scales,
            data,
        })
    }
}

impl<'a> Model<'a> {
    /// Parse and validate a model file. The returned model borrows `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ModelError> {
        if bytes.len() < 4 + 8 || &bytes[..4] != MAGIC {
            return Err(ModelError::BadMagic);
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let stored = u64::from_le_bytes(tail.try_into().map_err(|_| ModelError::Truncated)?);
        let hash = fnv1a64(body);
        if stored != hash {
            return Err(ModelError::HashMismatch);
        }
        let mut r = Reader { buf: body, pos: 4 };
        let arch = r.u8()?;
        if arch != 1 {
            return Err(ModelError::UnsupportedArch(arch));
        }
        let _reserved = r.u8()?;
        let config = Config {
            d_model: r.u16()? as usize,
            n_layer: r.u16()? as usize,
            n_head: r.u16()? as usize,
            d_ff: r.u16()? as usize,
            ctx: r.u16()? as usize,
            vocab_in: r.u16()? as usize,
            vocab_out: r.u16()? as usize,
            rms_eps_q32: r.u32()?,
        };
        let c = config;
        if c.d_model == 0 || c.n_head == 0 || c.d_model % c.n_head != 0 {
            return Err(ModelError::Invalid(
                "d_model must be a positive multiple of n_head",
            ));
        }
        if c.d_ff == 0 || c.d_ff > 16384 || c.d_model > 8192 {
            return Err(ModelError::Invalid("width out of range"));
        }
        if c.ctx < 2 || c.vocab_in != 258 || c.vocab_out != 257 {
            return Err(ModelError::Invalid("vocabulary must be bytes+EOS(+BOS)"));
        }
        let d = c.d_model;
        let tok_emb = r.matrix("tok_emb", c.vocab_in, d)?;
        let pos_emb = r.matrix("pos_emb", c.ctx, d)?;
        let mut layers = Vec::with_capacity(c.n_layer);
        for _ in 0..c.n_layer {
            layers.push(Layer {
                wqkv: r.matrix("wqkv", 3 * d, d)?,
                wo: r.matrix("wo", d, d)?,
                w1: r.matrix("w1", c.d_ff, d)?,
                w2: r.matrix("w2", d, c.d_ff)?,
            });
        }
        let head = r.matrix("head", c.vocab_out, d)?;
        if r.pos != body.len() {
            return Err(ModelError::Invalid("trailing bytes after tensors"));
        }
        Ok(Model {
            config,
            tok_emb,
            pos_emb,
            layers,
            head,
            hash,
        })
    }

    /// Number of weights (int8 parameters).
    pub fn n_params(&self) -> usize {
        let m = |q: &QMatrix| q.rows * q.cols;
        m(&self.tok_emb)
            + m(&self.pos_emb)
            + m(&self.head)
            + self
                .layers
                .iter()
                .map(|l| m(&l.wqkv) + m(&l.wo) + m(&l.w1) + m(&l.w2))
                .sum::<usize>()
    }
}

/// Build a valid `.lcm` file with random weights (for tests and benchmarks).
///
/// The model is useless as a predictor, but encoding then decoding must still be
/// lossless, which makes it ideal for exercising the full codec path.
pub fn random_model_bytes(
    d: usize,
    n_layer: usize,
    n_head: usize,
    d_ff: usize,
    ctx: usize,
    seed: u64,
) -> Vec<u8> {
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(1);
    out.push(0);
    for v in [d, n_layer, n_head, d_ff, ctx, 258, 257] {
        out.extend_from_slice(&(v as u16).to_le_bytes());
    }
    out.extend_from_slice(&42950u32.to_le_bytes()); // eps = 1e-5
    let mut mat = |rows: usize, cols: usize, out: &mut Vec<u8>| {
        out.extend_from_slice(&(rows as u32).to_le_bytes());
        out.extend_from_slice(&(cols as u32).to_le_bytes());
        out.push(36);
        // scale ~ 1/(127*sqrt(cols)) real => mantissa 2^36 / (127 * sqrt(cols))
        let isq = crate::fixed::isqrt_u128(cols as u128).max(1) as u64;
        let sc = ((1u64 << 36) / (127 * isq)) as u32;
        for _ in 0..rows {
            out.extend_from_slice(&sc.to_le_bytes());
        }
        for _ in 0..rows * cols {
            out.push((next() % 255) as u8 ^ 0x80);
        }
    };
    mat(258, d, &mut out);
    mat(ctx, d, &mut out);
    for _ in 0..n_layer {
        mat(3 * d, d, &mut out);
        mat(d, d, &mut out);
        mat(d_ff, d, &mut out);
        mat(d, d_ff, &mut out);
    }
    mat(257, d, &mut out);
    let h = fnv1a64(&out);
    out.extend_from_slice(&h.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_random_model() {
        let b = random_model_bytes(32, 2, 4, 64, 40, 1);
        let m = Model::parse(&b).unwrap();
        assert_eq!(m.config.d_model, 32);
        assert_eq!(m.layers.len(), 2);
        assert_eq!(
            m.n_params(),
            258 * 32 + 40 * 32 + 257 * 32 + 2 * (3 * 32 * 32 + 32 * 32 + 2 * 64 * 32)
        );
    }

    #[test]
    fn rejects_corruption() {
        let mut b = random_model_bytes(16, 1, 2, 32, 8, 2);
        assert!(Model::parse(&b).is_ok());
        b[40] ^= 1;
        assert_eq!(Model::parse(&b).unwrap_err(), ModelError::HashMismatch);
        assert_eq!(
            Model::parse(b"nope-nope-nope").unwrap_err(),
            ModelError::BadMagic
        );
        let short = random_model_bytes(16, 1, 2, 32, 8, 2);
        assert!(Model::parse(&short[..short.len() / 2]).is_err());
    }
}
