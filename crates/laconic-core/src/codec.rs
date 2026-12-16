//! The codec: language model + arithmetic coder.
//!
//! A message is coded as `BOS, b0, b1, ..., b(n-1), EOS`. Each byte is coded with
//! the model's prediction given the bytes before it, and the coded EOS tells the
//! decoder where to stop. No length field is needed, and the coder's trailing
//! zero bytes are dropped.
//!
//! Two wire formats:
//! * **bare**: just the coded payload. Both sides must already agree on the model.
//! * **framed**: one header byte, then the payload:
//!   ```text
//!   bit 7..6  mode   00 = neural, 01 = raw UTF-8, 10/11 reserved
//!   bit 5..0  tag    low 6 bits of the model hash (detects a model mismatch)
//!   ```
//!   If neural coding would not beat raw bytes, the encoder sends raw, so a framed
//!   message is **never longer than the text plus one byte**.

use crate::cdf::{Cdf, PROB_BITS};
use crate::coder::{Decoder, Encoder};
use crate::engine::Session;
use crate::model::{Model, BOS, EOS};
use alloc::vec::Vec;
use core::fmt;

/// Why a message could not be coded or decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// The message is longer than the model's context allows.
    TooLong {
        /// Bytes in the message.
        len: usize,
        /// Maximum bytes per message for this model.
        max: usize,
    },
    /// The payload decoded past the context without an end-of-message symbol:
    /// it is corrupted or was made with another model.
    NoEnd,
    /// The framed header names a different model.
    WrongModel,
    /// Unknown framed mode.
    BadMode(u8),
    /// The framed message is empty.
    Empty,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecError::TooLong { len, max } => {
                write!(f, "message is {len} bytes; this model codes at most {max}")
            }
            CodecError::NoEnd => write!(f, "corrupted payload or wrong model (no end-of-message)"),
            CodecError::WrongModel => write!(f, "message was encoded with a different model"),
            CodecError::BadMode(m) => write!(f, "unknown framing mode {m}"),
            CodecError::Empty => write!(f, "empty frame"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CodecError {}

const MODE_NEURAL: u8 = 0b00;
const MODE_RAW: u8 = 0b01;

/// Reusable encoder/decoder bound to one model.
pub struct Codec<'m> {
    session: Session<'m>,
    cdf: Cdf,
    total: u32,
    tag: u8,
    max_len: usize,
    /// The last text walked and the `(cum, freq)` of each of its bytes and
    /// of EOS. The session still holds that text's KV cache, so a new text
    /// sharing a prefix only pays for the bytes after it (live typing).
    seen: Vec<u8>,
    ranges: Vec<(u32, u32)>,
}

impl<'m> Codec<'m> {
    /// A codec for `model`.
    pub fn new(model: &'m Model<'m>) -> Self {
        Self {
            session: Session::new(model),
            cdf: Cdf::new(),
            total: 1 << PROB_BITS,
            tag: (model.hash & 0x3F) as u8,
            max_len: model.config.ctx - 1,
            seen: Vec::new(),
            ranges: Vec::new(),
        }
    }

    /// Longest message (in bytes) this model can code.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    fn check_len(&self, text: &[u8]) -> Result<(), CodecError> {
        if text.len() > self.max_len {
            return Err(CodecError::TooLong {
                len: text.len(),
                max: self.max_len,
            });
        }
        Ok(())
    }

    /// Visit the frequency `(cum, freq)` the model assigns to every symbol of
    /// `text` followed by EOS.
    ///
    /// Work is shared with the previous call: only bytes after the common
    /// prefix are run through the model. The result is bit-identical to a
    /// fresh walk because each step depends only on earlier positions.
    fn walk(&mut self, text: &[u8], mut visit: impl FnMut(u32, u32, u32)) {
        let k = self.seen.iter().zip(text).take_while(|(a, b)| a == b).count();
        let k = k.min(self.session.position().saturating_sub(1));
        self.seen.truncate(k);
        self.ranges.truncate(k);
        // Regenerate the logits that predict byte k: rewind to just before
        // its predecessor (BOS when k == 0) and step it again.
        self.session.truncate(k);
        let mut logits = self.session.step(if k == 0 { BOS } else { text[k - 1] as u16 });
        for &b in &text[k..] {
            self.cdf.set_from_logits(logits, self.total);
            self.ranges.push(self.cdf.range(b as usize));
            self.seen.push(b);
            // Step after every byte, the last included: its logits code EOS.
            logits = self.session.step(b as u16);
        }
        self.cdf.set_from_logits(logits, self.total);
        let eos = self.cdf.range(EOS as usize);
        for &(c, f) in self.ranges.iter().chain(core::iter::once(&eos)) {
            visit(c, f, self.total);
        }
    }

    /// Encode `text` as a bare payload.
    pub fn encode_bare(&mut self, text: &[u8]) -> Result<Vec<u8>, CodecError> {
        self.check_len(text)?;
        let mut enc = Encoder::new();
        self.walk(text, |c, f, t| enc.encode(c, f, t));
        Ok(enc.finish())
    }

    /// Decode a bare payload.
    pub fn decode_bare(&mut self, payload: &[u8]) -> Result<Vec<u8>, CodecError> {
        let mut dec = Decoder::new(payload);
        let mut out = Vec::new();
        self.seen.clear();
        self.ranges.clear();
        self.session.reset();
        let mut logits = self.session.step(BOS);
        loop {
            self.cdf.set_from_logits(logits, self.total);
            let s = self.cdf.find(dec.target(self.total));
            let (c, f) = self.cdf.range(s);
            dec.consume(c, f, self.total);
            if s == EOS as usize {
                return Ok(out);
            }
            if out.len() >= self.max_len {
                return Err(CodecError::NoEnd);
            }
            out.push(s as u8);
            logits = self.session.step(s as u16);
        }
    }

    /// Encode `text` with a one-byte header; never longer than `text.len() + 1`.
    pub fn encode(&mut self, text: &[u8]) -> Result<Vec<u8>, CodecError> {
        let neural = if text.len() <= self.max_len {
            Some(self.encode_bare(text)?)
        } else {
            None
        };
        let mut out = Vec::with_capacity(text.len() + 1);
        match neural {
            Some(p) if p.len() < text.len() => {
                out.push((MODE_NEURAL << 6) | self.tag);
                out.extend_from_slice(&p);
            }
            _ => {
                out.push((MODE_RAW << 6) | self.tag);
                out.extend_from_slice(text);
            }
        }
        Ok(out)
    }

    /// Decode a framed message produced by [`Codec::encode`].
    pub fn decode(&mut self, frame: &[u8]) -> Result<Vec<u8>, CodecError> {
        let (&h, body) = frame.split_first().ok_or(CodecError::Empty)?;
        let mode = h >> 6;
        match mode {
            MODE_RAW => Ok(body.to_vec()),
            MODE_NEURAL => {
                if h & 0x3F != self.tag {
                    return Err(CodecError::WrongModel);
                }
                self.decode_bare(body)
            }
            m => Err(CodecError::BadMode(m)),
        }
    }

    /// Per-symbol model frequencies for `text` + EOS, out of [`Codec::total`].
    /// The cost of symbol `i` is `log2(total / freq[i])` bits.
    pub fn frequencies(&mut self, text: &[u8]) -> Result<Vec<u32>, CodecError> {
        self.check_len(text)?;
        let mut v = Vec::with_capacity(text.len() + 1);
        self.walk(text, |_, f, _| v.push(f));
        Ok(v)
    }

    /// The model's distribution over the symbol that would follow `text`
    /// (symbol 256 is end-of-message). Shares work with the previous call.
    pub fn next(&mut self, text: &[u8]) -> Result<&Cdf, CodecError> {
        self.check_len(text)?;
        self.walk(text, |_, _, _| {});
        Ok(&self.cdf)
    }

    /// Frequency total used by the coder.
    pub fn total(&self) -> u32 {
        self.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::random_model_bytes;
    use alloc::string::String;

    fn texts() -> Vec<String> {
        let mut v: Vec<String> = [
            "",
            "If.",
            "Hello, are you coming to the meeting tonight?",
            "नमस्ते, आप कैसे हैं?",
            "எங்கே இருக்கிறீர்கள்? 🚑 need help",
            "我们在山顶，一切安全。",
            "\u{0}\u{1}\u{7f} binary-ish \t\n",
        ]
        .iter()
        .map(|s| String::from(*s))
        .collect();
        // every single byte value inside a valid UTF-8 string context
        v.push((0u8..128).map(|b| b as char).collect());
        v
    }

    #[test]
    fn bare_roundtrip_with_random_model() {
        let bytes = random_model_bytes(32, 2, 4, 64, 160, 7);
        let model = Model::parse(&bytes).unwrap();
        let mut c = Codec::new(&model);
        for t in texts() {
            let p = c.encode_bare(t.as_bytes()).unwrap();
            assert_eq!(c.decode_bare(&p).unwrap(), t.as_bytes(), "text {t:?}");
        }
    }

    /// Typing, deleting and editing in the middle must give exactly the bytes a
    /// fresh codec gives, although the warm codec only recomputes the suffix.
    #[test]
    fn incremental_walk_matches_fresh() {
        let bytes = random_model_bytes(32, 2, 4, 64, 96, 11);
        let model = Model::parse(&bytes).unwrap();
        let mut warm = Codec::new(&model);
        let mut text: Vec<u8> = Vec::new();
        let mut s = 99u64;
        let mut rnd = |n: u64| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) % n
        };
        for step in 0..400 {
            match rnd(6) {
                0 | 1 | 2 if text.len() < 90 => text.push(b"aei ou,.xyz"[rnd(11) as usize]),
                3 => {
                    text.pop();
                }
                4 if !text.is_empty() => {
                    let i = rnd(text.len() as u64) as usize;
                    text[i] = b'#';
                }
                _ => text.truncate(rnd(text.len() as u64 + 1) as usize),
            }
            let mut fresh = Codec::new(&model);
            let want = fresh.encode_bare(&text).unwrap();
            assert_eq!(warm.encode_bare(&text).unwrap(), want, "step {step}");
            assert_eq!(warm.frequencies(&text).unwrap(), fresh.frequencies(&text).unwrap());
            if step % 50 == 0 {
                // decoding resets the warm state; it must stay correct after
                assert_eq!(warm.decode_bare(&want).unwrap(), text);
            }
        }
    }

    #[test]
    fn framed_never_exceeds_raw_plus_one() {
        let bytes = random_model_bytes(32, 2, 4, 64, 160, 9);
        let model = Model::parse(&bytes).unwrap();
        let mut c = Codec::new(&model);
        for t in texts() {
            let f = c.encode(t.as_bytes()).unwrap();
            assert!(f.len() <= t.len() + 1);
            assert_eq!(c.decode(&f).unwrap(), t.as_bytes());
        }
        // longer than the context: raw fallback, still decodable
        let long = "x".repeat(500);
        let f = c.encode(long.as_bytes()).unwrap();
        assert_eq!(f.len(), 501);
        assert_eq!(c.decode(&f).unwrap(), long.as_bytes());
    }

    #[test]
    fn detects_wrong_model() {
        let a = random_model_bytes(16, 1, 2, 32, 64, 1);
        let b = random_model_bytes(16, 1, 2, 32, 64, 2);
        let (ma, mb) = (Model::parse(&a).unwrap(), Model::parse(&b).unwrap());
        if ma.hash & 0x3F == mb.hash & 0x3F {
            return; // 1-in-64 tag collision; nothing to test
        }
        let mut ca = Codec::new(&ma);
        let mut cb = Codec::new(&mb);
        let f = ca
            .encode("a fairly ordinary message, long enough to compress".as_bytes())
            .unwrap();
        if f[0] >> 6 == MODE_NEURAL {
            assert_eq!(cb.decode(&f).unwrap_err(), CodecError::WrongModel);
        }
    }

    #[test]
    fn decoding_garbage_never_panics() {
        let bytes = random_model_bytes(16, 1, 2, 32, 48, 3);
        let model = Model::parse(&bytes).unwrap();
        let mut c = Codec::new(&model);
        for i in 0..200u32 {
            let junk: Vec<u8> = (0..(i % 37))
                .map(|j| (i.wrapping_mul(2654435761).wrapping_add(j * 97) >> 7) as u8)
                .collect();
            let _ = c.decode_bare(&junk);
            let _ = c.decode(&junk);
        }
    }

    #[test]
    fn frequencies_match_encoded_length() {
        let bytes = random_model_bytes(32, 2, 4, 64, 160, 11);
        let model = Model::parse(&bytes).unwrap();
        let mut c = Codec::new(&model);
        let t = "frequencies should predict the coded size";
        let freqs = c.frequencies(t.as_bytes()).unwrap();
        let ideal: f64 = freqs
            .iter()
            .map(|&f| (c.total() as f64 / f as f64).log2())
            .sum();
        let real = c.encode_bare(t.as_bytes()).unwrap().len() as f64 * 8.0;
        assert!(
            real >= ideal - 1.0 && real <= ideal + 9.0,
            "ideal {ideal} real {real}"
        );
    }
}
