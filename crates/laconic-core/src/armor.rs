//! SMS armour: carry a binary payload in ordinary text messages.
//!
//! A payload is read as one big-endian integer and written in base 84 using
//! only characters that are both ASCII and in the GSM 03.38 basic alphabet,
//! so every phone and every gateway sends them as 7-bit GSM text: 160
//! characters per SMS, about 127 bytes of payload. Spaces, `@` (GSM 0x00,
//! dropped by some gateways) and line breaks are excluded.
//!
//! The armoured length is the least `n` with `84^n >= 256^len`, so `n` alone
//! tells the decoder how many bytes to expect: no length prefix, no padding.

use alloc::string::String;
use alloc::vec::Vec;

/// The 84 armour characters, in digit order.
pub const ALPHABET: &[u8; 84] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!\"#$%&'()*+,-./:;<=>?_";

/// log2(84) in Q40 fixed point.
const LOG2_84_Q40: u128 = 7_028_427_334_780; // round(6.392317422778761 * 2^40)

/// Characters needed to armour `len` bytes.
pub fn chars_for(len: usize) -> usize {
    // least n with n*log2(84) >= 8*len
    let need = (8 * len as u128) << 40;
    need.div_ceil(LOG2_84_Q40) as usize
}

/// Payload bytes carried by `n` armour characters, or `None` if no payload
/// length armours to exactly `n` characters.
pub fn bytes_for(n: usize) -> Option<usize> {
    // chars_for is strictly increasing; invert by search around the estimate
    let est = (n as u128 * LOG2_84_Q40 >> 40) as usize / 8;
    (est.saturating_sub(2)..=est + 2).rev().find(|&l| chars_for(l) == n)
}

/// Armour `payload` as GSM-safe text.
pub fn encode(payload: &[u8]) -> String {
    let n = chars_for(payload.len());
    // big-endian bytes -> little-endian u32 limbs
    let mut limbs: Vec<u32> = Vec::with_capacity(payload.len() / 4 + 1);
    for chunk in payload.rchunks(4) {
        let mut v = 0u32;
        for &b in chunk {
            v = v << 8 | b as u32;
        }
        limbs.push(v);
    }
    let mut digits = Vec::with_capacity(n);
    for _ in 0..n {
        let mut rem = 0u64;
        for l in limbs.iter_mut().rev() {
            let cur = rem << 32 | *l as u64;
            *l = (cur / 84) as u32;
            rem = cur % 84;
        }
        digits.push(ALPHABET[rem as usize]);
    }
    digits.reverse();
    // every byte is in ALPHABET, which is ASCII
    digits.into_iter().map(char::from).collect()
}

/// Why armoured text could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArmorError {
    /// A character outside the armour alphabet.
    BadChar(char),
    /// No payload length armours to this many characters (text was cut or padded).
    BadLength,
    /// The number is too large for the implied length (corrupted).
    Overflow,
}

impl core::fmt::Display for ArmorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ArmorError::BadChar(c) => write!(f, "character {c:?} is not part of the armour alphabet"),
            ArmorError::BadLength => f.write_str("armoured text has an impossible length (truncated?)"),
            ArmorError::Overflow => f.write_str("armoured text is corrupted"),
        }
    }
}

/// Recover the payload from armoured text. Whitespace is ignored, so text that
/// a phone wrapped or a person retyped with spaces still decodes.
pub fn decode(text: &str) -> Result<Vec<u8>, ArmorError> {
    let mut digits = Vec::with_capacity(text.len());
    for c in text.chars().filter(|c| !c.is_whitespace()) {
        let d = ALPHABET.iter().position(|&a| a as char == c).ok_or(ArmorError::BadChar(c))?;
        digits.push(d as u32);
    }
    let len = bytes_for(digits.len()).ok_or(ArmorError::BadLength)?;
    let mut limbs = alloc::vec![0u32; len / 4 + 1];
    for &d in &digits {
        let mut carry = d as u64;
        for l in limbs.iter_mut() {
            let cur = *l as u64 * 84 + carry;
            *l = cur as u32;
            carry = cur >> 32;
        }
        if carry != 0 {
            return Err(ArmorError::Overflow);
        }
    }
    let mut out = Vec::with_capacity(len);
    for i in (0..len).rev() {
        out.push((limbs[i / 4] >> (8 * (i % 4))) as u8);
    }
    // anything above 256^len means corruption
    let top_bits = limbs.iter().enumerate().any(|(k, &l)| {
        let lo = 4 * k;
        if lo >= len {
            l != 0
        } else if lo + 4 > len {
            l >> (8 * (len - lo)) != 0
        } else {
            false
        }
    });
    if top_bits {
        return Err(ArmorError::Overflow);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alphabet_is_gsm_safe_and_unique() {
        let gsm = "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà";
        for (i, &c) in ALPHABET.iter().enumerate() {
            assert!(c.is_ascii_graphic() && c != b'@', "{}", c as char);
            assert!(gsm.contains(c as char), "{} not in GSM basic set", c as char);
            assert!(!ALPHABET[..i].contains(&c));
        }
    }

    /// Exact check of chars_for against big-integer powers for every length up to 600.
    #[test]
    fn chars_for_is_exact() {
        // compare 84^n with 256^len using repeated multiplication on u32 limbs
        fn pow(base: u32, e: usize) -> Vec<u32> {
            let mut v = alloc::vec![1u32];
            for _ in 0..e {
                let mut c = 0u64;
                for l in v.iter_mut() {
                    let cur = *l as u64 * base as u64 + c;
                    *l = cur as u32;
                    c = cur >> 32;
                }
                if c != 0 {
                    v.push(c as u32);
                }
            }
            v
        }
        fn ge(a: &[u32], b: &[u32]) -> bool {
            if a.len() != b.len() {
                return a.len() > b.len();
            }
            for i in (0..a.len()).rev() {
                if a[i] != b[i] {
                    return a[i] > b[i];
                }
            }
            true
        }
        for len in 0..600 {
            let n = chars_for(len);
            let p256 = pow(256, len);
            assert!(ge(&pow(84, n), &p256), "len {len}");
            if n > 0 {
                assert!(!ge(&pow(84, n - 1), &p256), "len {len} not minimal");
            }
            assert_eq!(bytes_for(n), Some(len));
        }
    }

    #[test]
    fn round_trips() {
        let mut s = 7u64;
        for len in 0..300 {
            let p: Vec<u8> = (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 56) as u8
                })
                .collect();
            for edge in [p.clone(), alloc::vec![0u8; len], alloc::vec![255u8; len]] {
                let t = encode(&edge);
                assert_eq!(t.len(), chars_for(len));
                assert_eq!(decode(&t).unwrap(), edge);
            }
        }
    }

    #[test]
    fn one_sms_holds_127_bytes() {
        assert!(chars_for(127) <= 160);
        assert!(chars_for(128) > 160);
    }

    #[test]
    fn rejects_corruption() {
        assert_eq!(decode("ab c"), decode("abc"));
        assert!(matches!(decode("a b@"), Err(ArmorError::BadChar('@'))));
        let t = encode(&[255u8; 10]);
        let mut big = String::from("_");
        big.push_str(&t[1..]);
        assert_eq!(decode(&big), Err(ArmorError::Overflow));
    }
}
