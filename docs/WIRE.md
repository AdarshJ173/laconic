# Laconic wire format, v1

This is everything a second implementation needs to interoperate. The Rust crate
`laconic-core` is the reference. Its golden vectors (`crates/laconic-core/tests/golden.txt`,
`web/data/golden-*.json`) are the conformance test.

## 1. Frame

```text
+--------+---------------------------+
| header |  payload (0..n bytes)     |
+--------+---------------------------+
header bits 7..6  mode   00 neural · 01 raw UTF-8 · 10, 11 reserved (reject)
header bits 5..0  tag    model_hash & 0x3F
```

- **Raw** (`01`): the payload is the message bytes themselves. An encoder must choose
  raw whenever the neural payload would be longer than the text. A frame is therefore
  never longer than `len(text) + 1`.
- **Neural** (`00`): the payload is the arithmetic-coded message (§3). A decoder whose
  model tag differs must refuse (error "wrong model") rather than emit garbage. A tag
  match is a 63-in-64 check, not proof. Links that can afford it should exchange the
  full 64-bit hash once, out of band.
- **Bare** mode omits the header. Both sides must already agree on the model; this
  saves the byte on links with a fixed configuration.

There is no length field. The message ends at the coded EOS symbol, and the frame ends
where the link's own framing (SMS, SBD, LoRa packet) ends.

## 2. Symbols and model

- Input alphabet: bytes 0–255, EOS = 256, BOS = 257. Output alphabet: bytes 0–255 and EOS.
- A message of n ≤ ctx − 1 bytes is the sequence `BOS b0 … b(n−1) EOS`. The model is
  stepped on `BOS, b0, …`, and its output after each step predicts the next symbol.
- The model file (`.lcm`, magic `LCN1`) and the integer forward pass are specified in
  `crates/laconic-core/src/model.rs` and `engine.rs`. The model hash is FNV-1a-64 of
  every byte of the file before the hash.
- All arithmetic is integer:
  - Q16.16 activations, per-vector absmax int8 quantisation, and int8 weights with a
    u32 scale per row, rescaled in 128-bit.
  - RMSNorm uses an integer square root. Softmax uses a fixed-point `exp`.
  - Any conforming implementation reproduces the logits bit for bit. The golden
    digests are FNV-1a-64 over the little-endian bytes of every logit.

## 3. Coding

1. **Frequencies.** Logits become integer frequencies summing to exactly `2^16`. Every
   one of the 257 symbols gets at least 1, so any byte string stays codable (`cdf.rs`).
2. **Coder.** 32-bit Witten–Neal–Cleary arithmetic coding (CACM 1987) with pending-bit
   underflow handling, in symbol order, MSB first (`coder.rs`).
3. **Termination.** The encoder flushes the minimum number of bytes that pins the final
   interval, then drops trailing zero bytes. The decoder reads missing bytes as zero.

## 4. Text armour (optional)

For channels that carry text and not bytes (SMS, chat, paper), the frame is written in
base 84 over GSM-7-safe ASCII:

```text
0-9 A-Z a-z ! " # $ % & ' ( ) * + , - . / : ; < = > ? _
```

- The frame is one big-endian integer, written most significant digit first.
- `chars_for(n)` is the smallest k with 84^k ≥ 256^n. The decoder recovers n from k
  (the largest n with chars_for(n) = k) and ignores whitespace.
- 127 bytes fit one 160-character SMS segment.

## 5. Conformance

An implementation conforms if, for every model in `web/models/` and every message in its
`web/data/golden-<id>.json`:
- its logit digest equals `digest`;
- the frame it encodes decodes back to the text;
- `laconic golden` output matches it byte for byte. Golden payloads are bare (no header), so they also pin the coder.

`scripts/model-determinism.sh` runs this check on x86-64, aarch64, s390x and WASM.
