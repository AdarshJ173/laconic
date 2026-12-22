# Laconic

**A neural text codec for the world's narrowest links.** Laconic compresses short human
messages (SMS, satellite, LoRa mesh, HF radio) with a small byte-level transformer that
both ends share, driving an arithmetic coder. It works in every language, runs in a
browser tab or on a microcontroller, and decodes to **the same bits on every machine**,
because the network is evaluated in integers only.

> When Philip II threatened Sparta, *"If I invade Laconia, I will raze Sparta"*,
> the Spartans answered with one word: *"If."*

## Why

Billions of people still pay per byte or per segment, in the languages that cost the most:
- A Tamil SMS fits about 70 characters into a segment, and an English one 160.
- An Iridium SBD credit holds 50 bytes.
- A LoRa packet at SF12 takes more than a second of airtime for 50 bytes.

General-purpose compressors (gzip, brotli, zstd) do not help on short messages: they need
context they never get. Neural compressors win on ratio, but they have never been usable
on a wire. Floating-point inference is not bit-reproducible across CPUs, GPUs and
browsers, and one flipped probability desynchronises the decoder.

Laconic closes that gap:
- **Integer-only inference.** A Q16.16 transformer with int8 weights, integer RMSNorm and
  an integer softmax. Logits are bit-identical on x86-64, ARM64, big-endian s390x, WASM
  and Cortex-M (`no_std`). Golden digests are checked in CI (`scripts/determinism.sh`).
- **Byte-level and multilingual.** Trained on 4.1M messages in 1,268 languages: chat
  (MASSIVE, OASST, Aya, WildChat, tweets) plus FineWeb-2 for the long tail.
- **Wire-ready.**
  - A 1-byte header carries the mode (neural/raw) and a model tag, so the payload is
    never larger than the text + 1 byte.
  - A GSM-safe base-84 armour packs 127 bytes into one 160-character SMS.
- **Tiny.**
  - Core crate: zero dependencies, `forbid(unsafe_code)`.
  - WASM build: 78 KB with SIMD.

## Results

Mean bytes per message. Every Laconic payload includes its 1-byte header and was decoded
and checked byte for byte. Test sets were never seen in training.

| set | UTF-8 | brotli-11 | zstd-19 + 64K dict | unishox2 | smaz | **Laconic tiny** | **Laconic small** | **Laconic base** |
|---|---|---|---|---|---|---|---|---|
| SMS (300 real messages) | 66.9 | 57.2 | 55.7 | 43.6 | 46.5 | **29.3** | **27.3** | **26.0** |
| WMT24++ social, English + 55 translations | 59.9 | 52.9 | 47.2 | 35.4 | 60.6 | **20.6** | **19.2** | **18.2** |

| model | int8 params | file | trained | SMS bits/msg |
|---|---|---|---|---|
| tiny | 0.89M | 0.9 MB | 11 min, one RTX 3090 | 223.9 |
| small | 4.9M | 5.0 MB | 11 min (shared GPU) | 207.8 |
| base | 14.5M | 14.6 MB | 25 min | 197.0 |

Quality improves monotonically with size on every held-out set (`docs/RESULTS.md`).
All GPU work for this repository cost $0.26. Per-language rows are in `bench/results/`.

- **Equity.** For the same 200 messages, Tamil costs 3.3× English in UTF-8. With Laconic
  the worst language costs 1.4× the best, and the mean over all 55 languages is 21 bytes,
  versus 60 in UTF-8.
- **Integer inference costs nothing.** Quantisation-aware training ends 0.06% above the
  float model (223.93 vs 223.79 bits per SMS). The integer engine's ideal code length
  matches PyTorch to within 0.15%, and the arithmetic coder adds 2.8 bits per message.
- **Same bits everywhere.**
  - On 300 SMS, logit digests from the WASM build match the native x86-64 build 300/300.
  - The core suite passes on aarch64 and big-endian s390x.

## Try it

- **Website** (https://claude.ai/artifact/PUj63y58JcXGyf2CFkj7yK). Type in any language and watch the bytes drop. It decodes a pasted SMS,
  and it recomputes the golden digests in your browser to show they match a native
  build bit for bit.
- **CLI:**
  ```sh
  cargo build --release
  target/release/laconic encode -m model.lcm -f sms "Meet at the north ridge at 6"
  target/release/laconic decode -m model.lcm -f sms '<armoured text>'
  target/release/laconic bench  -m model.lcm messages.json
  ```

## Use it from your code

| from | how |
|---|---|
| Rust | `laconic-core`: `no_std`, zero dependencies. `Codec::new(&model).encode(text)` |
| C / C++ / firmware | `include/laconic.h` + `liblaconic_wasm.{a,so}`. See `examples/c/laconic_sms.c` |
| Python | `bindings/python/laconic.py` (ctypes, no build step): `Laconic("tiny.lcm").to_sms(text)` |
| JavaScript | `web/laconic.js` + `laconic.wasm` (79 KB, zero imports) |
| shell | `laconic encode -f sms`, `laconic decode -f sms` |

All five run the same integer engine and produce the same bytes.

## Layout

| path | what |
|---|---|
| `crates/laconic-core` | Integer transformer, CDF, arithmetic coder, wire format, SMS armour. `no_std`, no deps. |
| `crates/laconic-cli` | `laconic` CLI: encode/decode/analyze/bench/sizes/golden. |
| `crates/laconic-wasm` | C-ABI WASM module (no bindgen, zero imports); `web/laconic.js` wraps it. |
| `train/` | PyTorch training with QAT that mirrors the integer engine; LCN1 exporter; data pipeline; eval sets. |
| `bench/` | Baselines (brotli, zstd+dict, unishox2, smaz) and website data generation. |
| `web/` | The site: one HTML file, no framework, no build step. |
| `docs/DECISION.md` | Why this idea, and the 50 cross-examinations behind it. |

## How it works

1. Both ends hold the same model file (≈0.5–5 MB). Its hash travels in the header.
2. For each byte, the model outputs 257 integer logits (256 bytes + end-of-message).
   An integer softmax turns them into a 16-bit CDF in which every symbol keeps at least
   one count.
3. A 32-bit arithmetic coder spends `-log2 p` bits on each byte. Common phrasing in any
   language costs about 1–2 bits per byte; rare text never costs more than raw plus 1 byte.
4. The decoder runs the same integer model and recovers the exact bytes.

Every step is integer arithmetic with fixed rounding, so two machines that disagree on
floating point still agree on every bit.

## License

[Apache-2.0](LICENSE) for code. Models are released under the licences of their training data.
