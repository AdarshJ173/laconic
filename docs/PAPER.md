# Laconic: deterministic integer language models as a wire codec for short messages in every language

*Technical report. Code, models, data pipeline and every number below are in this repository.*

## Abstract

Language models are excellent compressors, but neural compression has stayed off the
wire. Floating-point inference is not reproducible across devices, and a single
differing probability desynchronises an arithmetic decoder.

Laconic is a byte-level transformer whose whole forward pass is integer arithmetic:
- Q16.16 activations and int8 weights with per-row scales;
- RMSNorm via an integer square root and a fixed-point softmax.

The outputs are bit-identical on x86-64 (SSE2 and AVX2), aarch64, big-endian s390x,
WebAssembly and `no_std` Cortex-M builds.

Paired with a 32-bit arithmetic coder and a 1-byte frame header, a 0.89M-parameter model
(0.9 MB) trained for 11 minutes on one consumer GPU does the following on held-out data:
- Real SMS: 29.3 bytes per message, against 66.9 for UTF-8 and 43.6 for Unishox2
  (the compressor Meshtastic ships).
- Social-media messages in English and 55 translations: 20.6 bytes, against 59.9 for
  UTF-8.
- The cost gap between languages shrinks from 3.3× to 1.4×.
- Quantisation-aware training makes the integer model 0.06% worse than float.

A framed message is never longer than its text plus one byte.

## 1. Problem

Hundreds of millions of messages a day cross links that charge per byte or per segment:
- SMS: 140 bytes per segment, and only 70 characters for non-Latin scripts.
- Iridium SBD: 50-byte credits.
- LoRa: 51–222-byte payloads and duty-cycle limits.
- APRS, HF radio and satellite IoT.

The users who most need these links (disaster zones, rural areas, maritime crews, people
in countries with expensive data) often write in scripts that UTF-8 encodes at 2–3 bytes
per character.

General-purpose compressors cannot help, because a short message carries no context to
exploit:
- On our SMS set, brotli-11 saves 14% and zstd-19 with a trained 64 KiB dictionary saves 17%.
- Small-string coders do a little better: Unishox2 saves 35%.

LM-based compressors (LLMZip, ts_zip, FineZip, NNCP and others) reach far better ratios
on long text, but they target files on GPUs, in floating point. Their decoders break on
a different machine or library version, which rules out any wire.

## 2. Method

- **Model.** A pre-norm byte-level transformer (BOS + bytes + EOS) with learned absolute
  positions, a ReLU² MLP and context 256. The sizes we trained:
  - tiny: d=128, 4 layers, ff 512;
  - small: d=256, 6 layers;
  - base: d=384, 8 layers.
- **Integer inference.**
  - Each activation vector is quantised to int8 by absmax.
  - Weights are int8 with a u32 scale mantissa per output row and a per-tensor shift.
    The products are rescaled in 128-bit with round-half-up.
  - RMSNorm gains and `1/sqrt(d_head)` are folded into the weights.
  - Softmax uses a fixed-point `exp` and Q0.24 weights.
  - The logits feed a CDF builder that assigns integer frequencies summing to exactly 2^16,
    with every symbol at least 1. Any byte string therefore remains codable, at a cost of
    at most 16 bits per byte.
- **Training.** PyTorch with quantisation-aware training for the last 15% of steps. QAT
  mirrors the integer engine's quantisers, so the exported model's code length matches
  the trainer's estimate to within 0.15%.
- **Corpus.** 4.1M messages in 1,268 languages: MASSIVE, OASST1/2, Aya, WildChat user turns
  and tweets, plus FineWeb-2 sentences for languages without chat data. Batches are
  sampled by language, and 15% of the mass goes to web-only languages.
- **Wire.**
  - A 1-byte header holds a 2-bit mode (neural / raw) and a 6-bit model tag, with raw
    fallback.
  - The arithmetic coder flushes the fewest bytes possible and drops trailing zeros.
  - An optional base-84 GSM-safe text armour fits 127 bytes into one 160-character SMS.
- **Incremental coding.** While a message is being edited, the codec keeps the KV cache
  for the unchanged prefix and recomputes only the suffix. This makes live per-keystroke
  feedback cheap, even in the browser.

## 3. Results

Held-out ideal code length in bits per message (QAT models):

| set | tiny 0.89M | small 4.9M | base 14.5M |
|---|---|---|---|
| SMS (300) | 223.9 | 207.8 | 197.0 |
| MASSIVE sw | 91.6 | 76.4 | 65.8 |
| MASSIVE ta | 107.3 | 97.0 | 88.8 |
| WMT24++ hi_IN | 170.3 | 157.5 | 145.5 |
| WMT24++ en | 124.9 | 114.0 | 105.9 |

Quality improves monotonically with size on all 19 evaluation sets.

Coded sizes in bytes per message, with every payload decoded and verified:

| set | UTF-8 | brotli | zstd+dict | Unishox2 | smaz | tiny | small | base |
|---|---|---|---|---|---|---|---|---|
| SMS (300) | 66.9 | 57.2 | 55.7 | 43.6 | 46.5 | 29.3 | 27.3 | 26.0 |
| WMT24++, mean of 56 locales | 59.9 | 52.9 | 47.2 | 35.4 | 60.6 | 20.6 | 19.2 | 18.2 |

**Equity.** On parallel text (meaning held fixed):
- In UTF-8, Tamil costs 3.3× as many bytes as English.
- With Laconic tiny, the most expensive of the 56 locales costs 1.4× the cheapest.

**Determinism.** For the trained models:
- Golden payloads and FNV-1a digests over every logit are byte-identical on x86-64
  (native), aarch64 and s390x (qemu-user), and in the browser's WASM build.
- Every visitor's browser re-checks them on the website.
- CI re-proves this on every push.

**Speed.**
- In WebAssembly (SIMD), encoding takes 0.34 ms/byte with tiny and 1.6 ms/byte with
  small, on a loaded 4-core container.
- The native AVX2 build is 2.5× faster than baseline SSE2 codegen, with identical output.

**Cost.** All GPU work, including corpus building and three training runs, cost US$0.26.

## 4. Limitations and next steps

- **Robustness.** Messages are coded independently, so a corrupt bit loses only its own
  message. Within a message, though, there is no error correction; links must supply
  their own, as LoRa and SBD do.
- **Memory.** The KV cache is int32: 1 MiB for tiny at full context. Microcontrollers need a
  shorter context or a narrower cache, and that requires retraining with a matching
  quantiser.
- **Training budget.** The models are small and under-trained (11–25 GPU-minutes).
  Scaling the data, distilling from a larger LM, and conditioning on a shared
  conversation history (both phones keep the thread) are the obvious levers.
  Conversation context alone should cut reply sizes substantially.
- **Model distribution.** Both ends need the same model file, and the 6-bit tag only
  catches most mismatches. A model registry keyed by the full 64-bit hash is the
  deployment story.

## Reproduce

```sh
cargo test --workspace && scripts/determinism.sh          # engine + bit-identity
python train/train.py --corpus corpus.npz --out runs/tiny --d 128 --layers 4 --heads 4 --ff 512 --minutes 11
scripts/ship-model.sh tiny runs/tiny/model.lcm             # verify, benchmark, package for the web
scripts/model-determinism.sh tiny                          # trained-model bit-identity
```
