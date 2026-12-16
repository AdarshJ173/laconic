# Results

Everything here is reproducible from this repository:
- `train/train.py` trains a model.
- `scripts/ship-model.sh` verifies, benchmarks and packages it.
- `scripts/determinism.sh` proves the bit-identity.

## Models

All runs: one RTX 3090 (community cloud, $0.22/h), corpus v2 (4.1M messages, 436 MB,
1,268 languages: 93 conversational, 1,175 web-only from FineWeb-2), context 256 bytes,
and quantisation-aware training for the last 15% of steps.

| model | params (int8) | file | GPU time | bytes seen | SMS bits/msg (QAT) |
|---|---|---|---|---|---|
| cpu-smoke | 0.49M | 0.5 MB | (2 min CPU) | 3M | 298.0 |
| tiny | 0.89M | 0.9 MB | 11 min | 1.09B | 223.9 |
| small | 4.92M | 5.0 MB | 11 min (shared GPU) | 0.36B | 207.8 |
| base | 14.45M | 14.6 MB | 25 min | 0.58B | 197.0 |

"SMS bits/msg" is the model's ideal code length on 300 real SMS messages (mean 66.9 bytes
of UTF-8). The coded payload adds a 1-byte header and about 2.8 bits of coder overhead.

### Held-out evaluation (bits per message, QAT model)

| set | tiny | small | base |
|---|---|---|---|
| SMS 300 | 223.9 | 207.8 | 197.0 |
| MASSIVE en | 89.9 | 80.8 | 74.5 |
| MASSIVE hi | 99.7 | 88.2 | 76.1 |
| MASSIVE ar | 81.6 | 76.6 | 72.6 |
| MASSIVE zh-CN | 93.0 | 85.7 | 78.2 |
| MASSIVE sw | 91.6 | 76.4 | 65.8 |
| MASSIVE am | 100.3 | 89.4 | 77.8 |
| MASSIVE ta | 107.3 | 97.0 | 88.8 |
| MASSIVE ru | 109.7 | 96.8 | 85.9 |
| WMT24++ en | 124.9 | 114.0 | 105.9 |
| WMT24++ hi_IN | 170.3 | 157.5 | 145.5 |
| WMT24++ zh_CN | 146.5 | 137.7 | 129.8 |
| WMT24++ sw_KE | 155.0 | 146.9 | 139.4 |
| WMT24++ zu_ZA | 146.5 | 134.7 | 126.0 |
| WMT24++ ta_IN | 150.7 | 138.7 | 131.1 |
| WMT24++ ja_JP | 157.1 | 147.6 | 139.9 |

Every set improves monotonically with model size. Base is 12% below tiny on SMS and 28% below on Swahili, even though it saw half as many bytes.

## Coded sizes vs baselines

Mean bytes per message, from real encoders. Every Laconic payload was decoded and checked.

| set | UTF-8 | brotli-11 | zstd-19 + 64K dict | unishox2 | smaz | Laconic tiny | Laconic small | Laconic base |
|---|---|---|---|---|---|---|---|---|
| SMS 300 | 66.9 | 57.2 | 55.7 | 43.6 | 46.5 | **29.3** | **27.3** | **26.0** |
| WMT24++ (mean of 56 locales) | 59.9 | 52.9 | 47.2 | 35.4 | 60.6 | **20.6** | **19.2** | **18.2** |

Per-language rows: `bench/results/{tiny,small,base}.txt`.

## Determinism

- `cargo test -p laconic-core` passes, including the golden payloads and logit digests in
  `crates/laconic-core/tests/golden.txt`, on x86_64, aarch64 (qemu), big-endian s390x
  (qemu) and wasm32-wasip1 (Node).
- The `no_std` core builds for thumbv7em-none-eabihf (Cortex-M4F).
- With the shipped tiny model, the browser WASM build reproduces the native logit digest
  for 300/300 SMS messages. Every message round-trips through the SMS armour.
- `scripts/model-determinism.sh {tiny,small}` checks the *trained* models. The golden
  payloads and full-logit digests are byte-identical across x86-64 (AVX2), aarch64,
  big-endian s390x and the website's WASM build, and match `web/data/golden-*.json`,
  which every visitor's browser re-checks. Both models PASS.

## Cost

| pod | GPU | outcome | approx. cost |
|---|---|---|---|
| 2 × RTX 4090 | $0.34/h | failed `cuInit` (host fault), terminated within minutes | < $0.03 |
| RTX 3090 | $0.22/h | corpus build + tiny, small, base (66 min) | ≈ $0.24 |

Total account spend for everything above: **$0.26** (balance $4.90 → $4.64).
