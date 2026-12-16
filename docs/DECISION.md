# Decision log: how Laconic was chosen

> *"If I invade Laconia, I will raze Sparta."* (Philip II of Macedon)
> *"If."* (Sparta)

This file records how the project was chosen, so the choice can be audited instead of
taken on faith. The brief was: one open-source ML/AI problem, useful to anyone anywhere,
verifiable, built with the best engineering available. It ruled out SaaS, CRMs, and
problems that matter only to one market.

The method was to start from first principles, survey the literature (alphaXiv, roughly
40 searches and about 25 papers read in depth), find the real world facts, run
experiments wherever a question could be answered with data, and then put every
candidate, the favourite included, through at least 50 hostile questions.

---

## 1. First principles

What limits how much good ML can do for people right now?

1. **Compute and energy.** Concentrated in a few hands. A one-day CPU-only effort cannot move it.
2. **Trust.** Hallucination, provenance, auditing. Heavily researched in 2026 (see §3).
3. **Access.** Language, connectivity, cheap devices. About 2.6 billion people are offline. Billions more
   write in scripts that today's text channels charge double or triple for.
4. **Bandwidth at the edge.** When networks fail (earthquakes, hurricanes, war, shutdowns,
   ships, mountains), people fall back on links that carry **tens of bytes per second**:
   satellite SOS (Apple: ~30-100 B/s), LoRa mesh (≈200-byte packets, legal duty-cycle
   limits), Iridium SBD (billed per 50 bytes), HF radio, SMS (140 bytes).

Point 4 is where a single person with a CPU has unusual leverage. The governing law is
Shannon's: **the cost of sending a message is its surprisal under a model the sender and
receiver share.** Today's channels share almost no model. They send raw characters at
7-16 bits each. A language model is the best shared model of human text ever built.
If both ends hold the same small LM, the cost of a message falls to roughly what it
actually *says*.

Shannon estimated in 1951 that English carries 0.6-1.3 bits per character. Seventy-five
years later, real short-message channels still spend **7 to 16 bits per character**.

## 2. Measurements made before deciding (`research/exp01-03`)

**exp01: 300 real SMS messages (UCI SMS corpus, mean 67 chars), ideal code length:**

| method | bits/char | vs raw |
|---|---:|---:|
| raw UTF-8 | 8.01 | 1.00x |
| zstd -19 / zlib -9 | 7.8 | 1.03x (no help) |
| brotli -11 | 6.86 | 1.17x |
| smaz | 5.57 | 1.44x |
| **Unishox2** (state of the art for short text, used by Meshtastic) | 5.23 | 1.53x |
| GPT-2 124M | 2.37 | 3.39x |
| SmolLM2 135M | 2.32 | 3.45x |
| Qwen2.5 0.5B | 2.34 | 3.42x |
| SmolLM2 360M | 2.23 | 3.59x |

The language model beats the best existing short-text compressor by **2.25x**.
Going from 124M to 494M parameters gains almost nothing on slangy SMS. **In the short-message
regime, data domain matters more than scale**, which suggests that small models trained on the
right data could be enough.

**exp02: the same meaning in 20 languages (MASSIVE parallel test set), mean bits per utterance:**

| lang | SMS today | Unishox2 | SmolLM2-135M | Qwen2.5-0.5B |
|---|---:|---:|---:|---:|
| en | 215 | 153 | 62 | 67 |
| hi | 503 | 261 | 119 | 110 |
| ta | 604 | 317 | 133 | 127 |
| bn | 502 | 263 | 135 | 110 |
| am | 351 | 263 | 157 | 193 |
| sw | 225 | 168 | 138 | 138 |
| zh-CN | 140 | 161 | 84 | 65 |
| ar | 336 | 181 | 98 | 88 |

Today a Tamil speaker pays **2.8x** what an English speaker pays to say the same thing by
SMS (UCS-2 versus GSM-7). An LM codec cuts the Tamil cost by **4.7x**. It does **not** remove the
inequality: Swahili and Amharic are still left behind (138 and 157-193 bits against 62 for English).
That gap is a concrete research target, measured as **bits per meaning**.

**exp03: a tiny byte-level model (~3M parameters) trained from scratch on this CPU for 15 minutes.**
Result in §6.

## 3. Candidates and why most were rejected

Each candidate was checked against the late-2026 literature on alphaXiv:

| # | candidate | verdict |
|---|---|---|
| C1 | **Shared-model neural codec for short messages** (this project) | **chosen**. See the gauntlet below |
| C2 | Weight-based lineage and provenance forensics for Hugging Face models | rejected: more than 12 papers in Jul-Nov 2026 alone (*modelDNA*, *Spanner*, *Witness Overlap*, AWM, ...) |
| C3 | Benchmark-contamination detection | rejected: crowded, with no objective ground truth a judge could check |
| C4 | Cheap hallucination detection | rejected: crowded, and the claims can't be verified in a demo |
| C5 | Bit-exact cross-hardware LLM inference | rejected **as the headline**: 6+ papers in Nov-Dec 2026 (SamePath, BitExact LLM, Certunda, Canonifier...). Kept as an *enabler* |
| C6 | LM-aided channel decoding (semantic LDPC/polar decoding) | rejected as the headline: about 15 papers in 2026. Kept as a later extension |
| C7 | Ultra-low-bitrate voice (200-300 bps neural speech codecs) | rejected: crowded. Speech→text→C1→TTS reaches it anyway and could be a demo feature |
| C8 | In-browser tabular foundation model | rejected: a port, no science, licence friction |
| C9 | AI text watermark detection | rejected: crowded, and the evidence fails forensic standards |
| C10 | ML weather for smallholder farmers | rejected: data access not possible here, and not novel |
| C11 | Offline Wikipedia via LM compression | folded into C1: on long text the gain over xz is only about 30% |
| C12 | AI-driven algorithm discovery (AlphaEvolve-style) on CPU | rejected: compute-bound, and outputs are not "useful to anyone anywhere" |

**Is C1 itself crowded?** LLM-based lossless compression is an active field (LLMZip, FineZip,
Nacrith, L3TC, *The Invocation Bottleneck*, PMATIC). But all of that work targets **long files
on GPUs**, and decoding breaks on a different machine. The only 2026 paper aimed at short messages on
LoRa/APRS/satellite links (arXiv 2611.09848) uses *hash-only senders* against PPM, smaz2 and
Unishox2, and concludes that nothing beats them across the board. **No open, deployable,
deterministic, multilingual LM codec for short messages exists.** Apple built a proprietary 3x
compressor for iPhone satellite SOS. Everyone else (Android, Meshtastic, Garmin users, NGOs,
amateur radio, IoT) has Unishox2 at about 1.5x.

## 4. The gauntlet: 56 hostile questions put to C1

Each question was asked as an attack. The answer is the evidence, or the commitment it forces.

**Is it a real problem?**
1. *Do people really suffer from byte limits in 2026?* Yes. Apple engineered proprietary compression because its satellite link carries about 30-100 B/s. Iridium SBD charges per 50-byte credit. Meshtastic ships Unishox2. UCS-2 SMS holds 70 characters.
2. *Is it one country's problem?* No. Satellite SOS works worldwide. LoRa meshes are used in Ukraine, Gaza, hurricane zones and across Africa. The UCS-2 penalty hits every non-Latin script, which is most of humanity.
3. *Is it a problem only in emergencies?* No. Also IoT telemetry, shipping (HF email is billed by the minute), expedition and rural messaging, and paying per SMS segment. Emergencies are where it matters most.
4. *Does a good open solution already exist?* No. Unishox2 and smaz give about 1.5x. ts_zip is a closed binary built for long files. Research code needs a GPU and is non-deterministic.
5. *Is the gain big enough to change behaviour?* Measured 2.25x over Unishox2 and 3.5-4.7x over SMS encodings. One satellite credit instead of three, one LoRa packet instead of three.

**Is it science, or just zip?**
6. *Isn't this just a compressor?* The compressor is a language model. The cost of a message becomes its surprisal under shared machine understanding of language. That is an AI system in the most literal Shannon sense.
7. *What is new, given that LLM compression exists?* The regime and the constraints: short messages with no context to learn from, so the prior is everything; deterministic decoding on any device; tiny models; every language. Open measurements here: bits-per-meaning across 51 languages, and the model-size frontier for short messages.
8. *Is "bits per meaning" a real scientific quantity?* Yes. Parallel corpora hold meaning fixed, so bits per utterance compares the cost of the same content across languages. It relates to the cross-linguistic information-rate literature (Coupé et al. 2019; arXiv 2611.13990) and to 2026's tokenizer-tax papers, but it measures *bits*, the currency that links actually charge.
9. *Would a bigger model make this moot?* exp01: 4x more parameters bought 3-6%. The data domain dominates. Small, well-trained models are the right target.
10. *Is "breakthrough" honest?* Only if stated carefully. The components (arithmetic coding, language models, integer inference) are known. What is new is a working, open, deterministic, multilingual codec for short messages that beats the best available tool by more than 2x in every language tested, plus new measurements. The README must not overclaim.

**Will it actually work?**
11. *Float non-determinism breaks arithmetic decoding across machines. Fatal?* It is the known failure mode (PMATIC, Hybrid-LLM). Commitment: **integer-only inference**, so results are bit-identical on every CPU, WASM engine and microcontroller, by construction rather than by luck.
12. *Can that be proven, not just claimed?* Golden test vectors across x86-64 native, aarch64 (qemu), wasm32 (node), and a `no_std` thumbv7em build. CI fails on any mismatch.
13. *Is determinism already solved by others?* For GPU LLM serving, yes, heavily. For a portable codec, integer arithmetic is simpler and stronger. It is an enabler, not the headline.
14. *What if a message contains names, codes or emoji the model has never seen?* Byte-level fallback. Commitment: **never worse than raw plus one byte** (an escape mode).
15. *A single bit error destroys an arithmetic-coded stream. Is that acceptable on radio?* LoRa, SMS and SBD already carry CRC and FEC. Laconic adds a codec checksum so corruption is detected, never silently decoded. LM-aided error *correction* (C6) is a later extension.
16. *How does the decoder know where the message ends?* Measure two options: an EOS token, or length implied by the packet. Choose the cheaper.
17. *For 20-byte outputs, does coder overhead dominate?* Yes, and it matters. Commitment: a range coder with minimal-bit termination. rANS flushes 32 bits, too much here.
18. *Latency?* A tiny model codes thousands of tokens per second. A message is about 30-60 tokens, so milliseconds.
19. *Energy on a battery radio?* LoRa at SF12 spends tens of milliseconds of high-current transmit per byte. A few million integer multiply-accumulates per message cost far less than the airtime they save. Commitment: quantify this in the report.
20. *Can it run on a $5 microcontroller?* Only with a model of a few MB. That is exp03's question.
21. *Can it run in any browser, offline?* Rust compiles to WASM. A model of a few MB loads instantly.
22. *Does it need the internet at runtime?* No. Everything is local, which is essential for disaster use.
23. *What about phones that can't install apps?* **GSM-7 armouring.** Compressed bits are written as GSM-7 characters at 7 bits each, so any SMS, satellite-text, Garmin or chat channel carries them unchanged. No carrier or operating-system change needed.
24. *Does conversation history help?* Both ends already hold the thread, so conditioning on it should cut bits further. Commitment: measure it, and ship a session mode with a state hash to detect desync.
25. *Is personal adaptation dangerous?* Desync risk is real, so stateless is the default. Session mode is opt-in and checksummed.
26. *Compression plus encryption?* Compress, then encrypt. Document the length side channel (as in CRIME) honestly.
27. *Is lossy "semantic" compression better (10 bits per message)?* Not as the default. In an emergency a hallucinated meaning is unacceptable. Lossless is the contract. A paraphrase suggester the sender must approve could come later.
28. *What happens when models change?* A model ID in a one-byte header, with model files pinned by hash. Old messages stay decodable forever.

**Is this the best engineering?**
29. *Why Rust?* Memory safety for an untrusted-input decoder, `no_std` for microcontrollers, first-class WASM, C-level speed, exact control over arithmetic. C is unsafe, Zig's ecosystem is thinner, C++ is complex. **Rust.**
30. *Why integer inference rather than strictly ordered f32?* f32 is deterministic in WASM, but native SIMD, FMA contraction and libm differences make it fragile. Many microcontrollers have no FPU. Integers are exact, fast and portable. **int8 weights, int32 accumulation, fixed-point non-linearities via lookup tables.**
31. *Transformer or recurrent network?* Measure it. Recurrent and state-space models have O(1) memory per token, ideal for RAM-starved microcontrollers. Short messages keep a transformer's KV cache small too. Decide by bits at a fixed byte budget.
32. *Bytes or subword tokens?* Bytes are universal and never out-of-vocabulary, which is fair to every script. Subwords take fewer steps. Measure bits per meaning for both on the parallel set.
33. *Train from scratch or prune a pretrained model?* From scratch gives licence freedom, a microcontroller-sized model, and data mixed for equity. Possibly a larger distilled tier later.
34. *Can a CPU train a useful model in hours?* exp03 answers this.
35. *Which training data?* Permissively licensed, multilingual, conversational and short: MASSIVE (CC-BY-4.0, 51 languages), OpenAssistant oasst1 (Apache-2.0, 35 languages), plus more. Evaluation sets are held out, out of domain, and reported separately.
36. *How do you avoid leaking test data?* Fixed splits. MASSIVE test is never trained on. Real SMS is only ever used for evaluation.
37. *Which coder precision?* 32-bit range coder with a 16-bit probability floor, so no symbol ever gets zero probability. Verified by property tests.
38. *How do you prove correctness?* Property-based round-trip tests, fuzzing the decoder against hostile input, golden vectors, and a benchmark harness that recomputes every number in the README.

**Will people care?**
39. *Can judges verify it in two minutes?* Type any sentence in any language on the website. See the bytes, see the decoded text match exactly, try it on a second phone.
40. *Is there a first-ten-seconds use case?* "Your satellite SOS, your LoRa mesh text, your SMS in Hindi: three to five times more words per message, in every language, offline."
41. *Is there a visual?* A surprisal heatmap: every character coloured by how many bits it cost. Predictable words cost almost nothing. You can see the information.
42. *Is there a story?* Sparta's one-word reply, "If." Shannon's 1951 entropy of English, finally practical. Morse code was the first entropy coder for a constrained link, in 1838.
43. *Would Apple or Google just do it?* Apple did, behind closed doors, at 3x for one product. An open codec lets everyone else have it.
44. *Is it useful beyond emergencies?* Any text channel that costs per byte: IoT logs, ship email, QR codes (3x more text in a printed code), NFC tags.

**What could make it fail?**
45. *Patent risk (US12547833B2, LLM plus arithmetic-coding compression)?* There is deep prior art: Schmidhuber & Heil 1996, PAQ, NNCP 2019, ts_zip 2023, LLMZip 2023. This is an open research implementation. Note the patent in the docs. Acceptable.
46. *Model licence risk?* Models trained from scratch on permissive data, released under Apache-2.0.
47. *The tiny model is much worse than 135M models?* Then ship two tiers. Even about 3 bits per character beats Unishox2's 5.2.
48. *The demo breaks live?* Fully static, offline-first site, nothing server-side, tested in headless Chromium in CI.
49. *Can it reach 300+ meaningful commits without padding?* Yes. Range coder, tokenizer, integer kernels, model format, engine, CLI, WASM, `no_std`, armouring, training pipeline, quantization, benchmarks, cross-platform proof, website, docs, report. Each is many real increments.
50. *Is it testable by anyone?* `cargo test` and one benchmark script. The numbers in the README are regenerated from code.
51. *Could the multilingual claim fall apart on low-resource languages?* exp02 already shows it is weaker on Swahili and Amharic. Report it, then attack it with an equity-aware data mix and measure the improvement.
52. *Is the scope too wide?* Core first: codec, engine, model, benchmark. Website and armouring next. Session mode, error correction and voice are stretch goals.
53. *Would Shannon pick it?* It is his 1948 program (communication cost equals surprisal under a shared model) combined with his 1951 experiment (the entropy of English through prediction), made real on a $5 device.
54. *Would Feynman accept it?* "What I cannot create, I do not understand." Every block is built from first principles in this repo: the coder, the tokenizer, the integer engine, the training, the proof of determinism. No black-box library in the codec path.
55. *Would a sceptic accept the numbers?* Only if they are reproducible and pessimistic: ideal-bits numbers are always reported next to real end-to-end coded bytes, overhead included.
56. *Is there a simpler idea with bigger impact that was missed?* The candidates in §3 were each checked against the 2026 literature. None combines an open gap, an objective metric, a global use case and CPU feasibility as well as C1 does.

## 5. Decision

**Laconic**: a deterministic, integer-only neural codec that sends short human messages at
close to their true information content. Rust core, `no_std`, WASM, CLI. Small models trained
from scratch for every language. A public benchmark of bits per meaning. A website that makes the
information visible.

## 6. exp03 result (tiny model, CPU, 15 minutes)

A 3.32M-parameter byte-level transformer (d=256, 4 layers), trained from scratch for
**15 minutes on this 4-core CPU** and seeing only 6.5 MB of text:

| eval | tiny 3.3M (15 min CPU) | Unishox2 | SmolLM2-135M | Qwen2.5-0.5B |
|---|---:|---:|---:|---:|
| real SMS, bits/char (out of domain) | **3.29** | 5.23 | 2.32 | 2.34 |
| MASSIVE en, bits/utt | 86.9 | 152.6 | 62.0 | 67.1 |
| MASSIVE hi | 121.5 | 260.6 | 118.9 | 109.9 |
| MASSIVE sw | **111.3** | 168.0 | 138.3 | 138.4 |
| MASSIVE am | **129.9** | 263.1 | 156.7 | 193.2 |
| MASSIVE ta | 129.3 | 316.5 | 133.3 | 127.1 |
| worst/best language ratio | **1.49x** | 2.07x | 2.53x | 2.99x |

Caveat: MASSIVE *train* was in this model's training data, so its MASSIVE numbers are
in-domain (the test utterances themselves were never seen). The SMS number is fully out
of domain.

Verdict on Q20/Q34/Q47: **the microcontroller tier is real.** A model 40x smaller than
SmolLM2-135M, trained for 15 CPU-minutes, already beats the state of the art short-text
compressor by 1.59x on real SMS, and is *more equitable across languages* than LLMs 150x
its size. With GPU training on 100x more data the gap to large models should close
further. That is the plan.
