/* laconic.h: C API for the Laconic neural text codec.
 *
 * Build:  cargo build --release -p laconic-wasm
 *         -> target/release/liblaconic_wasm.{so,dylib,a}   (also the .wasm for browsers)
 *
 * Every call is synchronous and deterministic: the same model and input give the same
 * bytes on any CPU. State (the loaded model and the last result) is per thread.
 * Results are read with lc_out_ptr()/lc_out_len() and stay valid until the next call
 * on the same thread.
 *
 * Return codes: >= 0 success (usually the result length), < 0 error:
 *   -1 no model loaded   -2 bad model file   -3 text too long
 *   -4 corrupt payload   -5 payload is for a different model
 */
#ifndef LACONIC_H
#define LACONIC_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Load a model from the bytes of a .lcm file (copied; the caller may free them).
 * The result buffer holds a JSON description of the model. */
int32_t lc_load(const uint8_t *lcm, size_t len);

/* Compress UTF-8 text. framed=1 adds the 1-byte header (mode + model tag); a framed
 * result is never longer than len+1. framed=0 gives the bare payload. */
int32_t lc_encode(const uint8_t *text, size_t len, int32_t framed);

/* Decompress a payload produced by lc_encode with the same `framed` flag. */
int32_t lc_decode(const uint8_t *payload, size_t len, int32_t framed);

/* Armour bytes as GSM-safe text (base 84, 127 bytes per 160-character SMS), and back.
 * lc_dearmor ignores whitespace. */
int32_t lc_armor(const uint8_t *bytes, size_t len);
int32_t lc_dearmor(const uint8_t *text, size_t len);

/* Per-byte model frequencies for `text` (u32 each, out of lc_total()): -log2(f/total)
 * is the bit cost of each byte. The last value is the end-of-message cost. */
int32_t lc_analyze(const uint8_t *text, size_t len);
uint32_t lc_total(void);

/* The k most likely next symbols after `text`, as (u32 symbol, u32 freq) pairs.
 * Symbol 256 is end-of-message. */
int32_t lc_predict(const uint8_t *text, size_t len, uint32_t k);

/* Hex FNV-1a-64 digest of every logit on `text`, for cross-platform conformance. */
int32_t lc_digest(const uint8_t *text, size_t len);

/* The last result. */
const uint8_t *lc_out_ptr(void);
size_t lc_out_len(void);

/* Scratch memory, needed only by hosts that cannot pass their own pointers (WebAssembly). */
uint8_t *lc_alloc(size_t len);
void lc_free(uint8_t *ptr, size_t len);

#ifdef __cplusplus
}
#endif
#endif
