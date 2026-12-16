/* Compress a message into SMS-safe text and back, from C.
 *
 *   cargo build --release -p laconic-wasm
 *   cc -O2 -Iinclude examples/c/laconic_sms.c -Ltarget/release -llaconic_wasm -o laconic_sms
 *   LD_LIBRARY_PATH=target/release ./laconic_sms model.lcm "Meet at the north ridge at 6"
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "laconic.h"

static uint8_t *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    uint8_t *b = malloc(n > 0 ? (size_t)n : 1);
    *len = fread(b, 1, (size_t)n, f);
    fclose(f);
    return b;
}

/* copy the last result out, since the next call replaces it */
static uint8_t *take(size_t *len) {
    *len = lc_out_len();
    uint8_t *b = malloc(*len + 1);
    memcpy(b, lc_out_ptr(), *len);
    b[*len] = 0;
    return b;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s model.lcm \"message\"\n", argv[0]); return 2; }
    size_t mlen;
    uint8_t *model = slurp(argv[1], &mlen);
    if (!model || lc_load(model, mlen) < 0) { fprintf(stderr, "cannot load model\n"); return 1; }
    free(model);

    const char *msg = argv[2];
    size_t n = strlen(msg), plen, alen, blen, tlen;
    if (lc_encode((const uint8_t *)msg, n, 1) < 0) { fprintf(stderr, "encode failed\n"); return 1; }
    uint8_t *payload = take(&plen);
    lc_armor(payload, plen);
    uint8_t *sms = take(&alen);
    printf("%s\n", sms);
    fprintf(stderr, "%zu bytes -> %zu-byte payload -> %zu GSM characters\n", n, plen, alen);

    /* the receiving side */
    if (lc_dearmor(sms, alen) < 0) return 1;
    uint8_t *back = take(&blen);
    if (lc_decode(back, blen, 1) < 0) { fprintf(stderr, "decode failed\n"); return 1; }
    uint8_t *text = take(&tlen);
    int ok = tlen == n && memcmp(text, msg, n) == 0;
    fprintf(stderr, "decoded %s\n", ok ? "exactly" : "WRONG");
    free(payload); free(sms); free(back); free(text);
    return ok ? 0 : 1;
}
