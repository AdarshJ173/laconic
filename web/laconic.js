// Laconic in the browser: a thin wrapper over the dependency-free wasm ABI.
// Works in browsers and in Node (pass the wasm bytes instead of a URL).

const ERR = {
  [-1]: "no model loaded",
  [-2]: "not a Laconic model file",
  [-3]: "message is longer than the model's context",
  [-4]: "corrupt or truncated payload",
  [-5]: "payload was made with a different model",
};

export async function createLaconic(source) {
  const bytes = source instanceof Uint8Array || source instanceof ArrayBuffer
    ? source
    : await (await fetch(source)).arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const x = instance.exports;
  const enc = new TextEncoder();
  const dec = new TextDecoder();

  // copy input in, run, copy the result out, free the input
  function call(fn, input, ...args) {
    const n = input.length;
    const p = x.lc_alloc(n);
    new Uint8Array(x.memory.buffer, p, n).set(input);
    const r = fn(p, n, ...args);
    x.lc_free(p, n);
    if (r < 0) throw new Error(ERR[r] || `error ${r}`);
    const out = new Uint8Array(x.memory.buffer, x.lc_out_ptr(), x.lc_out_len()).slice();
    return [r, out];
  }
  const u32s = (b) => new Uint32Array(b.buffer, b.byteOffset, b.byteLength >> 2);

  return {
    /** Load a .lcm model; returns its description. */
    load(model) {
      const [, out] = call(x.lc_load, new Uint8Array(model));
      return JSON.parse(dec.decode(out));
    },
    /** Compress text. framed: 1-byte header and raw fallback (never > text+1). */
    encode(text, framed = true) {
      return call(x.lc_encode, enc.encode(text), framed ? 1 : 0)[1];
    },
    decode(payload, framed = true) {
      return dec.decode(call(x.lc_decode, payload, framed ? 1 : 0)[1]);
    },
    /** Bits each UTF-8 byte of text costs, then the end marker. */
    analyze(text) {
      const tot = x.lc_total();
      return Array.from(u32s(call(x.lc_analyze, enc.encode(text))[1]), (f) => Math.log2(tot / f));
    },
    /** Top-k next symbols: [{sym, p}], sym 256 = end of message. */
    predict(text, k = 8) {
      const tot = x.lc_total();
      const v = u32s(call(x.lc_predict, enc.encode(text), k)[1]);
      const r = [];
      for (let i = 0; i < v.length; i += 2) r.push({ sym: v[i], p: v[i + 1] / tot });
      return r;
    },
    digest(text) {
      return dec.decode(call(x.lc_digest, enc.encode(text))[1]);
    },
    armor(payload) {
      return dec.decode(call(x.lc_armor, payload)[1]);
    },
    dearmor(text) {
      return call(x.lc_dearmor, enc.encode(text))[1];
    },
  };
}
