#!/usr/bin/env node
// End-to-end check of the browser build: load the wasm and a model in Node,
// round-trip messages through encode/decode and the SMS armour, and compare
// digests with the native CLI's golden output.
//   node scripts/wasm-smoke.mjs target/wasm32-unknown-unknown/release/laconic_wasm.wasm model.lcm [golden.txt messages.json]
import { readFileSync } from "node:fs";
import { createLaconic } from "../web/laconic.js";

const [wasm, model, golden, msgsFile] = process.argv.slice(2);
const lc = await createLaconic(readFileSync(wasm));
const info = lc.load(readFileSync(model));
console.log("model", info.hash, info.params, "params");
const msgs = msgsFile ? JSON.parse(readFileSync(msgsFile, "utf8")) : [
  "Meet at the north ridge at 6, bring water", "Ninaomba msaada, tumekwama mtoni",
  "मैं ठीक हूँ, चिंता मत करो", "我们在山顶，天气很冷，请派人来", "",
];
let raw = 0, coded = 0;
for (const m of msgs) {
  const p = lc.encode(m);
  if (lc.decode(p) !== m) throw new Error("round trip failed: " + m);
  const sms = lc.armor(p);
  if (lc.decode(lc.dearmor(sms)) !== m) throw new Error("armour round trip failed: " + m);
  const bits = lc.analyze(m).reduce((a, b) => a + b, 0);
  raw += new TextEncoder().encode(m).length; coded += p.length;
  if (!msgsFile) console.log(p.length, "B", bits.toFixed(1), "bits", JSON.stringify(sms), "|", m);
}
console.log(`${msgs.length} messages round-trip (incl. SMS armour); ${raw} -> ${coded} bytes`);
if (golden) {
  const lines = readFileSync(golden, "utf8").trim().split("\n");
  const want = lines.slice(1).map((l) => l.split(" ")[0]);
  const got = msgs.map((m) => lc.digest(m));
  const bad = got.filter((g, i) => g !== want[i]).length;
  console.log(bad ? `DIGEST MISMATCH on ${bad} messages` : `all ${got.length} logit digests match the native build`);
  if (bad) process.exit(1);
}
