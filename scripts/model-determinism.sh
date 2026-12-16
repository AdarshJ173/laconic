#!/usr/bin/env bash
# Prove a *trained* model gives the same logits and payloads on every architecture:
# x86_64 (native), aarch64 and big-endian s390x (qemu-user), and the website's WASM build.
#   scripts/model-determinism.sh tiny        # uses web/models/tiny.json + web/data/golden-tiny.json
set -euo pipefail
cd "$(dirname "$0")/.."
id=${1:-tiny}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
node -e "const j=require('./web/models/$id.json');require('fs').writeFileSync('$tmp/m.lcm',Buffer.from(j.lcm_base64,'base64'))"
node -e "const g=require('./web/data/golden-$id.json');console.log(JSON.stringify(g.cases.map(c=>c.text)))" > "$tmp/msgs.json"

cargo build -q --release -p laconic-cli
target/release/laconic golden -m "$tmp/m.lcm" "$tmp/msgs.json" > "$tmp/x86_64.txt"
fail=0
for t in aarch64-unknown-linux-gnu s390x-unknown-linux-gnu; do
  cargo build -q --release -p laconic-cli --target "$t"
  arch=${t%%-*}
  qemu-$arch -L /usr/$arch-linux-gnu "target/$t/release/laconic" golden -m "$tmp/m.lcm" "$tmp/msgs.json" > "$tmp/$arch.txt"
  if cmp -s "$tmp/x86_64.txt" "$tmp/$arch.txt"; then echo "PASS  $arch matches x86_64"; else echo "FAIL  $arch"; fail=1; fi
done
# the digests the website verifies in the browser
node -e "
const g=require('./web/data/golden-$id.json');
const l=require('fs').readFileSync('$tmp/x86_64.txt','utf8').trim().split('\n');
if(l[0]!=='model '+g.model) throw new Error('model id');
g.cases.forEach((c,i)=>{ if(l[i+1].split(' ')[0]!==c.digest) throw new Error('case '+i) });
console.log('PASS  website golden-$id.json matches native ('+g.cases.length+' messages)')" || fail=1
node scripts/wasm-smoke.mjs web/laconic.wasm "$tmp/m.lcm" "$tmp/x86_64.txt" "$tmp/msgs.json" | sed 's/^/      wasm: /'
exit $fail
