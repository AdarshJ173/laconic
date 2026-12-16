#!/usr/bin/env bash
# Prove the codec is bit-identical across CPU architectures, endianness and WebAssembly.
#
# Runs the full laconic-core test suite (including tests/golden.rs, whose expected
# bytes and logit digests were produced once on x86_64) on:
#   x86_64 (native), aarch64 and big-endian s390x (qemu-user), wasm32 (Node WASI),
# and builds the no_std core for a Cortex-M4F microcontroller.
#
# Needs: rustup targets below, qemu-user, gcc-aarch64-linux-gnu, gcc-s390x-linux-gnu, node >= 20.
set -euo pipefail
cd "$(dirname "$0")/.."
fail=0
for t in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu s390x-unknown-linux-gnu wasm32-wasip1; do
  if out=$(cargo test -q -p laconic-core --target "$t" 2>&1); then
    echo "PASS  $t  $(echo "$out" | grep -c 'test result: ok') suites"
  else
    echo "FAIL  $t"; echo "$out" | tail -20; fail=1
  fi
done
# same host, baseline SSE2 codegen instead of the default AVX2: SIMD width must not matter
if out=$(RUSTFLAGS="-C target-cpu=x86-64" cargo test -q -p laconic-core --target-dir target/x86-64-v1 2>&1); then
  echo "PASS  x86_64 baseline (SSE2)  $(echo "$out" | grep -c 'test result: ok') suites"
else
  echo "FAIL  x86_64 baseline (SSE2)"; echo "$out" | tail -20; fail=1
fi
if cargo build -q -p laconic-core --no-default-features --release --target thumbv7em-none-eabihf; then
  echo "PASS  thumbv7em-none-eabihf  (no_std build)"
else
  echo "FAIL  thumbv7em-none-eabihf"; fail=1
fi
exit $fail
