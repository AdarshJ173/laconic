#!/usr/bin/env bash
# Ship a trained model to the website: verify, benchmark, package.
#   scripts/ship-model.sh <id> <model.lcm> [work-dir]
# Writes web/models/<id>.json, bench/results/<id>.json, web/data/{bench,golden-<id>}.json.
set -euo pipefail
id=$1; lcm=$2; work=${3:-/home/user/work}
py=${PY:-/home/user/research/.venv/bin/python}
cli=target/release/laconic

cargo build -q --release -p laconic-cli
$cli info -m "$lcm"
# `laconic sizes` (inside baselines.py) decodes every payload and fails on any mismatch

$py - "$lcm" "web/models/$id.json" <<'EOF'
import base64, json, sys
b = open(sys.argv[1], "rb").read()
json.dump({"format": "LCN1", "lcm_base64": base64.b64encode(b).decode()}, open(sys.argv[2], "w"))
print(f"{sys.argv[2]}: {len(b)} bytes")
EOF

$py bench/baselines.py --model "$lcm" --sets "$work/sms300.json" "$work/wmt_social200.json" \
  --dict-corpus "$work/corpus.npz" --out "bench/results/$id.json" | tee "bench/results/$id.txt"
$py bench/make_web_data.py --bench "bench/results/$id.json" --model "$id=$lcm"
