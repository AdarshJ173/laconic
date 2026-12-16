#!/usr/bin/env python3
"""Real coded sizes for short messages: Laconic versus every practical baseline.

Every number is the length of an actual decodable payload, not an estimate,
except the "ideal" rows which are model log-loss for reference.

    python bench/baselines.py --model model.lcm --sets sms300.json wmt_social200.json \
        --dict-corpus corpus.npz --out results.json

Baselines
* utf8: the raw text.
* sms_segments: how many SMS a phone needs (GSM-7 160/153, else UCS-2 70/67).
* unishox2: the compressor Meshtastic uses for text messages.
* smaz: classic short-string compressor (English-tuned).
* brotli: quality 11, uses its built-in web dictionary.
* zstd_dict: zstd level 19, magicless frames, no checksum, with a 64 KiB
  dictionary trained on the same corpus Laconic trained on (the strongest
  classical per-message baseline).
* laconic: framed payload from the Rust CLI (1 header byte included), verified
  to round-trip byte-exactly.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import subprocess
import sys
import tempfile

GSM7 = set(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà"
)
GSM7_EXT = set("^{}\\[~]|€\f")


def sms_segments(t: str) -> int:
    if all(c in GSM7 or c in GSM7_EXT for c in t):
        n = sum(2 if c in GSM7_EXT else 1 for c in t)
        return 1 if n <= 160 else math.ceil(n / 153)
    n = sum(2 if ord(c) > 0xFFFF else 1 for c in t)  # UTF-16 code units
    return 1 if n <= 70 else math.ceil(n / 67)


def load_sets(paths):
    out = {}
    for p in paths:
        obj = json.load(open(p, encoding="utf-8"))
        stem = p.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if isinstance(obj, list):
            out[stem] = obj
        else:
            out.update({f"{stem}/{k}": v for k, v in obj.items()})
    return out


def train_zstd_dict(corpus_path: str, size: int = 65536, n: int = 200_000):
    import numpy as np
    import zstandard as zstd

    sys.path.insert(0, __file__.rsplit("/bench/", 1)[0] + "/train")
    from laconic_train.data import Corpus

    c = Corpus.load(corpus_path)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(c), size=min(n, len(c)), replace=False)
    return zstd.train_dictionary(size, [c.message(int(i)) for i in idx], level=19)


def laconic_sizes(cli: str, model: str, msgs: list[str]) -> tuple[list[int], list[int]]:
    """Framed and bare payload sizes from the Rust codec (round-trip checked)."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(msgs, f, ensure_ascii=False)
    r = subprocess.run([cli, "sizes", "-m", model, f.name], capture_output=True, text=True, check=True)
    rows = [l.split() for l in r.stdout.strip().splitlines()]
    return [int(a) for a, _ in rows], [int(b) for _, b in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cli", default="target/release/laconic")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--dict-corpus")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import brotli
    import zstandard as zstd

    try:
        import unishox2
    except ImportError:
        unishox2 = None
    try:
        import smaz
    except ImportError:
        smaz = None

    zc = None
    if a.dict_corpus:
        d = train_zstd_dict(a.dict_corpus)
        params = zstd.ZstdCompressionParameters.from_level(
            19, format=zstd.FORMAT_ZSTD1_MAGICLESS, write_checksum=0, write_content_size=0, write_dict_id=0)
        zc = zstd.ZstdCompressor(dict_data=d, compression_params=params)
        dz = zstd.ZstdDecompressor(dict_data=d, format=zstd.FORMAT_ZSTD1_MAGICLESS)
        probe = "zstd dictionary round trip check"
        assert dz.decompress(zc.compress(probe.encode()), max_output_size=1 << 16).decode() == probe

    sets = {k: [m for m in v if m] for k, v in load_sets(a.sets).items()}
    # the Rust codec is single-threaded: run one subprocess per set, all cores busy
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        coded = dict(zip(sets, ex.map(lambda m: laconic_sizes(a.cli, a.model, m), sets.values())))
    results = {}
    for name, msgs in sets.items():
        framed, bare = coded[name]
        row = {
            "n": len(msgs),
            "chars": sum(len(m) for m in msgs) / len(msgs),
            "utf8": sum(len(m.encode()) for m in msgs) / len(msgs),
            "sms_segments": sum(sms_segments(m) for m in msgs) / len(msgs),
            "brotli": sum(len(brotli.compress(m.encode(), quality=11)) for m in msgs) / len(msgs),
            "laconic": sum(framed) / len(msgs),
            "laconic_bare": sum(bare) / len(msgs),
            "laconic_sms_segments": None,
        }
        if zc:
            row["zstd_dict"] = sum(len(zc.compress(m.encode())) for m in msgs) / len(msgs)
        if unishox2:
            row["unishox2"] = sum(len(unishox2.compress(m)[0]) for m in msgs) / len(msgs)
        if smaz:
            row["smaz"] = sum(len(smaz.compress(m)) for m in msgs) / len(msgs)
        results[name] = row
        print(f"{name:22s} utf8 {row['utf8']:6.1f}  brotli {row['brotli']:6.1f}  "
              f"zstd+dict {row.get('zstd_dict', float('nan')):6.1f}  unishox2 {row.get('unishox2', float('nan')):6.1f}  "
              f"laconic {row['laconic']:6.1f}", flush=True)
    json.dump({"model": a.model, "sets": results}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
