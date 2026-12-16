"""Training data: short human messages in many languages, permissively licensed.

Sources (all fetched from the Hugging Face Hub):

* MASSIVE (CC-BY-4.0): 51 languages of short spoken requests. **train split only**.
  Its test split is the parallel bits-per-meaning benchmark and is never trained on.
* OpenAssistant oasst1 (Apache-2.0): chat messages in 35 languages, split into lines.
* Aya dataset (Apache-2.0): human-written prompts and answers in 65 languages,
  including many low-resource ones (Swahili, Amharic, Yoruba, Hausa, ...).

The UCI SMS corpus is **evaluation only**: out of domain, never trained on.

Messages are stored as one concatenated uint8 array plus offsets and a language id,
so a sampler can rebalance languages and bucket by length without padding waste.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass

import numpy as np

MASSIVE_LANGS = (
    "af,am,ar,az,bn,cy,da,de,el,en,es,fa,fi,fr,he,hi,hu,hy,id,is,it,ja,jv,ka,km,kn,ko,lv,ml,"
    "mn,ms,my,nb,nl,pl,pt,ro,ru,sl,sq,sv,sw,ta,te,th,tl,tr,ur,vi,zh-CN,zh-TW"
).split(",")


def split_long(text: str, max_bytes: int) -> list[str]:
    """Split into lines, and lines longer than ``max_bytes`` at spaces."""
    out = []
    for line in text.replace("\r", "").split("\n"):
        line = line.strip()
        while len(line.encode()) > max_bytes:
            # find a cut that keeps the UTF-8 prefix under the limit
            cut = len(line.encode()[:max_bytes].decode("utf-8", "ignore"))
            sp = line.rfind(" ", 0, cut)
            cut = sp if sp > cut // 3 else cut
            out.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            out.append(line)
    return [x for x in out if x]


def _log(*a):
    print("[data]", *a, file=sys.stderr, flush=True)


def load_sources(max_bytes: int, sources: tuple[str, ...] = ("massive", "oasst1", "aya")) -> list[tuple[str, str]]:
    """Return ``(lang, text)`` pairs from every available source."""
    from datasets import load_dataset

    pairs: list[tuple[str, str]] = []
    if "massive" in sources:
        for lg in MASSIVE_LANGS:
            try:
                ds = load_dataset("mteb/amazon_massive_intent", lg, split="train")
                pairs += [(lg.split("-")[0], r["text"]) for r in ds]
            except Exception as e:  # noqa: BLE001
                _log("skip massive", lg, e)
        _log("massive", len(pairs))
    if "oasst1" in sources:
        n0 = len(pairs)
        try:
            ds = load_dataset("OpenAssistant/oasst1", split="train")
            for r in ds:
                lg = r["lang"].split("-")[0]
                pairs += [(lg, t) for t in split_long(r["text"], max_bytes)]
        except Exception as e:  # noqa: BLE001
            _log("skip oasst1", e)
        _log("oasst1", len(pairs) - n0)
    if "aya" in sources:
        n0 = len(pairs)
        for name in ("CohereLabs/aya_dataset", "CohereForAI/aya_dataset"):
            try:
                ds = load_dataset(name, split="train")
                for r in ds:
                    lg = (r.get("language_code") or r.get("language") or "xx")[:3]
                    for field in ("inputs", "targets"):
                        pairs += [(lg, t) for t in split_long(r[field], max_bytes)]
                break
            except Exception as e:  # noqa: BLE001
                _log("skip", name, e)
        _log("aya", len(pairs) - n0)
    return pairs


@dataclass
class Corpus:
    data: np.ndarray  # uint8 concatenated messages
    offsets: np.ndarray  # int64, len n+1
    lang: np.ndarray  # int16 language ids
    langs: list[str]

    def __len__(self):
        return len(self.offsets) - 1

    def message(self, i: int) -> bytes:
        return self.data[self.offsets[i] : self.offsets[i + 1]].tobytes()

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def save(self, path: str):
        np.savez(path, data=self.data, offsets=self.offsets, lang=self.lang, langs=np.array(self.langs))

    @staticmethod
    def load(path: str) -> "Corpus":
        z = np.load(path)
        return Corpus(z["data"], z["offsets"], z["lang"], [str(x) for x in z["langs"]])


def build_corpus(pairs: list[tuple[str, str]], max_bytes: int, dedup: bool = True) -> Corpus:
    seen = set()
    langs: dict[str, int] = {}
    chunks, offs, lid = [], [0], []
    for lg, t in pairs:
        b = t.encode("utf-8")
        if not b or len(b) > max_bytes:
            continue
        if dedup:
            h = hash(b)
            if h in seen:
                continue
            seen.add(h)
        chunks.append(b)
        offs.append(offs[-1] + len(b))
        lid.append(langs.setdefault(lg, len(langs)))
    data = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    return Corpus(data, np.array(offs, dtype=np.int64), np.array(lid, dtype=np.int16), list(langs))


class BucketSampler:
    """Language-balanced, length-bucketed batches with almost no padding.

    Messages are drawn with probability proportional to ``n_lang**(alpha-1)`` so
    a language with n messages gets total mass ``n**alpha`` (alpha=1 is natural
    frequency, alpha=0 is uniform over languages). Each draw of ``pool`` messages
    is sorted by length and cut into batches holding about ``tokens`` bytes each.
    """

    def __init__(self, corpus: Corpus, tokens: int, alpha: float = 0.3, pool: int = 1 << 16, seed: int = 0):
        self.c = corpus
        self.tokens = tokens
        self.pool = pool
        self.rng = np.random.default_rng(seed)
        counts = np.bincount(corpus.lang, minlength=len(corpus.langs)).astype(np.float64)
        w = counts[corpus.lang] ** (alpha - 1.0)
        self.p = w / w.sum()
        self.lens = corpus.lengths() + 2  # BOS + EOS

    def __iter__(self):
        while True:
            idx = self.rng.choice(len(self.p), size=self.pool, p=self.p)
            idx = idx[np.argsort(self.lens[idx], kind="stable")]
            batches, cur, cur_max = [], [], 0
            for i in idx:
                L = int(self.lens[i])
                if cur and max(cur_max, L) * (len(cur) + 1) > self.tokens:
                    batches.append(cur)
                    cur, cur_max = [], 0
                cur.append(int(i))
                cur_max = max(cur_max, L)
            if cur:
                batches.append(cur)
            random.Random(int(self.rng.integers(1 << 31))).shuffle(batches)
            yield from batches


def make_batch(corpus: Corpus, ids: list[int], bos: int, eos: int, pad: int):
    import torch

    msgs = [corpus.message(i) for i in ids]
    T = max(len(m) for m in msgs) + 2
    x = torch.full((len(msgs), T), pad, dtype=torch.long)
    for r, m in enumerate(msgs):
        x[r, 0] = bos
        if m:
            x[r, 1 : 1 + len(m)] = torch.frombuffer(bytearray(m), dtype=torch.uint8).long()
        x[r, 1 + len(m)] = eos
    return x


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build the Laconic training corpus")
    ap.add_argument("--out", default="corpus.npz")
    ap.add_argument("--max-bytes", type=int, default=126)
    ap.add_argument("--sources", default="massive,oasst1,aya")
    a = ap.parse_args()
    pairs = load_sources(a.max_bytes, tuple(a.sources.split(",")))
    c = build_corpus(pairs, a.max_bytes)
    c.save(a.out)
    counts = np.bincount(c.lang, minlength=len(c.langs))
    top = sorted(zip(c.langs, counts), key=lambda x: -x[1])
    _log(f"{len(c):,} messages, {len(c.data):,} bytes, {len(c.langs)} languages")
    _log("top:", top[:15])
    _log("bottom:", top[-15:])
