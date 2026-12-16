"""Training data: short human messages in many languages, permissively licensed.

Sources (all fetched from the Hugging Face Hub):

* MASSIVE (CC-BY-4.0): 51 languages of short spoken requests. **train split only**.
  Its test split is the parallel bits-per-meaning benchmark and is never trained on.
* OpenAssistant oasst1 (Apache-2.0): chat messages in 35 languages, split into lines.
* Aya dataset (Apache-2.0): human-written prompts and answers in 65 languages,
  including many low-resource ones (Swahili, Amharic, Yoruba, Hausa, ...).
* OpenAssistant oasst2 (Apache-2.0): superset of oasst1.
* WildChat-1M (ODC-BY): real, anonymised user turns typed to a chatbot, 68 languages.
* Cardiff multilingual tweets (CC-BY-4.0 text from TweetEval): informal style, 8 languages.
* FineWeb-2 (ODC-BY), test split only, sentence-split: fills in the long tail of
  ~1,900 languages that have no chat data at all. These "web-tier" languages get a
  fixed share of the sampling mass so they cannot crowd out conversational text.

Evaluation only, never trained on: the UCI SMS corpus (real English texts) and
WMT24++ (55 languages, the same 531 social-media segments in each), both out of
domain. Language codes are normalised to ISO 639-3 so the balancer sees one
language, not "en", "eng" and "English".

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


# ISO 639-1 (and a few macrolanguages) -> the ISO 639-3 code FineWeb-2 uses.
ISO1_TO_3 = dict(x.split(":") for x in (
    "af:afr am:amh ar:arb az:azj be:bel bg:bul bn:ben bs:bos ca:cat cs:ces cy:cym da:dan de:deu "
    "el:ell en:eng eo:epo es:spa et:ekk eu:eus fa:pes fi:fin fil:fil fr:fra ga:gle gl:glg gu:guj "
    "ha:hau he:heb hi:hin hr:hrv hu:hun hy:hye id:ind ig:ibo is:isl it:ita ja:jpn jv:jav ka:kat "
    "kk:kaz km:khm kn:kan ko:kor ku:kmr ky:kir la:lat lo:lao lt:lit lv:lvs mg:plt mk:mkd ml:mal "
    "mn:khk mr:mar ms:zsm mt:mlt my:mya nb:nob ne:npi nl:nld nn:nno no:nob or:ory pa:pan pl:pol "
    "ps:pbt pt:por ro:ron ru:rus si:sin sk:slk sl:slv so:som sq:als sr:srp sv:swe sw:swh ta:tam "
    "te:tel tg:tgk th:tha tl:fil tr:tur uk:ukr ur:urd uz:uzn vi:vie xh:xho yo:yor zh:cmn zu:zul "
    "ckb:ckb ceb:ceb"
).split())
NAME_TO_3 = {
    "english": "eng", "chinese": "cmn", "russian": "rus", "french": "fra", "spanish": "spa",
    "portuguese": "por", "german": "deu", "arabic": "arb", "italian": "ita", "turkish": "tur",
    "japanese": "jpn", "korean": "kor", "polish": "pol", "vietnamese": "vie", "indonesian": "ind",
    "persian": "pes", "ukrainian": "ukr", "dutch": "nld", "hindi": "hin", "greek": "ell",
    "swedish": "swe", "czech": "ces", "romanian": "ron", "hungarian": "hun", "thai": "tha",
    "hebrew": "heb", "bengali": "ben", "malay": "zsm", "tagalog": "fil", "finnish": "fin",
    "danish": "dan", "norwegian": "nob", "bulgarian": "bul", "serbian": "srp", "croatian": "hrv",
    "slovak": "slk", "lithuanian": "lit", "latvian": "lvs", "estonian": "ekk", "urdu": "urd",
    "tamil": "tam", "swahili": "swh", "kazakh": "kaz", "uzbek": "uzn", "catalan": "cat",
}


def norm_lang(code: str) -> str:
    """Map any source's language label to one ISO 639-3 code."""
    c = (code or "xx").strip()
    if "_" in c and len(c.split("_")[0]) == 3:  # FineWeb-2: "swh_Latn"
        return c.split("_")[0].lower()
    low = c.lower()
    if low in NAME_TO_3:
        return NAME_TO_3[low]
    base = low.split("-")[0]
    return ISO1_TO_3.get(base, base)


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


_SENT = None


def sentences(text: str, max_bytes: int, min_bytes: int = 12) -> list[str]:
    """Split web text into sentence-sized pieces (any script's terminators)."""
    import re

    global _SENT
    if _SENT is None:
        # Latin/Indic/Arabic/Ethiopic/Myanmar terminators need a following space; CJK ones do not.
        _SENT = re.compile(r"(?<=[.!?\u0964\u104b\u1362\u061f\u06d4])\s+|(?<=[\u3002\uff01\uff1f])\s*")
    out = []
    for line in split_long(text, 10**9):
        for piece in _SENT.split(line):
            out += split_long(piece, max_bytes)
    return [x for x in out if len(x.encode()) >= min_bytes]


class _HttpRangeFile:
    """Read-only, seekable view of a remote file using HTTP range requests.

    Enough of the file protocol for pyarrow's ParquetFile; fetches 4 MiB
    blocks, retries rate limiting with exponential backoff, and talks to the
    Hub's resolve/CDN endpoints (generous limits) rather than its API.
    """

    BLOCK = 1 << 22

    def __init__(self, url: str):
        self.url, self.pos, self.blocks = url, 0, {}
        self.size = int(self._get(0, 0)[1])

    def _get(self, lo: int, hi: int):
        import time
        import urllib.error
        import urllib.request

        for attempt in range(8):
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "laconic-data/0.1"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    total = r.headers.get("Content-Range", "/").split("/")[-1]
                    return r.read(), total
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(self.url) from e
                if e.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(min(60.0, 2.0 ** attempt))
        raise IOError(f"giving up on {self.url}")

    def _block(self, i: int) -> bytes:
        if i not in self.blocks:
            lo = i * self.BLOCK
            self.blocks[i] = self._get(lo, min(self.size, lo + self.BLOCK) - 1)[0]
        return self.blocks[i]

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            i, off = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[off : off + end - self.pos]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    @property
    def closed(self) -> bool:
        return False

    def close(self):
        self.blocks.clear()


def _hf_parquet_rows(repo: str, path: str, columns: list[str], row_groups: int | None = None):
    """Read rows from a Hub parquet file with HTTP range requests."""
    import pyarrow.parquet as pq

    f = _HttpRangeFile(f"https://huggingface.co/datasets/{repo}/resolve/main/{path}")
    pf = pq.ParquetFile(f)
    n = pf.num_row_groups if row_groups is None else min(row_groups, pf.num_row_groups)
    for g in range(n):
        yield from pf.read_row_group(g, columns=columns).to_pylist()
    f.close()


def load_wildchat(max_bytes: int, shards: int = 2) -> list[tuple[str, str]]:
    pairs = []
    for k in range(shards):
        for r in _hf_parquet_rows("allenai/WildChat-1M", f"data/train-{k:05d}-of-00014.parquet", ["conversation"]):
            for turn in r["conversation"]:
                if turn.get("role") != "user":
                    continue
                # WildChat's labels come from a detector; trust only the common ones.
                name = (turn.get("language") or "").lower()
                lg = NAME_TO_3.get(name, "und")
                text = (turn.get("content") or "").strip()
                if 0 < len(text.encode()) <= max_bytes:
                    pairs.append((lg, text))  # a real short message: keep it whole
                else:
                    pairs += [(lg, t) for t in sentences(text, max_bytes)]
    return pairs


def load_tweets() -> list[tuple[str, str]]:
    import json

    from huggingface_hub import hf_hub_download

    names = {"arabic": "arb", "english": "eng", "french": "fra", "german": "deu", "hindi": "hin",
             "italian": "ita", "portuguese": "por", "spanish": "spa"}
    pairs = []
    for name, lg in names.items():
        p = hf_hub_download("cardiffnlp/tweet_sentiment_multilingual", f"data/{name}/train.jsonl", repo_type="dataset")
        pairs += [(lg, json.loads(l)["text"]) for l in open(p, encoding="utf-8")]
    return pairs


def load_fineweb2(max_bytes: int, skip: set[str], per_lang: int = 3000, workers: int = 12) -> list[tuple[str, str]]:
    """Sentence-split samples from FineWeb-2's test split for every language not in ``skip``."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi

    dirs = [e.path.split("/")[-1] for e in HfApi().list_repo_tree("HuggingFaceFW/fineweb-2", path_in_repo="data",
                                                                   repo_type="dataset")]
    dirs = [d for d in dirs if not d.endswith("_removed") and norm_lang(d) not in skip]
    _log(f"fineweb2: {len(dirs)} language dirs to sample")

    def one(d):
        out = []
        try:
            for r in _hf_parquet_rows("HuggingFaceFW/fineweb-2", f"data/{d}/test/000_00000.parquet", ["text"], 1):
                out += sentences(r["text"], max_bytes)
                if len(out) >= per_lang:
                    break
        except FileNotFoundError:
            pass  # some languages have no test split
        except Exception as e:  # noqa: BLE001
            _log("skip fineweb2", d, type(e).__name__)
        return [(norm_lang(d), t) for t in out[:per_lang]]

    pairs = []
    with ThreadPoolExecutor(workers) as ex:
        for i, got in enumerate(ex.map(one, dirs)):
            pairs += got
            if i % 200 == 0:
                _log(f"fineweb2 {i}/{len(dirs)} dirs, {len(pairs):,} sentences")
    return pairs


def load_sources(max_bytes: int, sources: tuple[str, ...] = ("massive", "oasst1", "aya")) -> list[tuple[str, str]]:
    """Return ``(lang, text)`` pairs from every available source."""
    from datasets import load_dataset

    pairs: list[tuple[str, str]] = []
    if "massive" in sources:
        for lg in MASSIVE_LANGS:
            try:
                ds = load_dataset("mteb/amazon_massive_intent", lg, split="train")
                pairs += [(norm_lang(lg), r["text"]) for r in ds]
            except Exception as e:  # noqa: BLE001
                _log("skip massive", lg, e)
        _log("massive", len(pairs))
    for name in ("oasst1", "oasst2"):
        if name not in sources:
            continue
        n0 = len(pairs)
        try:
            if name == "oasst1":
                rows = load_dataset("OpenAssistant/oasst1", split="train")
            else:
                import gzip
                import json

                from huggingface_hub import hf_hub_download

                p = hf_hub_download("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.messages.jsonl.gz",
                                    repo_type="dataset")
                rows = (json.loads(l) for l in gzip.open(p, "rt", encoding="utf-8"))
            for r in rows:
                lg = norm_lang(r["lang"])
                pairs += [(lg, t) for t in split_long(r["text"], max_bytes)]
        except Exception as e:  # noqa: BLE001
            _log("skip", name, e)
        _log(name, len(pairs) - n0)
    if "aya" in sources:
        n0 = len(pairs)
        for name in ("CohereLabs/aya_dataset", "CohereForAI/aya_dataset"):
            try:
                ds = load_dataset(name, split="train")
                for r in ds:
                    lg = norm_lang(r.get("language_code") or r.get("language") or "xx")
                    for field in ("inputs", "targets"):
                        pairs += [(lg, t) for t in split_long(r[field], max_bytes)]
                break
            except Exception as e:  # noqa: BLE001
                _log("skip", name, e)
        _log("aya", len(pairs) - n0)
    if "wildchat" in sources:
        n0 = len(pairs)
        try:
            pairs += load_wildchat(max_bytes)
        except Exception as e:  # noqa: BLE001
            _log("skip wildchat", e)
        _log("wildchat", len(pairs) - n0)
    if "tweets" in sources:
        n0 = len(pairs)
        try:
            pairs += load_tweets()
        except Exception as e:  # noqa: BLE001
            _log("skip tweets", e)
        _log("tweets", len(pairs) - n0)
    if "fineweb2" in sources:
        from collections import Counter

        counts = Counter(lg for lg, _ in pairs)
        chat_rich = {lg for lg, n in counts.items() if n >= 3000}
        n0 = len(pairs)
        pairs += [("web:" + lg, t) for lg, t in load_fineweb2(max_bytes, chat_rich)]
        _log("fineweb2", len(pairs) - n0)
    return pairs


@dataclass
class Corpus:
    data: np.ndarray  # uint8 concatenated messages
    offsets: np.ndarray  # int64, len n+1
    lang: np.ndarray  # int16 language ids
    langs: list[str]
    tier: np.ndarray | None = None  # per language: 0 = conversational, 1 = web-only long tail

    def __len__(self):
        return len(self.offsets) - 1

    def message(self, i: int) -> bytes:
        return self.data[self.offsets[i] : self.offsets[i + 1]].tobytes()

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def save(self, path: str):
        tier = self.tier if self.tier is not None else np.zeros(len(self.langs), np.int8)
        np.savez(path, data=self.data, offsets=self.offsets, lang=self.lang, langs=np.array(self.langs), tier=tier)

    @staticmethod
    def load(path: str) -> "Corpus":
        z = np.load(path)
        tier = z["tier"] if "tier" in z.files else np.zeros(len(z["langs"]), np.int8)
        return Corpus(z["data"], z["offsets"], z["lang"], [str(x) for x in z["langs"]], tier)


def build_corpus(pairs: list[tuple[str, str]], max_bytes: int, dedup: bool = True) -> Corpus:
    seen = set()
    langs: dict[str, int] = {}
    chunks, offs, lid = [], [0], []
    tiers: dict[str, int] = {}
    for lg, t in pairs:
        web = lg.startswith("web:")
        lg = lg[4:] if web else lg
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
        tiers[lg] = min(tiers.get(lg, 1), int(web))
    data = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    tier = np.array([tiers[lg] for lg in langs], dtype=np.int8)
    return Corpus(data, np.array(offs, dtype=np.int64), np.array(lid, dtype=np.int16), list(langs), tier)


class BucketSampler:
    """Language-balanced, length-bucketed batches with almost no padding.

    Messages are drawn with probability proportional to ``n_lang**(alpha-1)`` so
    a language with n messages gets total mass ``n**alpha`` (alpha=1 is natural
    frequency, alpha=0 is uniform over languages). Each draw of ``pool`` messages
    is sorted by length and cut into batches holding about ``tokens`` bytes each.
    """

    def __init__(self, corpus: Corpus, tokens: int, alpha: float = 0.3, pool: int = 1 << 16, seed: int = 0,
                 web_mass: float = 0.15):
        self.c = corpus
        self.tokens = tokens
        self.pool = pool
        self.rng = np.random.default_rng(seed)
        counts = np.bincount(corpus.lang, minlength=len(corpus.langs)).astype(np.float64)
        w = counts[corpus.lang] ** (alpha - 1.0)
        tier = corpus.tier if corpus.tier is not None else np.zeros(len(corpus.langs), np.int8)
        web = tier[corpus.lang] == 1
        if web.any() and (~web).any():  # long-tail languages share a fixed slice of the mass
            w[web] *= web_mass / w[web].sum()
            w[~web] *= (1 - web_mass) / w[~web].sum()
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
    """[B, T] int64 tensor: BOS, message bytes, EOS, then padding."""
    import torch

    off = corpus.offsets
    lens = off[np.asarray(ids) + 1] - off[np.asarray(ids)]
    T = int(lens.max()) + 2
    x = np.full((len(ids), T), pad, dtype=np.int64)
    x[:, 0] = bos
    for r, i in enumerate(ids):
        n = int(lens[r])
        x[r, 1 : 1 + n] = corpus.data[off[i] : off[i] + n]
        x[r, 1 + n] = eos
    return torch.from_numpy(x)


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
    _log(f"{len(c):,} messages, {len(c.data):,} bytes, {len(c.langs)} languages "
         f"({int((c.tier == 0).sum())} conversational, {int((c.tier == 1).sum())} web-only)")
    _log("top:", top[:15])
    _log("bottom:", top[-15:])
