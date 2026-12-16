"""Held-out evaluation sets. None of these are ever trained on.

* ``sms``: 300 real English SMS (UCI SMS Spam Collection, ham), out of domain.
* ``massive/<lang>``: the first 100 utterances (by id) of the MASSIVE **test** split.
  They are parallel across languages, so they measure *bits per meaning*.
  In domain for models trained on the MASSIVE train split.
* ``wmt/<lang>``: WMT24++ social-media segments (English source plus 55 human
  translations). Parallel, out of domain, and never trained on: the cleanest
  bits-per-meaning benchmark across languages.
"""
from __future__ import annotations

import random

from .data import MASSIVE_LANGS


def sms(n: int = 300, max_bytes: int = 254) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("ucirvine/sms_spam", split="train")
    ham = [r["sms"].strip() for r in ds if r["label"] == 0]
    ham = [m for m in ham if 5 <= len(m.encode()) <= min(200, max_bytes)]
    random.Random(0).shuffle(ham)
    return ham[:n]


def massive(langs=None, n: int = 100) -> dict[str, list[str]]:
    from datasets import load_dataset

    out = {}
    for lg in langs or MASSIVE_LANGS:
        ds = load_dataset("mteb/amazon_massive_intent", lg, split="test")
        out[lg] = [r["text"] for r in sorted(ds, key=lambda r: r["id"])[:n]]
    return out


WMT24PP = (
    "ar_EG ar_SA bg_BG bn_IN ca_ES cs_CZ da_DK de_DE el_GR es_MX et_EE fa_IR fi_FI fil_PH fr_CA fr_FR "
    "gu_IN he_IL hi_IN hr_HR hu_HU id_ID is_IS it_IT ja_JP kn_IN ko_KR lt_LT lv_LV ml_IN mr_IN nl_NL "
    "no_NO pa_IN pl_PL pt_BR pt_PT ro_RO ru_RU sk_SK sl_SI sr_RS sv_SE sw_KE sw_TZ ta_IN te_IN th_TH "
    "tr_TR uk_UA ur_PK vi_VN zh_CN zh_TW zu_ZA"
).split()


def wmt(langs=None, n: int = 200, max_bytes: int = 254, domain: str = "social") -> dict[str, list[str]]:
    """Parallel WMT24++ segments: the first ``n`` segments of ``domain`` that fit in
    ``max_bytes`` in *every* language, so each language encodes the same meanings.

    Keys are "en" plus the WMT24++ locale codes (e.g. "sw_KE").
    """
    import json

    from huggingface_hub import hf_hub_download

    langs = list(langs or WMT24PP)
    rows = {}
    for lg in WMT24PP:
        p = hf_hub_download("google/wmt24pp", f"en-{lg}.jsonl", repo_type="dataset")
        rows[lg] = {(r["document_id"], r["segment_id"]): r for r in map(json.loads, open(p, encoding="utf-8"))}
    first = rows[WMT24PP[0]]
    keys = []
    for k in sorted(first, key=lambda k: (first[k]["document_id"], first[k]["segment_id"])):
        r0 = first[k]
        if r0["domain"] != domain or r0.get("is_bad_source") or len(r0["source"].encode()) > max_bytes:
            continue
        if all(k in rows[lg] and 0 < len(rows[lg][k]["target"].encode()) <= max_bytes for lg in WMT24PP):
            keys.append(k)
        if len(keys) == n:
            break
    out = {"en": [first[k]["source"] for k in keys]}
    for lg in langs:
        if lg != "en":
            out[lg] = [rows[lg][k]["target"] for k in keys]
    return out
