"""Held-out evaluation sets. None of these are ever trained on.

* ``sms``: 300 real English SMS (UCI SMS Spam Collection, ham), out of domain.
* ``massive/<lang>``: the first 100 utterances (by id) of the MASSIVE **test** split.
  They are parallel across languages, so they measure *bits per meaning*.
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
