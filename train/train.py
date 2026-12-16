#!/usr/bin/env python3
"""Train a Laconic byte-level model, finish with quantisation-aware training,
and export a ``.lcm`` file for laconic-core.

    python train/train.py --corpus corpus.npz --minutes 30 --out runs/base
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from laconic_train import evalsets  # noqa: E402
from laconic_train.data import BucketSampler, Corpus, make_batch  # noqa: E402
from laconic_train.export import export  # noqa: E402
from laconic_train.model import BOS, EOS, PAD, VOCAB_OUT, ByteLM, Config, bits_per_sequence  # noqa: E402


def encode_batch(texts: list[str], ctx: int, device) -> torch.Tensor:
    msgs = [t.encode()[: ctx - 2] for t in texts]
    T = max(len(m) for m in msgs) + 2
    x = torch.full((len(msgs), T), PAD, dtype=torch.long)
    for r, m in enumerate(msgs):
        x[r, 0] = BOS
        if m:
            x[r, 1 : 1 + len(m)] = torch.tensor(list(m))
        x[r, 1 + len(m)] = EOS
    return x.to(device)


@torch.no_grad()
def evaluate(model: ByteLM, sets: dict[str, list[str]], qat: bool, device) -> dict[str, float]:
    """Mean ideal bits per message for each eval set."""
    model.eval()
    out = {}
    for name, texts in sets.items():
        tot = 0.0
        for i in range(0, len(texts), 64):
            x = encode_batch(texts[i : i + 64], model.c.ctx, device)
            tot += float(bits_per_sequence(model, x, qat).sum())
        out[name] = tot / len(texts)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=32768, help="bytes per batch")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--qat-frac", type=float, default=0.15)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--web-mass", type=float, default=0.15, help="sampling share of web-only languages")
    ap.add_argument("--eval-every", type=float, default=0.1, help="fraction of budget")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(rec):
        rec["t"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    corpus = Corpus.load(a.corpus)
    cfg = Config(d_model=a.d, n_layer=a.layers, n_head=a.heads, d_ff=a.ff, ctx=a.ctx)
    model = ByteLM(cfg).to(dev)
    if a.compile:
        import importlib

        importlib.import_module("torch._dynamo").config.cache_size_limit = 64  # 8 lengths x {float, QAT}
    fwd = torch.compile(model) if a.compile else model
    decay = [p for n, p in model.named_parameters() if p.dim() == 2]
    other = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.wd}, {"params": other, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95), fused=dev.type == "cuda",
    )
    sets = {"sms": evalsets.sms(max_bytes=a.ctx - 2)}
    m = evalsets.massive(["en", "hi", "ar", "zh-CN", "sw", "am", "ta", "ru"])
    sets.update({f"massive/{k}": v for k, v in m.items()})
    w = evalsets.wmt(["en", "hi_IN", "ar_EG", "zh_CN", "sw_KE", "zu_ZA", "ta_IN", "ru_RU", "ja_JP", "fil_PH"], n=100)
    sets.update({f"wmt/{k}": v for k, v in w.items()})
    chars = {k: sum(len(t) for t in v) / len(v) for k, v in sets.items()}

    sampler = iter(BucketSampler(corpus, a.tokens, alpha=a.alpha, seed=a.seed, web_mass=a.web_mass))
    budget = a.minutes * 60
    t0 = time.time()
    emit({"event": "start", "params": model.n_params(), "config": cfg.to_dict(), "messages": len(corpus),
          "device": str(dev), "args": vars(a)})
    step, seen, next_eval, qat = 0, 0, a.eval_every, False
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1:
            break
        if not qat and frac >= 1 - a.qat_frac:
            qat = True
            emit({"event": "qat_on", "step": step})
        # warmup, then constant, then linear decay over the last 30% (WSD schedule)
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * min(1.0, (1 - frac) / 0.3)
        for g in opt.param_groups:
            g["lr"] = lr
        x = make_batch(corpus, next(sampler), BOS, EOS, PAD)
        T = x.shape[1]
        if T % 32:  # few distinct shapes for torch.compile
            x = F.pad(x, (0, 32 - T % 32), value=PAD)
        x = x.to(dev, non_blocking=True)
        with autocast:
            logits = fwd(x[:, :-1], qat=qat)
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_OUT), x[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        seen += int((x[:, 1:] != PAD).sum())
        step += 1
        if step % 100 == 0:
            el = time.time() - t0
            emit({"step": step, "loss_bpb": round(loss.item() / math.log(2), 4), "lr": round(lr, 6),
                  "bytes_per_s": round(seen / el), "seen": seen, "qat": qat})
        if frac >= next_eval:
            next_eval += a.eval_every
            r = evaluate(model, sets, qat, dev)
            emit({"event": "eval", "step": step, "qat": qat,
                  **{k: round(v, 2) for k, v in r.items()},
                  "sms_bpc": round(r["sms"] / chars["sms"], 4)})

    final_f = evaluate(model, sets, False, dev)
    final_q = evaluate(model, sets, True, dev)
    torch.save({"config": cfg.to_dict(), "state": model.state_dict()}, os.path.join(a.out, "model.pt"))
    h = export(model.cpu(), os.path.join(a.out, "model.lcm"))
    emit({"event": "done", "steps": step, "seen": seen, "hash": f"{h:016x}",
          "float": {k: round(v, 2) for k, v in final_f.items()},
          "qat": {k: round(v, 2) for k, v in final_q.items()},
          "sms_bpc_qat": round(final_q["sms"] / chars["sms"], 4)})


if __name__ == "__main__":
    main()
