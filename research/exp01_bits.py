"""Experiment 01: how many bits does a short human message really cost?

Compares the ideal code length (sum of -log2 p) under small causal LMs against
real short-text and general compressors on real SMS messages.
"""
import json, math, random, sys, time
import torch, zstandard, brotli, zlib, unishox2, smaz
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(4)
random.seed(0)
msgs = json.load(open("data/sms_ham.json"))
msgs = [m for m in msgs if 5 <= len(m.encode()) <= 200]
random.shuffle(msgs)
msgs = msgs[: int(sys.argv[2]) if len(sys.argv) > 2 else 300]
models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["openai-community/gpt2"]

def classic(m):
    b = m.encode()
    return {
        "raw": len(b) * 8,
        "zlib": len(zlib.compress(b, 9)) * 8,
        "zstd": len(zstandard.ZstdCompressor(level=19).compress(b)) * 8,
        "brotli": len(brotli.compress(b, quality=11)) * 8,
        "unishox2": len(unishox2.compress(m)[0]) * 8,
        "smaz": len(smaz.compress(m)) * 8,
    }

tot = {}
for m in msgs:
    for k, v in classic(m).items():
        tot[k] = tot.get(k, 0) + v

@torch.no_grad()
def lm_bits(model, tok, text):
    # Condition on BOS (or EOS used as BOS) so the first token is also coded.
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    ids = [bos] + tok.encode(text, add_special_tokens=False)
    eos = tok.eos_token_id
    ids = ids + [eos]  # code an end-of-message symbol: the decoder must know when to stop
    x = torch.tensor([ids])
    logits = model(x).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1)
    tgt = x[0, 1:]
    nll = -lp[torch.arange(len(tgt)), tgt]
    return float(nll.sum() / math.log(2))

for name in models:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    nparams = sum(p.numel() for p in model.parameters())
    bits = sum(lm_bits(model, tok, m) for m in msgs)
    tot[f"LM:{name} ({nparams/1e6:.0f}M)"] = bits
    print(f"{name}: {time.time()-t0:.1f}s", file=sys.stderr)

chars = sum(len(m) for m in msgs)
print(f"n={len(msgs)} messages, mean {chars/len(msgs):.1f} chars")
print(f"{'method':<52}{'bits/msg':>10}{'bits/char':>10}{'vs raw':>8}")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
    print(f"{k:<52}{v/len(msgs):>10.1f}{v/chars:>10.3f}{tot['raw']/v:>7.2f}x")
