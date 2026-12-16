"""Experiment 02: bits per *meaning* across languages.

MASSIVE test utterances are parallel: the same request written in many languages.
So total bits per utterance is a fair cross-language comparison of how much a codec
charges for the same meaning. Also reports how many SMS segments each costs today.
"""
import json, math, sys, random, time
import torch, unishox2, brotli
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(4)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
langs = "en,es,fr,de,ru,ar,hi,bn,ur,zh-CN,ja,ko,sw,am,ta,th,vi,id,tr,fa".split(",")
GSM7 = set("@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà")

def sms_bits(t):
    # Single-segment SMS payload is 140 bytes: 160 GSM-7 chars or 70 UCS-2 units.
    if all(c in GSM7 for c in t):
        return len(t) * 7
    return len(t.encode("utf-16-le")) * 8

data = {}
for lg in langs:
    ds = load_dataset("mteb/amazon_massive_intent", lg, split="test")
    rows = sorted(ds, key=lambda r: r["id"])[:N]
    data[lg] = [r["text"] for r in rows]

models = sys.argv[1].split(",")
res = {lg: {} for lg in langs}
for lg in langs:
    for m in data[lg]:
        r = res[lg]
        r["utf8"] = r.get("utf8", 0) + len(m.encode()) * 8
        r["sms"] = r.get("sms", 0) + sms_bits(m)
        r["brotli"] = r.get("brotli", 0) + len(brotli.compress(m.encode(), quality=11)) * 8
        r["unishox2"] = r.get("unishox2", 0) + len(unishox2.compress(m)[0]) * 8

@torch.no_grad()
def lm_bits(model, tok, text):
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    ids = [bos] + tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
    x = torch.tensor([ids])
    lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
    return float(-lp[torch.arange(len(ids) - 1), x[0, 1:]].sum() / math.log(2))

for name in models:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    short = name.split("/")[-1]
    for lg in langs:
        res[lg][short] = sum(lm_bits(model, tok, m) for m in data[lg])
    print(f"{name} {time.time()-t0:.0f}s", file=sys.stderr)

cols = ["utf8", "sms", "brotli", "unishox2"] + [m.split("/")[-1] for m in models]
print("mean bits per utterance (same meanings across languages), N =", N)
print(f"{'lang':<7}" + "".join(f"{c[:14]:>15}" for c in cols))
for lg in langs:
    print(f"{lg:<7}" + "".join(f"{res[lg][c]/N:>15.1f}" for c in cols))
json.dump(res, open("exp02_results.json", "w"), indent=1)
