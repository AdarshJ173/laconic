"""Experiment 03: can a TINY byte-level model, trained on a CPU in minutes, beat Unishox2?

If yes, a microcontroller tier (a few MB) is real. Trains a byte-level transformer on
multilingual short messages for a fixed wall-clock budget, then measures bits/char on
held-out real SMS and parallel MASSIVE utterances.
"""
import json, math, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset

torch.set_num_threads(4)
torch.manual_seed(0); random.seed(0)
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 900  # seconds
D, L, H, T = (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "256,4,4,128").split(","))
BOS, EOS, PAD, V = 256, 257, 258, 259

# ---------- data ----------
MLANGS = "af,am,ar,az,bn,cy,da,de,el,en,es,fa,fi,fr,he,hi,hu,hy,id,is,it,ja,jv,ka,km,kn,ko,lv,ml,mn,ms,my,nb,nl,pl,pt,ro,ru,sl,sq,sv,sw,ta,te,th,tl,tr,ur,vi,zh-CN,zh-TW".split(",")
train = []
for lg in MLANGS:
    try:
        ds = load_dataset("mteb/amazon_massive_intent", lg, split="train")
        train += [r["text"] for r in ds]
    except Exception as e:
        print("skip", lg, e, file=sys.stderr)
oa = load_dataset("OpenAssistant/oasst1", split="train")
for r in oa:
    for piece in r["text"].replace("\r", "").split("\n"):
        piece = piece.strip()
        while len(piece.encode()) > T - 2:  # cut long lines at a space
            cut = piece[: (T - 2) // 2].rfind(" ")
            cut = cut if cut > 10 else (T - 2) // 3
            train.append(piece[:cut]); piece = piece[cut:].strip()
        if piece:
            train.append(piece)
random.shuffle(train)
print(f"train messages: {len(train):,}  bytes: {sum(len(t.encode()) for t in train):,}", file=sys.stderr)

def encode(t):
    b = list(t.encode())[: T - 2]
    return [BOS] + b + [EOS]

def batch(texts):
    seqs = [encode(t) for t in texts]
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), PAD)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    return x

# ---------- model ----------
class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        s.f1, s.f2 = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)
    def forward(s, x):
        B, N, _ = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.o(a.transpose(1, 2).reshape(B, N, D))
        return x + s.f2(F.gelu(s.f1(s.n2(x))))

class LM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, D), nn.Embedding(T, D)
        s.blocks = nn.ModuleList(Block() for _ in range(L))
        s.nf, s.head = nn.LayerNorm(D), nn.Linear(D, V, bias=False)
    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1]))
        for b in s.blocks:
            h = b(h)
        return s.head(s.nf(h))

model = LM()
nparam = sum(p.numel() for p in model.parameters())
print(f"params {nparam/1e6:.2f}M  D={D} L={L} H={H} T={T}", file=sys.stderr)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.05)
BS, step, t0, seen = 96, 0, time.time(), 0
while time.time() - t0 < BUDGET:
    frac = (time.time() - t0) / BUDGET
    for g in opt.param_groups:
        g["lr"] = 2e-3 * min(1, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    i = (step * BS) % (len(train) - BS)
    x = batch(train[i : i + BS])
    logits = model(x[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, V), x[:, 1:].reshape(-1), ignore_index=PAD)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    seen += int((x[:, 1:] != PAD).sum()); step += 1
    if step % 200 == 0:
        print(f"step {step} {time.time()-t0:.0f}s loss {loss.item()/math.log(2):.3f} bits/byte  {seen/(time.time()-t0):.0f} byte/s", file=sys.stderr)

# ---------- eval ----------
model.eval()
@torch.no_grad()
def bits(t):
    x = batch([t])
    lp = F.log_softmax(model(x[:, :-1]), -1)[0]
    return float(-lp[torch.arange(x.shape[1] - 1), x[0, 1:]].sum() / math.log(2))

sms = json.load(open("data/sms_ham.json"))
sms = [m for m in sms if 5 <= len(m.encode()) <= 200]
random.Random(0).shuffle(sms); sms = sms[:300]
print(f"\nTINY byte-LM {nparam/1e6:.2f}M params, trained {BUDGET:.0f}s on CPU ({seen/1e6:.1f}M bytes seen)")
b = sum(bits(m) for m in sms); c = sum(len(m) for m in sms)
print(f"SMS(300): {b/300:.1f} bits/msg  {b/c:.3f} bits/char")
res = {}
for lg in ["en", "es", "ru", "ar", "hi", "zh-CN", "sw", "am", "ta", "ja"]:
    ds = load_dataset("mteb/amazon_massive_intent", lg, split="test")
    rows = [r["text"] for r in sorted(ds, key=lambda r: r["id"])[:100]]
    res[lg] = sum(bits(m) for m in rows) / 100
print("MASSIVE test bits/utterance:", json.dumps({k: round(v, 1) for k, v in res.items()}))
torch.save(model.state_dict(), f"tiny_{D}_{L}.pt")
