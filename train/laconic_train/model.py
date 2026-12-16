"""Byte-level transformer that mirrors laconic-core's integer engine.

Every choice here exists so the exported int8 model behaves like this float one:

* Pre-norm blocks, RMSNorm with a learned gain and no bias. The gain is folded
  into the following weight matrix before quantisation, exactly as the exporter
  does.
* Linear layers without bias. Weights are fake-quantised per output row to int8
  (straight-through estimator) when ``qat`` is on.
* Every matmul input is fake-quantised per vector to int8 by its absolute
  maximum. This is the engine's dynamic quantisation, and it is scale-invariant,
  so the norm's 1/rms does not change the grid.
* ReLU^2 MLP and learned absolute positions, both exact in integer arithmetic.

Vocabulary: inputs 0..255 are bytes, 256 = EOS (never an input), 257 = BOS.
Outputs 0..255 bytes, 256 = EOS. 258 is used only as padding in training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS, EOS, PAD = 257, 256, 258
VOCAB_IN, VOCAB_OUT = 258, 257


@dataclass
class Config:
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_ff: int = 1024
    ctx: int = 128
    rms_eps: float = 1e-5

    def to_dict(self):
        return asdict(self)


def fq_weight(w: torch.Tensor) -> torch.Tensor:
    """Per-row symmetric int8 fake quantisation with a straight-through gradient."""
    s = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127.0
    q = torch.round(w / s).clamp(-127, 127) * s
    return w + (q - w).detach()


def fq_act(x: torch.Tensor) -> torch.Tensor:
    """Per-vector (last dim) absmax int8 fake quantisation, straight-through."""
    m = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    q = torch.round(x * (127.0 / m)).clamp(-127, 127) * (m / 127.0)
    return x + (q - x).detach()


def rms_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        d = c.d_model
        self.g1 = nn.Parameter(torch.ones(d))
        self.g2 = nn.Parameter(torch.ones(d))
        self.wqkv = nn.Parameter(torch.empty(3 * d, d))
        self.wo = nn.Parameter(torch.empty(d, d))
        self.w1 = nn.Parameter(torch.empty(c.d_ff, d))
        self.w2 = nn.Parameter(torch.empty(d, c.d_ff))

    def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
        c = self.c
        B, T, d = x.shape
        H, dh = c.n_head, d // c.n_head
        wq = lambda w: fq_weight(w) if qat else w
        aq = lambda a: fq_act(a) if qat else a

        h = rms_unit(x, c.rms_eps)
        qkv = F.linear(aq(h), wq(self.wqkv * self.g1[None, :]))
        q, k, v = qkv.view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, d)
        x = x + F.linear(aq(a), wq(self.wo))

        h = rms_unit(x, c.rms_eps)
        u = F.relu(F.linear(aq(h), wq(self.w1 * self.g2[None, :]))).square()
        return x + F.linear(aq(u), wq(self.w2))


class ByteLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        d = c.d_model
        self.tok = nn.Parameter(torch.empty(VOCAB_IN, d))
        self.pos = nn.Parameter(torch.empty(c.ctx, d))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.gf = nn.Parameter(torch.ones(d))
        self.head = nn.Parameter(torch.empty(VOCAB_OUT, d))
        self.reset_parameters()

    def reset_parameters(self):
        d = self.c.d_model
        nn.init.normal_(self.tok, std=1.0)
        nn.init.normal_(self.pos, std=0.1)
        for b in self.blocks:
            for w in (b.wqkv, b.w1):
                nn.init.normal_(w, std=d ** -0.5)
            # residual branches start small (depth-scaled)
            nn.init.normal_(b.wo, std=d ** -0.5 / math.sqrt(2 * self.c.n_layer))
            nn.init.normal_(b.w2, std=self.c.d_ff ** -0.5 / math.sqrt(2 * self.c.n_layer))
        nn.init.normal_(self.head, std=d ** -0.5)

    def forward(self, idx: torch.Tensor, qat: bool = False) -> torch.Tensor:
        T = idx.shape[1]
        idx = idx.masked_fill(idx == PAD, EOS)  # padding never influences real positions (causal)
        wq = fq_weight if qat else (lambda w: w)
        x = F.embedding(idx, wq(self.tok)) + wq(self.pos)[:T]
        for b in self.blocks:
            x = b(x, qat)
        h = rms_unit(x, self.c.rms_eps)
        a = fq_act(h) if qat else h
        return F.linear(a, wq(self.head * self.gf[None, :]))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def bits_per_sequence(model: ByteLM, batch: torch.Tensor, qat: bool) -> torch.Tensor:
    """Total ideal code length (bits) of each row of a padded batch [B, T]."""
    logits = model(batch[:, :-1], qat=qat).float()
    tgt = batch[:, 1:]
    nll = F.cross_entropy(logits.reshape(-1, VOCAB_OUT), tgt.reshape(-1).clamp(max=VOCAB_OUT - 1), reduction="none")
    nll = nll.view(tgt.shape) * (tgt != PAD)
    return nll.sum(1) / math.log(2)
