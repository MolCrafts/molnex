"""Dev scoring on the project convention: merge squared sums over C1+C5, then root."""

from __future__ import annotations

import torch

from data import SYSTEMS, Framer, load


@torch.no_grad()
def _acc(acc, key, err2, count):
    s, c = acc.get(key, (0.0, 0))
    acc[key] = (s + float(err2), c + int(count))


def evaluate(predict, split="dev", device="cpu", dtype=torch.float32, batch=128) -> dict:
    """``predict(system, x[B,N,3]) -> (E[B], F[B,N,3])``; returns RMSEs (eV/Å, meV/atom)."""
    acc: dict = {}
    peak = 0.0
    for s in SYSTEMS:
        d = load(split, s, device, dtype)
        n = d["z"].numel()
        for k in range(0, d["x"].shape[0], batch):
            sl = slice(k, k + batch)
            e, f = predict(s, d["x"][sl])
            df = f.double() - d["F"][sl]
            de = (e.double() - d["E"][sl]) / n
            st = d["strong"][sl]
            peak = max(peak, df.abs().max().item())
            _acc(acc, "F", (df**2).sum(), df.numel())
            _acc(acc, "E", (de**2).sum(), de.numel())
            _acc(acc, f"F_C{s}", (df**2).sum(), df.numel())
            _acc(acc, "F_strong", (df[st] ** 2).sum(), df[st].numel())
            _acc(acc, "F_ordinary", (df[~st] ** 2).sum(), df[~st].numel())
    out = {k: (s / max(c, 1)) ** 0.5 for k, (s, c) in acc.items()}
    out["E"] *= 1000.0
    out["F_peak"] = peak
    return out
