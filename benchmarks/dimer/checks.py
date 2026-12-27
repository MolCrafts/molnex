"""Physical sanity of one trained run: F = -dE/dx, rotation, translation, permutation.

Runs in float64 on the eager model (the compiled FP32 path is compared with it
by ``bench.py --check``). Finite differences use a central step of 1e-4 Å along
random unit directions; symmetry checks act on whole dev frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import SYSTEMS, Framer, load
from models import build

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--frames", type=int, default=32)
p.add_argument("--device", default="cpu")
a = p.parse_args()
dev = torch.device(a.device)
root = Path(__file__).parent / "runs"
ck = torch.load(root / a.run / "ema.pt", map_location="cpu", weights_only=True)
model = build(ck["model"], ck["cfg"], shift=ck["shift"], scale=ck["scale"], dtype=torch.float64)
model.load_state_dict(ck["state"])
model = model.to(dev).double().eval().requires_grad_(False)
g = torch.Generator().manual_seed(0)
res = {}
for s in SYSTEMS:
    d = load("dev", s, dev, torch.float64)
    x = d["x"][:: max(1, d["x"].shape[0] // a.frames)][: a.frames]
    framer = Framer(d["z"], typed=ck["cfg"].get("roles", False))

    def ef(x, framer=framer):
        with torch.enable_grad():
            out = model(framer(x))
        return out["graphs", "energy"].detach(), out["atoms", "forces"].detach().reshape(x.shape)

    e, f = ef(x)
    u = torch.randn(x.shape, generator=g, dtype=torch.float64).to(dev)
    u /= u.flatten(1).norm(dim=1)[:, None, None]
    h = 1e-4
    fd = -(ef(x + h * u)[0] - ef(x - h * u)[0]) / (2 * h)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    q = (q * torch.sign(torch.linalg.det(q))).to(dev)
    er, fr = ef(x @ q.T)
    et, ft = ef(x + torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64, device=dev))
    # swap the two formaldehyde H (C1) / two methyl H of the first methanol (C5): same element, same role
    i, j = (2, 3) if s == 1 else (2, 3)
    perm = torch.arange(x.shape[1], device=dev)
    perm[i], perm[j] = j, i
    assert d["z"][i] == d["z"][j]
    ep, fp = ef(x[:, perm])
    res[f"C{s}"] = {
        "fd_force_max_abs": (fd - (f * u).sum((1, 2))).abs().max().item(),
        "rotation_E": (er - e).abs().max().item(),
        "rotation_F": (fr - f @ q.T).abs().max().item(),
        "translation_E": (et - e).abs().max().item(),
        "translation_F": (ft - f).abs().max().item(),
        "permutation_E": (ep - e).abs().max().item(),
        "permutation_F": (fp - f[:, perm]).abs().max().item(),
        "net_force": f.sum(1).abs().max().item(),
    }
    print(f"C{s}", json.dumps({k: f"{v:.1e}" for k, v in res[f"C{s}"].items()}), flush=True)
(root / a.run / "checks.json").write_text(json.dumps(res, indent=1))
