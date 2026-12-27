"""Score trained runs on one split (``dev``, ``stress`` or the held-out ``test``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import SYSTEMS, Framer, load
from metrics import evaluate
from models import build

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--split", default="test")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
dev = torch.device(a.device)
root = Path(__file__).parent / "runs"
for name in a.runs:
    ck = torch.load(root / name / "ema.pt", map_location="cpu", weights_only=True)
    model = build(ck["model"], ck["cfg"], shift=ck["shift"], scale=ck["scale"])
    model.load_state_dict(ck["state"])
    model = model.to(dev).eval().requires_grad_(False)
    framer = {s: Framer(load(a.split, s, dev)["z"], typed=ck["cfg"].get("roles", False)) for s in SYSTEMS}

    def predict(s, x):
        with torch.enable_grad():
            out = model(framer[s](x))
        return out["graphs", "energy"].detach(), out["atoms", "forces"].detach().reshape(x.shape)

    m = evaluate(predict, a.split, dev)
    (root / name / f"{a.split}.json").write_text(json.dumps(m, indent=1))
    print(name, a.split, json.dumps({k: round(v, 5) for k, v in m.items()}), flush=True)
