"""Training-step time: eager model vs. compiled energy + eager autograd.grad(create_graph=True)."""

import json
import sys
import time

import torch

from data import Framer, load
from models import build

cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"num_features": 16, "max_hidden_l": 2, "r_max": 4.0, "radial_mlp": [16, 16, 16]}
dev = torch.device("cuda")
d = load("dev", 5, dev)
framer = Framer(d["z"])
x, E, F = d["x"][:128], d["E"][:128].float(), d["F"][:128].float()


def run(name, step, model, n=60):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for k in range(n + 15):
        if k == 15:
            torch.cuda.synchronize()
            t = time.perf_counter()
        loss = step(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print(name, f"{1e3 * (time.perf_counter() - t) / n:.2f} ms/step, loss {loss.item():.5f}", flush=True)


def eager(model):
    out = model(framer(x))
    return ((out["atoms", "forces"].reshape(F.shape) - F) ** 2).mean() + ((out["graphs", "energy"] - E) ** 2).mean()


torch.manual_seed(0)
run("eager", eager, build("mace", cfg, shift=0.0, scale=1.0).to(dev))

from molix.compile import Compiler

torch.manual_seed(0)
m2 = build("mace", cfg, shift=0.0, scale=1.0, wrt=()).to(dev)
for mode in ("default", "cuda_graphs"):
    energy = (Compiler(cuda_graphs=True) if mode == "cuda_graphs" else Compiler(fullgraph=True, dynamic=False))(m2)

    def compiled(model, energy=energy):
        pos = x.reshape(-1, 3).clone().requires_grad_(True)
        frame = framer(pos.reshape(x.shape))
        e = energy(frame)["graphs", "energy"]
        f = -torch.autograd.grad(e.sum(), pos, create_graph=True)[0]
        return ((f.reshape(F.shape) - F) ** 2).mean() + ((e - E) ** 2).mean()

    try:
        run(f"compiled energy ({mode})", compiled, m2)
    except Exception as err:
        print(mode, "failed:", type(err).__name__, str(err)[:300])
