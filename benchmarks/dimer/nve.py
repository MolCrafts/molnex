"""NVE energy conservation of one run through the compiled inference path.

Velocity Verlet from dev geometries with Maxwell-Boltzmann velocities (net
momentum removed), positions and velocities in float64, forces from the FP32
compiled graph. Two time steps over the same physical time: an integrator
error scales as dt^2, a non-conservative force field does not. Reported per
trajectory: |E_total(t) - E_total(0)| per atom, RMS over time, and the linear
drift per atom per ps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import SYSTEMS, load
from infer import DimerPotential

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--frames", type=int, default=128)
p.add_argument("--ps", type=float, default=2.0)
p.add_argument("--temperature", type=float, default=300.0)
p.add_argument("--prune", type=float, default=4.0)
a = p.parse_args()
dev = torch.device("cuda")
pot = DimerPotential.load(a.run, dev, prune=a.prune)
KB = 8.617333262e-5  # eV/K
TU = 10.180505710  # fs per sqrt(amu Å^2 / eV)
MASS = {1: 1.008, 6: 12.011, 8: 15.999}
res = {}
for s in SYSTEMS:
    d = load("dev", s, dev, torch.float64)
    x0 = d["x"][~d["strong"]][: a.frames].clone()
    m = torch.tensor([MASS[int(z)] for z in d["z"]], dtype=torch.float64, device=dev)[None, :, None]
    g = torch.Generator(device="cpu").manual_seed(s)
    v0 = (torch.randn(x0.shape, generator=g, dtype=torch.float64).to(dev) * (KB * a.temperature / m).sqrt())
    v0 -= (m * v0).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    n = x0.shape[1]
    for dt_fs in (0.5, 0.25):
        dt, steps = dt_fs / TU, int(round(a.ps * 1000 / dt_fs))
        x, v = x0.clone(), v0.clone()

        def ef(x):
            e, f = pot(s, x.float())
            return e.double().clone(), f.double().reshape(x.shape).clone()

        e, f = ef(x)
        tot0 = e + 0.5 * (m * v * v).sum((1, 2))
        trace = []
        for k in range(steps):
            v += 0.5 * dt * f / m
            x += dt * v
            e, f = ef(x)
            v += 0.5 * dt * f / m
            if (k + 1) % max(1, steps // 200) == 0:
                trace.append(((e + 0.5 * (m * v * v).sum((1, 2)) - tot0) / n).cpu())
        tr = torch.stack(trace)  # (T, B) eV/atom
        t = torch.linspace(a.ps / len(tr), a.ps, len(tr), dtype=torch.float64)
        slope = ((t - t.mean())[:, None] * (tr - tr.mean(0))).sum(0) / ((t - t.mean()) ** 2).sum()
        temp = ((m * v * v).sum((1, 2)) / (3 * n * KB)).mean().item()
        row = {
            "rms_meV_per_atom": 1e3 * tr.pow(2).mean().sqrt().item(),
            "max_meV_per_atom": 1e3 * tr.abs().max().item(),
            "drift_meV_per_atom_ps_median": 1e3 * slope.abs().median().item(),
            "drift_meV_per_atom_ps_max": 1e3 * slope.abs().max().item(),
            "final_T_K": temp,
            "finite": bool(torch.isfinite(tr).all()),
        }
        res[f"C{s}_dt{dt_fs}"] = row
        print(f"C{s} dt={dt_fs} fs, {steps} steps, {x0.shape[0]} trajectories:", json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
res["fallbacks"] = pot.fallbacks
print("pruned-graph fallbacks", pot.fallbacks, "of", pot.calls)
(Path(__file__).parent / "runs" / a.run / "nve.json").write_text(json.dumps(res, indent=1))
