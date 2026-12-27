"""C1 (formaldehyde+methanol) / C5 (methanol dimer) RHF/6-31G* development data.

Source: ``physics-mlip/.../scaling-5090/data`` (8,192 train, 1,024 dev, 1,024
stress pairs; eV, eV/Å, Å). Energies are already relative to the fragment
constants, so a model needs no atomic reference energy.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

ROOT = Path(
    os.environ.get(
        "DIMER_DATA",
        "/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/scaling-5090/data",
    )
)
SYSTEMS = (1, 5)


def load(split: str, system: int, device="cpu", dtype=torch.float32) -> dict:
    root = Path(__file__).parent / "test" if split == "test" else ROOT  # "test": see build_test.py
    d = np.load(root / f"{split}-{system}.npz")
    out = {
        "z": torch.as_tensor(d["z"], dtype=torch.long, device=device),
        "frag": torch.as_tensor(d["frag"], dtype=torch.long, device=device),
        "x": torch.as_tensor(d["x"], dtype=dtype, device=device),
        "E": torch.as_tensor(d["E"], dtype=torch.float64, device=device),
        "F": torch.as_tensor(d["F"], dtype=torch.float64, device=device),
        "strong": torch.as_tensor(d["strong"], dtype=torch.bool, device=device),
    }
    for k in ("EI", "FI", "rho"):
        if k in d.files:
            out[k] = torch.as_tensor(d[k], dtype=torch.float64, device=device)
    return out


#: Species codes of the chemical roles, per molecule in its fixed atom order.
#: Formaldehyde C, O, H, H and methanol C, O, three methyl H, hydroxyl H. The
#: codes are arbitrary distinct integers (not nuclear charges): the bonding is
#: fixed, so a methyl H and a hydroxyl H never exchange.
ROLES = {4: [5, 9, 3, 3], 6: [6, 8, 2, 2, 2, 1]}
ROLES[10] = ROLES[4] + ROLES[6]
ROLES[12] = ROLES[6] + ROLES[6]
ROLE_CODES = [1, 2, 3, 5, 6, 8, 9]


def roles(z: torch.Tensor) -> torch.Tensor:
    """Role codes of one frame of a known system (4, 6, 10 or 12 atoms)."""
    code = torch.tensor(ROLES[z.numel()], dtype=z.dtype, device=z.device)
    nuclear = torch.tensor([0, 1, 1, 1, 0, 6, 6, 0, 8, 8], dtype=z.dtype, device=z.device)
    assert torch.equal(nuclear[code], z), "atom order does not match the fixed topology"
    return code


class Framer:
    """Static-shape batch builder: every ordered intra-graph pair, fixed ``B``.

    With ``typed`` the species are the chemical roles of :data:`ROLES`.
    """

    def __init__(self, z: torch.Tensor, frag: torch.Tensor | None = None, typed: bool = False):
        z = roles(z) if typed else z
        self.z = z
        if frag is None and z.numel() in (10, 12):  # the two dimers: first molecule 0, second 1
            frag = (torch.arange(z.numel(), device=z.device) >= (4 if z.numel() == 10 else 6)).long()
        self.frag = frag
        self.n = z.numel()
        self._cache: dict[int, tuple] = {}

    def _static(self, b: int):
        if b not in self._cache:
            n, dev = self.n, self.z.device
            i, j = torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing="ij")
            keep = i != j
            src, dst = i[keep], j[keep]
            off = (torch.arange(b, device=dev) * n)[:, None]
            pair = torch.stack([(src[None] + off).reshape(-1), (dst[None] + off).reshape(-1)], 1)
            batch = torch.arange(b, device=dev).repeat_interleave(n)
            self._cache[b] = (pair, batch, self.z.repeat(b), torch.full((b,), n, device=dev))
        return self._cache[b]

    def __call__(self, x: torch.Tensor) -> TensorDict:
        b = x.shape[0]
        pair, batch, z, num = self._static(b)
        pos = x.reshape(-1, 3)
        diff = pos[pair[:, 1]] - pos[pair[:, 0]]
        atoms = TensorDict(Z=z, pos=pos, batch=batch, batch_size=[b * self.n])
        if self.frag is not None:
            atoms["frag"] = self.frag.repeat(b)
        return TensorDict(
            atoms=atoms,
            pairs=TensorDict(pair_index=pair, pair_diff=diff, pair_dist=diff.norm(dim=-1), batch_size=[pair.shape[0]]),
            graphs=TensorDict(num_atoms=num, batch_size=[b]),
            batch_size=[],
        )


def train_stats(dtype=torch.float64):
    """Per-atom energy mean [eV] and force RMS [eV/Å] over the training set."""
    e, n, f2, nf = 0.0, 0, 0.0, 0
    for s in SYSTEMS:
        d = load("train", s)
        e += d["E"].sum().item()
        n += d["E"].numel() * d["z"].numel()
        f2 += (d["F"] ** 2).sum().item()
        nf += d["F"].numel()
    return e / n, (f2 / nf) ** 0.5


def streams(device="cpu", *, pool=False, mono=False, limit=0, dtype=torch.float32) -> dict:
    """Training streams keyed ``C1``/``C5`` (dimers) and ``A1``/``MeOH`` (in-place monomers).

    Each stream is ``{z, x, E, F, w}`` with one fixed atom order; ``w`` is the
    stream's loss weight (1 for dimers, set by the caller for monomers).
    """
    root = Path(__file__).parent / "pool" if pool else ROOT
    raw = {s: np.load(root / f"train-{s}.npz") for s in SYSTEMS}
    t = lambda v, dt=dtype: torch.as_tensor(np.asarray(v)[: limit or None], dtype=dt, device=device)
    z = lambda v: torch.as_tensor(v, dtype=torch.long, device=device)
    out = {f"C{s}": dict(z=z(d["z"]), x=t(d["x"]), E=t(d["E"], torch.float64), F=t(d["F"], torch.float64), w=1.0) for s, d in raw.items()}
    if mono:
        d1, d5 = raw[1], raw[5]
        out["A1"] = dict(z=z(d1["z"][:4]), x=t(d1["x"][:, :4]), E=t(d1["EA"], torch.float64), F=t(d1["FA"], torch.float64), w=1.0)
        cat = lambda *v: torch.cat(v)
        out["MeOH"] = dict(
            z=z(d1["z"][4:]),
            x=cat(t(d1["x"][:, 4:]), t(d5["x"][:, :6]), t(d5["x"][:, 6:])),
            E=cat(t(d1["EB"], torch.float64), t(d5["EA"], torch.float64), t(d5["EB"], torch.float64)),
            F=cat(t(d1["FB"], torch.float64), t(d5["FA"], torch.float64), t(d5["FB"], torch.float64)),
            w=1.0,
        )
    if "D" in raw[1].files:  # dipoles [e Å] of the pool: dimer, and each in-place monomer
        for sys, d in raw.items():
            out[f"C{sys}"]["D"] = t(d["D"])
        if mono:
            out["A1"]["D"] = t(d1["DA"])
            out["MeOH"]["D"] = cat(t(d1["DB"]), t(d5["DA"]), t(d5["DB"]))
    return out
