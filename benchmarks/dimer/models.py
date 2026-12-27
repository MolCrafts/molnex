"""Model factory for the dimer benchmark. Every model maps a frame to
``graphs.energy`` (eV) and ``atoms.forces`` (eV/Å)."""

from __future__ import annotations

import torch

from data import ROLE_CODES

ELEMENTS = [1, 6, 8]


def build(kind: str, cfg: dict, *, shift: float, scale: float, dtype: torch.dtype = torch.float32, wrt=("atoms.pos",)) -> torch.nn.Module:
    if kind == "mace":
        from molzoo.mace.potential import MaceOff
        from molzoo.mace.spec import MACEOffSpec

        kw = dict(r_max=5.0, l_max=2, num_features=32, max_hidden_l=1, correlation=3, avg_num_neighbors=9.0)
        kw.update(cfg)
        # "roles": species are the chemical roles of data.ROLES instead of the elements
        elements = ROLE_CODES if kw.pop("roles", False) else ELEMENTS
        spec = MACEOffSpec(atomic_numbers=elements, atomic_energies=[0.0] * len(elements), shift=shift, scale=scale, **kw)
        return MaceOff(spec, wrt=wrt, dtype=dtype, energy_dtype=dtype)
    if kind == "anchor":
        from anchor import Anchor

        return Anchor(scale=scale, dtype=dtype, wrt=wrt, **cfg)
    if kind == "overlap":
        from overlap import Overlap

        cfg = {k: v for k, v in cfg.items() if k != "roles"}
        return Overlap(scale=scale, dtype=dtype, wrt=wrt, **cfg)
    if kind == "seam":
        from seam import Seam

        return Seam(scale=scale, dtype=dtype, wrt=wrt, **cfg)  # "roles" selects the per-role width priors
    if kind == "seam2":
        from seam2 import Seam2

        return Seam2(scale=scale, dtype=dtype, wrt=wrt, **cfg)
    raise ValueError(kind)
