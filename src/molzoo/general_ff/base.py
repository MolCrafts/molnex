"""One fixed-topology force field. Coordinates never enter parameter generation."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from . import chemistry, encoder, graph, packing, physics, readout, tables, vdw
from .precision import full_precision
from .validation import ELEMENTS, require

SCHEMA = "molnex.general_ff.base.1"


def torsion_coefficients(prior, amplitudes, activation):
    """A bounded monotone map shared by every harmonic and every proper path.

    At activation zero the prior and local slope are unchanged. The fifth-order
    term increases the reachable range of large priors without a motif switch.
    """
    strength = (prior / (3 * amplitudes)).pow(4)
    return (
        prior
        + amplitudes * activation
        + prior.abs() * (strength / (1 + strength)) * activation.pow(5)
    )


class BaseModel:
    """A single immutable-in-use graph encoder, valence readout and pair table."""

    def __init__(self, path: Path, *, sha256: str):
        path = Path(path)
        blob = path.read_bytes()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        require(self.sha256 == sha256, "Base model integrity check failed")
        raw = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        require(
            type(raw) is dict
            and set(raw) == {"schema", "elements", "encoder", "readout", "lj", "support"}
            and raw["schema"] == SCHEMA
            and tuple(raw["elements"]) == ELEMENTS,
            "Unexpected base model",
        )
        for group, dtype in (("encoder", torch.float64), ("readout", torch.float32)):
            require(
                isinstance(raw[group], dict)
                and all(
                    isinstance(a, torch.Tensor) and a.dtype == dtype and torch.isfinite(a).all()
                    for a in raw[group].values()
                ),
                "Nonfinite or incompatible network",
            )
        self._encoder = encoder.PointEncoder(ELEMENTS, raw["encoder"])
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            net = readout.Readout(64)
        net.load_state_dict(raw["readout"], strict=True, assign=True)
        self._net = net.eval().requires_grad_(False)
        self.n_parameters = self._encoder.size + sum(p.numel() for p in net.parameters())
        require(self.n_parameters == 1276811, "Unexpected parameter count")
        self._lj = raw["lj"].numpy()
        self._support = raw["support"]
        require(
            self._lj.shape == (len(vdw.NAMES), 2)
            and self._lj.dtype == np.float64
            and np.isfinite(self._lj).all()
            and (self._lj > 0.0).all()
            and set(self._support) == set(vdw.NAMES)
            and all(type(v) is int and v >= 0 for v in self._support.values()),
            "Invalid Lennard-Jones data",
        )

    @torch.inference_mode()
    def predict(self, smiles: str):
        """Return map-ordered SMILES, a MolPy-derived graph and a flat coefficient vector."""
        text, mol = chemistry.prepare(smiles)
        features = chemistry.features(mol)
        partition = mp.core.AtomPartition(mp.perceive.perceive_chemical_classes(mol))
        features["equivalent"] = np.asarray(partition.indices, dtype=np.int64)
        with full_precision(torch.float32):
            state = next(encoder.encode(self._encoder, [mol], features=[features]))
            g = graph.build(mol, state, self._lj, node=features["node"])
            inputs = packing.single(g.inputs(), torch.float32)
            terms, raw = self._net(*inputs)
            proper = torsion_coefficients(inputs[9], self._net.amplitudes, raw[2])
            terms = (terms[0], terms[1], proper, terms[3])
            coeff = readout.vector(terms).double().numpy()
        require(
            coeff.shape == (g.width,) and np.isfinite(coeff).all(), "Invalid valence coefficients"
        )
        return text, g, coeff

    def compile(self, templates):
        """Build one static force-field table, reusing the same weights for all species."""
        require(isinstance(templates, dict) and templates, "Expected a name-to-SMILES mapping")
        result = tables.header("internal", self.sha256)
        for name, s in templates.items():
            require(isinstance(name, str) and name.strip(), "Missing molecule name")
            text, g, c = self.predict(s)
            row = tables.Template(text, g, self._support).row(g, c, physics.INTERNAL, {})
            result["templates"][name] = row
        return result
