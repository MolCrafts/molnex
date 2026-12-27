"""Site priors and bounded adjustments from R1 static charge tables and the covalent graph.

Outputs A, B, C, D use sqrt(kcal/mol), 1/Å, sqrt(kcal/mol) Å³ and Å.
The static prior is a heuristic. It is neither a reference label nor a prediction
of the external comparator. No geometry or parameter from the partner is used.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

import chemistry
from chemistry import features, mapped_mol

# Coarse element scales at initialization. C is the square root of C6.
# The inverse length also uses R1's discretized Slater exponent.
DEFAULTS = {
    1: (12.0, 4.80, 4.1, 0.86),
    6: (61.0, 3.80, 24.0, 1.30),
    7: (77.0, 4.02, 20.0, 1.22),
    8: (98.0, 4.47, 18.0, 1.14),
    9: (115.0, 4.76, 14.0, 1.11),
    15: (114.0, 3.20, 44.0, 1.46),
    16: (118.0, 3.26, 44.0, 1.41),
    17: (126.0, 3.55, 37.0, 1.37),
    35: (137.0, 3.33, 48.0, 1.47),
    53: (157.0, 3.09, 62.0, 1.58),
}
LIMITS = (1.3, 0.32, 0.95, 0.30)
WIDTH = 64


def graph_features(s):
    mol = mapped_mol(s["smiles"])
    if chemistry.numbers(mol) != s["z"] or chemistry.net_charge(mol) != s["net"]:
        raise ValueError("Different graph")
    f = features(mol)
    eq = f["equivalent"]
    q = np.asarray(s["q"])
    delta = np.asarray(s["effective"]) - q
    net = s["net"]
    n = len(q)
    if abs(q.sum() - net) > 1e-10 or abs(delta.sum()) > 1e-10:
        raise ValueError("Changed charge")
    try:
        base = np.asarray([DEFAULTS[z] for z in s["z"]], float)
    except KeyError as exc:
        raise ValueError("Unsupported short-range element") from exc
    k = np.asarray(s["grid"])
    relative = np.log(k / base[:, 1])
    base[:, 1] *= np.exp(0.6 * relative)
    z = np.asarray(s["z"])
    one = np.asarray(z[:, None] == np.array(list(DEFAULTS))[None, :], float)
    deg = chemistry.adjacency(mol).astype(float)
    nbr = deg / np.maximum(1, deg.sum(1, keepdims=True))
    atoms = f["node"][:, 12:]
    vals = np.concatenate(
        [
            one,
            one * q[:, None],
            one * (delta * 3.0)[:, None],
            nbr @ one,
            atoms,
            np.column_stack(
                (
                    q,
                    delta * 3.0,
                    q * q,
                    4.0 * relative,
                    abs(net) * np.ones(n),
                    np.full(n, net),
                    nbr @ q,
                    nbr @ (q * q),
                    nbr @ atoms[:, 0],
                    nbr @ atoms[:, 3],
                    nbr @ atoms[:, 2],
                    np.ones(n),
                )
            ),
        ],
        1,
    )
    # Symmetrize before the nonlinearity, including resonance-equivalent sites.
    sym = mp.core.AtomPartition(eq).averaging_matrix()
    if not np.allclose(sym @ base, base, rtol=0.0, atol=1e-10):
        raise ValueError("Broken R1 equivalence")
    vals = sym @ vals
    if vals.shape != (n, WIDTH) or not np.isfinite(vals).all() or np.max(abs(vals)) > 12.0:
        raise ValueError("Invalid descriptors")
    return vals, base


def parameters(s, weights):
    feat, base = graph_features(s)
    if weights.shape != (WIDTH, 4) or not np.isfinite(weights).all():
        raise ValueError("Wrong readout")
    return base * np.exp(np.tanh(feat @ weights) * np.asarray(LIMITS))


def interaction(a, b, r):
    x = np.sqrt(a[:, 1, None] * b[None, :, 1]) * r
    rep = a[:, 0, None] * b[None, :, 0] * (1.0 + x + x * x / 3.0) * np.exp(-x)
    disp = -a[:, 2, None] * b[None, :, 2] / (r**6 + (a[:, 3, None] + b[None, :, 3]) ** 6)
    return rep, disp
