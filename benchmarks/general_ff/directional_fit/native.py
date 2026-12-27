"""Project the two small directional parameter rows into ordinary LAMMPS coefficients."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from angle_native import morse, triplet
from nonbonded.identity import digest, read

PROTOCOL = "1aec51481267d5aea5c7ed5b89f1e5704d4060d1aa7732a200323bf98e736afd"
BASE = "52fe406f408a887013dd9cb876c28791f33dcb84ec6d68d609f7ec1889c07b8c"
POWERS = (4, 8, 16, 32)
NAMES = tuple(f"{kind}_{n}" for kind in ("element", "graph") for n in POWERS)
ELEMENTS = ("Br", "I")


def site(row, params):
    groups = params["molecules"]
    left, right = groups["left"], groups["right"]
    original = dict(row, poses=row["poses"][:10])
    indices = triplet.find(original, left, right)
    if (
        tuple(row["triplet"]) != indices
        or params["profile"] != "gas14"
        or params["settings"]
        != dict(penetration=True, permanent_rank=2, polarization=True, short_range="27A")
        or left["net"]
        or right["net"]
    ):
        raise ValueError("Not a supported P2 pair")
    _, ix, ip = indices
    qx, qp = float(left["q"][ix]), float(right["q"][ip - row["n"]])
    if not all(map(math.isfinite, [qx, qp])):
        raise ValueError("Invalid site charges")
    return qx, qp


def coefficients(element, charges, arm, weights):
    """No pair geometry, pose, identity or reference label is an input to the readout."""
    if arm not in NAMES:
        raise ValueError("Unrecognized directional readout")
    el = ELEMENTS.index(element)
    q0 = (-0.14, -0.10)[el]
    qx, qp = charges
    if not all(map(math.isfinite, charges)):
        raise ValueError("Invalid charges")
    x = math.tanh((qx - q0) / 0.08)
    p = math.tanh((qp - 0.02) / 0.04)
    kind, degree = arm.split("_")
    w = np.array(weights, dtype=float)
    if w.shape != (8,) or not np.isfinite(w).all() or (kind == "element" and np.any(w[4:] != 0)):
        raise ValueError("Wrong branch or weights")
    a, u, c, b, ax, ap, ux, up = map(float, w)

    def sigmoid(t):
        return 1 / (1 + math.exp(-t)) if t >= 0 else math.exp(t) / (1 + math.exp(t))

    def gate(z, zx, zp):
        return z + 0.5 * (x * math.tanh(zx) + p * math.tanh(zp))

    amplitude = 96 * sigmoid(gate(a, ax, ap) - 2.5)
    attractive = 96 * sigmoid(gate(u, ux, up) - 2.5)
    alpha = 1 + 2.6 * sigmoid(c - 0.5)
    beta = alpha + 0.05 + 1.75 * sigmoid(b - 1.25)
    s = math.exp(-alpha)
    depth = attractive / (s * (2 - s))
    if not 0 < amplitude < 96 or not 0 < attractive < 96 or not 1 < alpha < beta < 5.4:
        raise ValueError("Saturated or invalid exponent")
    return dict(
        amplitude=amplitude,
        beta=beta,
        depth=depth,
        alpha=alpha,
        center=(3.45, 3.65)[el],
        power=int(degree),
    )


def values(c):
    return tuple(c[k] for k in ("depth", "alpha", "center", "power"))


def attach(script, row, c):
    if c is None:
        return script
    indices = tuple(i + 1 for i in row["triplet"])
    _, x, p = indices
    if x > row["n"] or p <= row["n"] or " born " in script:
        raise ValueError("Invalid native repulsion")
    coords = [q["x"] for q in row["poses"]]
    lines = morse.attach(script, indices, coords, values(c)).splitlines()
    (j,) = [i for i, t in enumerate(lines) if t.startswith("pair_style hybrid/overlay ")]
    lines[j] += " born 17.0"
    k = max(i for i, r in enumerate(lines) if r.startswith("pair_coeff "))
    lines.insert(
        k + 1, f"pair_coeff {x} {p} born {c['amplitude']:.17g} {1 / c['beta']:.17g} 2.5 0 0"
    )
    return "\n".join(lines) + "\n"


def probe(name):
    """Fixed, nonzero trial coefficients independent of any of the labels."""
    w = np.random.default_rng(137).uniform(-0.65, 0.65, (2, len(NAMES), 8))
    w[:, :4, 4:] = 0
    return w[:, NAMES.index(name)]


def load_source(source, row, record):
    if (
        row["identity"] != record["identity"]
        or row["role"] != record["role"]
        or row["triplet"] != record["triplet"]
        or row["n"] != record["n"]
    ):
        raise ValueError("Modified split or identity")
    item = record["p2"]
    plan = read(source / "scan/scan.json", item["scan"])
    info = read(source / "first/inference.json", plan["source"])
    deck = read(source / "first/deck.json", info["deck"])
    params = read(source / "first/parameters.json", deck["parameters"])
    if (
        digest(source / "observed.npz") != item["arrays"]
        or item["parameters"] != deck["parameters"]
        or any(digest(source / "scan" / k) != h for k, h in plan["files"].items())
        or plan["frames"] != len(row["poses"])
        or plan["network_calls_per_frame"]
        or deck["taper"] != 14
        or deck["steps"]
    ):
        raise ValueError("Changed P2 deck")
    q = site(row, params)
    with np.load(source / "observed.npz", allow_pickle=False) as f:
        base = dict(f)
    np.testing.assert_allclose(base["x"], [p["x"] for p in row["poses"]], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(base["energy"], item["values"])
    return plan, q, base


def validate_morse():
    if (
        digest(Path(morse.__file__))
        != "38ecc86c22b83b02105a312cac9a16f6d3acc28987743dc387f5cff445c8a4a1"
    ):
        raise ValueError("Morse operator changed")
