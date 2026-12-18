"""Draw a balanced, held-out geometry-only set before model inference or QM."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import axes
import chemistry
import scaffold_registry as registry
import scaffold_spice as spice
from deformation import frozen
from field_response.common import require
from nitrogen_transfer import selection
from nonbonded.identity import digest, read, save
from permanent_export import coordinates
from predict import axes_for
from production.alternate import qualify
from pyramidal import catalog

SPEC = "80fda28176700412cd6fb844892d186d284dad87fbf1233034dcc8adedb6690f"
SPICE = "63309d803d5b550652b475c386168e2bd2673bb42939e8ee3670a33bbac676a3"
EARLY = "12dc30bd4c8a5ab905417448e71f2037d0d39c601c9e2668ac26576c51a62365"
NITROGEN = "385e91aa6ba244bf14fc39af76d20c8ff341cf088222173ea877790bf36639dd"
NETS = (-1, 0, 1)
LIMIT = 64


def exclude(a):
    blocked = selection.prior(a.old, a.base)
    dev = read(a.dev / "records/roster.json", SPICE)
    # Registered IDs alone cannot recover every entry of the old exclusion list.
    groups = spice.index()
    require(
        registry.project(r["group"] for r in dev["records"]) <= groups.keys(),
        "Incomplete SPICE exclusion index",
    )
    blocked.update(groups)
    blocked.update(
        chemistry.group_key(chemistry.mapped_mol(t["smiles"]))
        for t in read(a.early, EARLY)["templates"]
    )
    blocked.update(registry.native(t["group"]) for t in read(a.panel, NITROGEN)["rows"])
    return blocked


def census(data, i, blocked):
    src, path = selection.metadata(data, i)
    pending = []
    with (data / str(i) / "index.csv").open() as h:
        for nrow, (r, s) in enumerate(
            zip(csv.DictReader(h), catalog.lines(data, i), strict=True), 1
        ):
            uid, key, status, q, n = s
            require(uid == r["uuid"], "Mismatched order")
            if q not in NETS or not 19 <= n <= 24 or status not in ("known_held", "new_held"):
                continue
            native = registry.eligible(key, registry.HELD)
            if native is None or native in blocked:
                continue
            require(int(key[:8], 16) / 2**32 >= 0.8, "Fit scaffold")
            rank = sha256(f"general-ff-128|{i}|{key}|{uid}".encode("ascii")).digest()
            pending.append((rank, i, uid, key, q, n, r["mapped_isomeric_smiles"]))
        require(nrow == src["nominations"], "Short index")
    return path, pending


def candidate(r, store):
    _, i, uid, key, q, n, smi = r
    m = chemistry.mapped_mol(smi)
    z = [a["atomic_number"] for a in m.atoms]
    if not 11 <= sum(a > 1 for a in z) <= 13 or not set(z) <= selection.SUPPORTED:
        return None, "size or element"
    if (
        any(a.get("isotope", 0) or a.get("sdf_radical", 0) for a in m.atoms)
        or m.topology().n_components != 1
    ):
        return None, "unsupported graph"
    h = store[i][uid]
    require(
        len(z) == n
        and registry.matches(m, key)
        and chemistry.net_charge(m) == q
        and (sum(z) - q) % 2 == 0
        and h["atomic_numbers"][:, 0].tolist() == z,
        "Atom mapping",
    )
    x = h["coords"][:].astype(float)
    require(x.shape == (n, 3) and np.isfinite(x).all(), "Invalid coordinates")
    x, _ = mp.op.center_points(x)
    bonds = chemistry.features(m)["pairs"].tolist()
    row = dict(shard=i, uid=uid, group=key, net=q, smiles=smi, z=z, x=x.tolist(), bonds=bonds)
    recipe = axes_for(frozen.parse(row))
    if (recipe[:, 0] == axes.THREE).any():
        return None, "three"
    if coordinates.inspect(z, bonds, x):
        return None, "original geometry"
    second = qualify(row)
    if second["reason"] != "eligible":
        return None, second["reason"]
    y = np.asarray(second["x"])
    if coordinates.inspect(z, bonds, y):
        return None, "alternate geometry"
    try:
        for frame in (x, y):
            coordinates.validate_axes(recipe.tolist(), frame)
    except ValueError:
        return None, "axes"
    return dict(
        row, alternate=y.tolist(), rmsd=second["rmsd"], permutations=second["permutations"]
    ), "paired"


def run(a):
    require(digest(a.root / "evidence/spec.md") == SPEC, "Wrong plan")
    blocked = exclude(a)
    print("excluded", len(blocked), flush=True)
    files, pending = zip(*(census(a.data, i, blocked) for i in (6, 7)), strict=True)
    todo = sorted(pending[0] + pending[1])
    print("eligible index", Counter(r[4] for r in todo))
    seen = set()
    candidates = {k: [] for k in NETS}
    reasons = Counter()
    with h5py.File(files[0], "r") as f6, h5py.File(files[1], "r") as f7:
        for r in todo:
            q = r[4]
            if registry.native(r[3]) in seen or len(candidates[q]) == LIMIT:
                continue
            entry, reason = candidate(r, {6: f6, 7: f7})
            reasons[reason] += 1
            if entry:
                seen.add(registry.native(entry["group"]))
                candidates[q].append(entry)
                if len(seen) % 32 == 0:
                    print(len(seen), [len(t) for t in candidates.values()], flush=True)
            if len(seen) == LIMIT * len(NETS):
                break
    n = min(map(len, candidates.values()))
    rows = [r for k in NETS for r in candidates[k][:n]]
    require(
        n >= 32
        and len(rows) == len({t["uid"] for t in rows}) == len({t["group"] for t in rows})
        and not seen.intersection(blocked),
        "Unbalanced or leaked cohorts",
    )
    print(n, reasons)
    print(
        save(
            a.root / "evidence/panel.json",
            dict(
                spec=SPEC,
                program=digest(__file__),
                molpy=mp.__version__,
                blocked=len(blocked),
                eligible=len(todo),
                discard=dict(reasons),
                per_class=n,
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "base", "data", "dev", "early", "panel"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
