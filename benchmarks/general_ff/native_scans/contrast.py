"""Compare signed native energies with 50 references and bound radial-only corrections."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save

DIRECTION = "d9bdc18527ef8129663bc1df817e73049770de5cbea9ed68a081dd70d1b0c5b6"
DESIGN = "95c53fece9cb7aba9f17f54f4c25c0bc77ad77e85c44463f3d03773c9fdf3d32"
FF = "5126cb2e0d7790e00d9bf29d4edfbf10cb107f2ca187d53e78548675a7fa38f9"
REPLAY = "8f6f746fdffee47d77563cd5ffaef9b35b849cb117dd365c4e1017710f3b15da"
SPEC = "ca0f0648c96632a5b282053bf54f350dcb31125bc2c23d7e31b0dd0a3412f739"
METHODS = ("s0", "p0", "s1", "p1", "s2", "p2")
DIST = (2.5, 2.9, 3.3, 3.9, 5.0)
ANGLES = (180, 130)


def metric(y, p, names):
    y, p = np.asarray(y), np.asarray(p)
    if (
        not y.size
        or y.shape != p.shape
        or not (np.isfinite(y).all() and np.isfinite(p).all())
        or len(names) != y.size
    ):
        raise ValueError("Incomplete values")
    e = (p - y).ravel()
    z = int(np.argmax(np.abs(e)))
    return dict(
        count=len(e),
        mae=float(np.mean(abs(e))),
        bias=float(np.mean(e)),
        sign_errors=int(np.count_nonzero(np.sign(y) != np.sign(p))),
        max_error=float(abs(e[z])),
        worst=names[z],
        at_worst=[float(y.flat[z]), float(p.flat[z])],
    )


def bounds(errors, elements):
    """Separate ideal per-pair and ideal element-specific corrections at each r."""
    e = np.asarray(errors, dtype=float)
    z = np.asarray(elements)
    if (
        e.ndim != 3
        or e.shape[1] != 2
        or z.shape != (len(e),)
        or not e.size
        or not np.isfinite(e).all()
    ):
        raise ValueError("Expected complete paired angles")
    common = e.mean(axis=1)
    half = (e[:, 0] - e[:, 1]) / 2
    np.testing.assert_allclose(
        np.mean(abs(e), axis=1), np.maximum(abs(common), abs(half)), rtol=1e-14, atol=1e-14
    )
    locked = float(np.mean(abs(half)))
    mae = float(np.mean(abs(e)))
    remaining = 0.0
    for element in np.unique(z):
        sub = e[z == element]
        remaining += float(np.sum(abs(sub - np.median(sub, axis=(0, 1), keepdims=True))))
    shared = remaining / e.size
    if not (locked - 1e-11 <= shared <= mae + 1e-11):
        raise ValueError("Invalid ordering")
    return dict(
        ideal_pair=locked,
        ideal_element=shared,
        locked_fraction=locked / mae if mae else None,
        mean_absolute_midpoint=float(np.mean(abs(common))),
        max_gain_pair=max(0.0, mae - locked),
        max_gain_element=max(0.0, mae - shared),
    )


def report(ids, elements, dist, y, p):
    if np.shape(y) != (len(ids), 2, len(dist)) or np.shape(p) != np.shape(y):
        raise ValueError("Incomplete poses")
    rows = [f"{k}/{a}/{d:.2f}" for k in ids for a in ANGLES for d in dist]
    dirs = [f"{k}/{d:.2f}" for k in ids for d in dist]
    result = dict(
        energy=metric(y, p, rows),
        direction=metric(y[:, 0] - y[:, 1], p[:, 0] - p[:, 1], dirs),
        bounds=bounds(p - y, elements),
    )
    for j, a in enumerate(ANGLES):
        result[str(a)] = metric(y[:, j], p[:, j], dirs)
    np.testing.assert_allclose(
        result["bounds"]["ideal_pair"] * 2, result["direction"]["mae"], rtol=1e-13, atol=1e-13
    )
    return result


def groups(records, references, predictions):
    n = len(records)
    ids = np.array([r["key"] for r in records])
    elements = np.array([r["element"] for r in records])
    fam = np.array([r["family"] for r in records])
    if len(set(ids)) != n or not n:
        raise ValueError("Duplicate or missing identity")
    y = np.asarray(references, dtype=float).reshape(n, 2, 5)
    p = np.asarray(predictions, dtype=float).reshape(n, 2, 5)
    out = {}

    def add(name, mask, d=slice(None)):
        out[name] = report(ids[mask], elements[mask], DIST[d], y[mask, :, d], p[mask, :, d])

    all_pairs = np.ones(n, dtype=bool)
    add("all", all_pairs)
    for f in np.unique(fam):
        add(f"family{f}", fam == f)
    for element in np.unique(elements):
        add(element, elements == element)
    for j, r in enumerate(DIST):
        idx = slice(j, j + 1)
        add(f"{r:.2f}", all_pairs, idx)
        for element in np.unique(elements):
            add(f"{element}/{r:.2f}", elements == element, idx)
    return out


def check_order(record):
    if [(p["angle"], p["distance"]) for p in record["poses"]] != [
        (a, r) for a in ANGLES for r in DIST
    ]:
        raise ValueError("Changed scan grid")


def join(records, reference, native, official, proof):
    expected = {r["key"] for r in records}
    if len(expected) != len(records) or any(
        set(t) != expected for t in (reference, native, official, proof)
    ):
        raise ValueError("Changed panel")
    rows = []
    for r in records:
        check_order(r)
        k = r["key"]
        q = reference[k]
        ff = official[k]
        for item in q, ff:
            if item["identity"] != r["identity"] or item["role"] != r["role"]:
                raise ValueError("Wrong partition or pair")
        if set(native[k]) != set(METHODS) or np.shape(ff["values"]) != (10, 4):
            raise ValueError("Incomplete native methods")
        observed = dict(qm=q["values"], byteff26=[t[0] for t in ff["values"]], **native[k])
        if any(np.shape(t) != (10,) or not np.isfinite(t).all() for t in observed.values()):
            raise ValueError("Incorrect scan length or nonfinite")
        for j, pose in enumerate(r["poses"]):
            rows.append(
                dict(
                    key=k,
                    identity=r["identity"],
                    role=r["role"],
                    element=r["element"],
                    family=r["family"],
                    angle=pose["angle"],
                    distance=pose["distance"],
                    **{m: t[j] for m, t in observed.items()},
                )
            )
    return rows


def summarize(records, rows, roles, methods):
    values = {}
    for role in roles:
        panel = [r for r in records if r["role"] == role]
        subset = [t for t in rows if t["role"] == role]
        if [(t["key"], t["identity"], t["angle"], t["distance"]) for t in subset] != [
            (r["key"], r["identity"], a, d) for r in panel for a in ANGLES for d in DIST
        ]:
            raise ValueError("Row misalignment")
        y = [t["qm"] for t in subset]
        values[role] = {}
        for m in methods:
            out = groups(panel, y, [t[m] for t in subset])
            values[role][m] = out
            q = out["all"]
            print(
                role,
                m,
                *(
                    round(a, 5)
                    for a in (
                        q["energy"]["mae"],
                        q["direction"]["mae"],
                        q["bounds"]["ideal_pair"],
                        q["bounds"]["ideal_element"],
                    )
                ),
                flush=True,
            )
    return values


def write(file, rows):
    with file.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return digest(file)


def compare(root, base, baseline, quantum):
    if digest(root / "evidence/direction.md") != DIRECTION:
        raise ValueError("Unknown scope")
    records = [
        r
        for r in read(base / "records/design.json", DESIGN)["records"]
        if r["role"] in ("fit", "dev")
    ]
    done = read(base / "evidence/complete.json", quantum)
    reference = read(base / "records/development.json", done["development"])
    native = read(root / "evidence/development.json", baseline)
    ff = read(root / "records/ff26.json", FF)
    proof = read(root / "evidence/ff-development.json", REPLAY)
    if (
        done["source"] != DESIGN
        or done["stats"]["counts"] != {"fit": 320, "dev": 160, "confirm": 160}
        or native["design"] != DESIGN
        or not native["passed"]
        or native["frames"] != 2880
        or native["spec"] != SPEC
        or ff["spec"] != SPEC
        or ff["design"] != DESIGN
        or proof["source"] != FF
        or max(proof["maximum"].values()) > 1e-5
        or [sum(r["role"] == k for r in records) for k in ("fit", "dev")] != [32, 16]
    ):
        raise ValueError("Unverified outputs")
    rows = join(records, reference, native["values"], ff["records"], proof["records"])
    values = summarize(records, rows, ("fit", "dev"), ("byteff26", *METHODS))
    checksum = write(root / "records/development.csv", rows)
    print(
        save(
            root / "evidence/contrast.json",
            dict(
                scope=DIRECTION,
                design=DESIGN,
                source=digest(Path(__file__)),
                baseline=baseline,
                reference=quantum,
                official=FF,
                replay=REPLAY,
                data=checksum,
                values=values,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("baseline")
    p.add_argument("quantum")
    compare(**vars(p.parse_args()))
