"""Per-axis zero-mean profiles, sampled barriers and generalized forces. No fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from torsion_scan import common as c

GEOMETRY = "828720bce473720653e3afeafb3bc453870d1f84695800380d8a2b60408c9006"
PILOT = "cf84deff0a7269f2b246bc0f3031da34e67449d233f4f4fc043c613e105cc199"
EXTERNAL = "81a3c5f0725e6a9becb40ed1f40f9629c25e6b708b92564c77263dcfdae68bf4"
HERE = Path(__file__).resolve().parent
FIELDS = ("P2", "S2", "P0", "P1", "S1", "off14")
METHODS = (*FIELDS, "host", "ff", "pol", "host_ff", "host_pol")
MEASURES = ("energy_mae", "energy_rmse", "torque_mae", "barrier_mae")


def reference(root, systems, tokens):
    pilot = c.read(root / "evidence/pilot.json", PILOT)
    header = pilot["header"]
    c.require(
        header["source"] == c.digest(HERE / "quantum.py")
        and header["design"] == GEOMETRY
        and pilot["passed"]
        and pilot["error"] < 0.01,
        "Wrong CPU reference or gradient",
    )
    tasks = [(k, j) for j in range(26) for k in c.PATHS]
    raw = {k: {} for k in c.PATHS}
    c.require(len(tokens) == len(set(tokens)) == 2, "Need both CPU jobs")
    for w, token in enumerate(tokens):
        worker = c.read(root / "records" / f"worker-2-{w}.json", token)
        names = tasks[w::2]
        c.require(
            worker["pilot"] == PILOT
            and worker["worker"] == w
            and worker["count"] == 2
            and set(worker["files"]) == {f"{k}-{j:02d}.json" for k, j in names},
            "Wrong job membership",
        )
        for k, j in names:
            name = f"{k}-{j:02d}.json"
            rec = c.read(root / "qm" / name, worker["files"][name])
            z = rec["point"]
            c.require(
                rec["header"] == header
                and rec["scan"] == k
                and z["index"] == j
                and z["cycles"] <= 80
                and z["net"] < 0.002
                and z["electron_error"] < 1.0e-7
                and 0 < z["grid"]
                and 0 < z["nlc"]
                and z["energy_kcal_mol"] == z["energy"] * header["hartree_to_kcal_mol"],
                "Incomplete quantum reference",
            )
            if k == "ethanol-CO" and j in c.AUX:
                c.require(pilot["points"][c.AUX.index(j)] == z, "Changed pilot")
            raw[k][j] = z
    points = [z for rows in raw.values() for z in rows.values()]
    checks = {k: max(z[k] for z in points) for k in ("cycles", "net", "electron_error")}
    checks["seconds"] = sum(z["wall"] for z in points)
    c.require(len(points) == 130, "Missing gradients")
    refs = {}
    for k, rows in raw.items():
        e = np.array([rows[j]["energy_kcal_mol"] for j in range(26)])
        t = np.array([rows[j]["torque"] for j in range(26)])
        f = np.array([rows[j]["force"] for j in range(26)])
        projection = c.project(systems[k], systems[k]["xyz"], f)
        np.testing.assert_allclose(t, projection, atol=1.0e-10, rtol=0)
        c.require(
            c.diff(e, t) < 0.01 and np.max(np.linalg.norm(f.sum(1), axis=1)) < 0.002,
            ("Bad projection", k, c.diff(e, t)),
        )
        refs[k] = dict(energy=e.tolist(), torque=t.tolist(), projection=c.diff(e, t))
    checks["projection"] = max(r["projection"] for r in refs.values())
    return refs, checks, header


def scores(row, ref):
    x = np.asarray(row["energy"], float)
    y = np.asarray(row["torque"], float)
    c.require(
        x.shape == y.shape == (26,) and np.isfinite([x, y]).all() and c.diff(x, y) < 0.01,
        "Changed force units or missing samples",
    )
    # Keep the two derivative probes out of every mean, curve and barrier.
    e, t = x[:24], y[:24]
    r = np.array(ref["energy"][:24])
    u = np.array(ref["torque"][:24])
    e = e - e.mean()
    r = r - r.mean()
    delta = e - r
    rms = float(np.sqrt((delta**2).mean()))
    barrier = float(np.ptp(e))
    gap = barrier - float(np.ptp(r))
    return dict(
        energy_mae=float(abs(delta).mean()),
        energy_rmse=rms,
        torque_mae=float(abs(t - u).mean()),
        barrier=barrier,
        barrier_delta=gap,
        barrier_mae=abs(gap),
        amplitude=float(abs(t).max()),
        energy=e.tolist(),
        torque=t.tolist(),
        projection=c.diff(x, y),
    )


def plus(a, b):
    return {k: (np.array(a[k]) + np.array(b[k])).tolist() for k in ("energy", "torque")}


def measure(systems, native, other, ref):
    profiles = {}
    for k in c.PATHS:
        name = k.split("-")[0]
        local = {m: native[f"{name}-{m}"]["cases"][k] for m in FIELDS}
        host = local["P2"]["host"]
        c.require(all(v["host"] == host for v in local.values()), "Changed host terms")
        models = dict(local, host=host)
        for m in ("ff", "pol"):
            p = other[k][m]
            models[m] = p["full"]
            models["host_" + m] = plus(host, p["nonbonded"])
            for col in ("energy", "torque"):
                np.testing.assert_allclose(
                    p["full"][col], plus(p["bonded"], p["nonbonded"])[col], rtol=0, atol=1.0e-9
                )
        for row in models.values():
            if "force" in row:
                check = c.project(systems[k], systems[k]["xyz"], row["force"])
                np.testing.assert_allclose(check, row["torque"], atol=1.0e-10, rtol=0)
        profiles[k] = {
            "qm": scores(ref[k], ref[k]),
            **{m: scores(models[m], ref[k]) for m in METHODS},
        }
    macro = {
        m: {f: float(np.mean([axis[m][f] for axis in profiles.values()])) for f in MEASURES}
        for m in METHODS
    }
    return profiles, macro


def run(a):
    r = a.root / "records"
    systems = c.design(a.root, GEOMETRY)["systems"]
    native = c.read(r / "native.json", a.native)
    other = c.read(r / "external.json", EXTERNAL)
    c.require(
        other["source"] == c.digest(HERE / "external.py")
        and native["code"] == c.digest(HERE / "audit.py")
        and not native["pilot"]
        and len(native["records"]) == 24
        and native["geometry"] == other["geometry"] == GEOMETRY,
        "Changed force-field checks",
    )
    refs, qc, header = reference(a.root, systems, a.tokens)
    print("DFT", qc, flush=True)
    profiles, macro = measure(systems, native["records"], other["results"], refs)
    checks = {
        k: max(row["checks"][k] for row in native["records"].values())
        for k in next(iter(native["records"].values()))["checks"]
    }
    checks["projection"] = max(
        z["projection"] for row in native["records"].values() for z in row["cases"].values()
    )
    print("Native", checks)
    for m, v in macro.items():
        print(m, *[round(v[k], 5) for k in MEASURES])
    print(
        c.save(
            r / "scores.json",
            dict(
                program=c.digest(__file__),
                spec=c.SPEC,
                design=GEOMETRY,
                external=EXTERNAL,
                workers=a.tokens,
                pilot=PILOT,
                method=header,
                native=a.native,
                quantum_checks=qc,
                native_checks=checks,
                profiles=profiles,
                macro=macro,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("native")
    p.add_argument("tokens", nargs=2)
    run(p.parse_args())
