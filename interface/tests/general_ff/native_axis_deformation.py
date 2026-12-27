"""Force, strain, symmetry and switching checks for one static THREE + MNX129 export."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import native_axis_balance as fixtures142
import native_recovered as engines
import native_three_work as test
from axis_balance import motion, panel, response_labels, response_panel
from deformation_native import codec, validation
from field_response.common import digest, require, save
from native_rank.validation import peak
from permanent_export import topology
from three_axis import export, fixtures, forecast


def validate(rows, tables, result, centers, symmetry, trace):
    x, f, t, w = result
    rel = x - x.mean(axis=1, keepdims=True)
    m = np.einsum("kni,knj->kij", rel, f)
    vir = np.stack([(m[:, a, b] + m[:, b, a]) / 2 for a, b in test.parent.work.COMPONENTS], axis=1)
    errors = dict(net=peak(f.sum(1)), torque=peak(np.cross(rel, f).sum(1)), virial=peak(w - vir))
    errors["equivariance"] = max(peak(f[i, ids] @ r - f[j]) for i, j, ids, r in symmetry)
    errors["invariance"] = max(peak(t[i, 1] - t[j, 1]) for i, j, _, _ in symmetry)
    ids = list(centers.values()) + trace + [s[1] for s in symmetry]
    energies, forces = zip(*(validation.derivatives(rows, tables, x[i]) for i in ids), strict=True)
    errors["energy"] = peak(t[ids, 1] - energies)
    errors["force"] = peak(f[ids] - forces)
    work = []
    for i in centers.values():
        e = t[i + 1 : i + 1 + 2 * (x[i].size + 6), 1]
        minus_grad = (e[1::2] - e[::2]) / (2 * test.STEP)
        work.append((peak(minus_grad[:-6] - f[i].ravel()), peak(minus_grad[-6:] - w[i])))
    errors["atomic_fd"], errors["strain_fd"] = map(float, np.max(work, axis=0))
    for idx in (trace[:5], trace[5:]):
        for v in (t[:, 1], f, w):
            large = max(peak(v[j] - v[idx[2]]) for j in (idx[0], idx[4]))
            small = max(peak(v[j] - v[idx[2]]) for j in (idx[1], idx[3]))
            require(small <= 0.002 * large + 1.0e-9, "Jump on a symmetry plane")
    require(
        all(d < (1.0e-5 if k.endswith("fd") else 1.0e-8) for k, d in errors.items()),
        ("Failed response", errors),
    )
    return errors


def run(a):
    require(digest(a.lmp) == engines.EXTENDED, "Wrong executable")
    models = response_panel.frozen(a.root, a.source)
    seal = response_labels.load(a.root)
    require(response_panel.fingerprints(seal["rows"], models) == seal["predictions"], "Model drift")
    old, values, token = test.load(a.tables, 2)
    control = {k: values["tables"][ref] for k, ref in old.refs.items()}
    original, _, params = models
    templates = {k: forecast.smiles(*v[:2]) for k, v in panel.SPECIES.items()}
    request = fixtures.request(2, ("H2O", "NMe3"))
    request["templates"].update(templates)
    top = topology.decode(request)
    records = {}
    for name in (*templates, "NMe3"):
        poses, centers, sym, trace = fixtures142.probes(name)
        source = [original.get(name, control.get(name)), control["H2O"]]
        rows, tables = zip(*(motion.apply(g, params) for g in source), strict=True)
        for row, g, table in zip(rows, source, tables, strict=True):
            if g is control["H2O"] or g is control["NMe3"]:
                require(row is g and not np.any(table.sites), "Control changed")
        raw = export.native(top, rows, fixtures142.pair(name, 0.0), "graph")
        active = codec.inject(raw, rows, tables)
        for h, skew in ((0.13, True), (-0.40, False)):
            extra = export.native(top, rows, fixtures142.pair(name, h, skew), "graph")
            both = codec.inject(extra, rows, tables)
            require(
                both["system.prm"] == active["system.prm"]
                and both["system.in"] == active["system.in"]
                and both["system.data"].split("MNXdeform\n")[-1]
                == active["system.data"].split("MNXdeform\n")[-1],
                "Pose-dependent table",
            )
        with tempfile.TemporaryDirectory(prefix="native-response-") as work:
            measured, _ = test.parent.native(a.lmp, Path(work, "on"), active, poses)
            errors = validate(rows, tables, measured, centers, sym, trace)
            short = poses[list(centers.values())]
            off, _ = test.parent.native(a.lmp, Path(work, "off"), raw, short)
            energy, force = zip(
                *(validation.derivatives(rows, [None, None], x) for x in short), strict=True
            )
            errors["off"] = max(peak(energy - off[2][:, 1]), peak(force - off[1]))
            require(errors["off"] < 1.0e-8, "Disabled response")
            if name == "NMe3":
                # The sparse rerun has different step numbers. Check all physical columns.
                for j in (0, 1, 2, 3):
                    cols = slice(1, None) if j == 2 else slice(None)
                    np.testing.assert_allclose(
                        measured[j][list(centers.values()), cols],
                        off[j][:, cols],
                        rtol=0,
                        atol=1.0e-9,
                    )
            print(name, len(poses), max(errors.values()), flush=True)
            records[name] = dict(
                errors=errors,
                frames=len(poses),
                control=len(short),
                symmetry=len(sym),
                atomic=short[0].size * len(short),
                strain=len(short) * 6,
            )
    print(
        save(
            a.root / "records/native.json",
            dict(
                lock=response_labels.LOCK,
                source=token,
                engine=engines.EXTENDED,
                validation=digest(validation.__file__),
                program=digest(__file__),
                results=records,
                frames=sum(v["frames"] + v["control"] for v in records.values()),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "tables", "lmp"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
