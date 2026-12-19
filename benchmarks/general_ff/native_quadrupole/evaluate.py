"""Component-preserving diagnostics for all affected separation triplets after table lock."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from medium_contacts import panel
from native_quadrupole import compile_sites as sites
from native_rank import frames, reference
from nonbonded.identity import digest, save
from rank_coulomb import selection
from rigid_force import radial
from split_readout import metrics, predict, score
from split_readout.kernel import checked

PRIOR = "6e356ca41ccc7203109cc06823e2e1a9cc6b2774f252fd64e1c3bea563d9e81e"
HISTORY = "a7009a07401f9653e6203edac2fd956a8b94a1f656e9e898ab24839c84f2d542"
MODES = (*sites.MODES, "legacy")


def run_pair(source, row, x, method):
    tables = {
        name: sites.table(source[row[name]], method if method != "legacy" else "parent")
        for name in ("left", "right")
    }
    n = len(tables["left"]["z"])
    if method == "legacy":
        for data, coords in zip(tables.values(), (x[0, :n], x[0, n:]), strict=True):
            data["frames"] = frames.project(data, coords)
    p = dict(
        settings=selection.settings(2), initial=x[0].tolist(), molecules=tables, profile="gas16"
    )
    energy, f, probe = reference.evaluate(p, x, original=method != "legacy")
    checked(
        probe["rigid"] < 1.0e-10 and not energy[:, 1].any() and abs(f.sum(1)).max() < 1.0e-8,
        "Invalid electrostatic selection",
    )
    right = 0.5 * (f[:, n:].sum(1) - f[:, :n].sum(1))
    return np.column_stack((energy.sum(1), right)), f


def generate(a):
    doc = panel.inputs(a.contacts)
    source, proof = sites.load(a.root, a.pin)
    values = {}
    for phase, total in (("dev", 320), ("confirm", 384)):
        predictions, ids, _ = predict.sealed(a.history, PRIOR, phase)
        choose = []
        units = []
        work = {mode: [] for mode in MODES}
        for j, (i, r) in enumerate(panel.selected(doc, phase, total)):
            checked(
                r["key"] == ids["keys"][j]
                and i == ids["indices"][j]
                and list(ids["names"][j]) == [r["left"], r["right"]],
                "Misaligned triplet",
            )
            if not any(proof[r[k]]["pair"] for k in ("left", "right")):
                continue
            x = panel.cartesian(doc, r, verify=True)
            cases = {name: run_pair(source, r, x, name) for name in MODES}
            parent, forces = cases["parent"]
            # The historical training representation uses the higher-precision
            # conversion only on the spherical penetration + point-charge term.
            # The native engine uses ELECTRIC consistently for all multipoles.
            left, right = (source[r[k]]["parent"] for k in ("left", "right"))
            cp = np.column_stack(
                radial.charge(left, right, *radial.displacement(x, len(left["z"])))
            )
            diff = (1.0 - reference.ELECTRIC / radial.COULOMB) * cp
            saved = predictions["j72"][3 * j : 3 * j + 3]
            units.append([abs(parent - saved).max(), abs(parent + diff - saved).max()])
            np.testing.assert_allclose(parent + diff, saved, atol=1.0e-7, rtol=0)
            np.testing.assert_allclose(parent, cases["legacy"][0], atol=1.0e-8, rtol=0)
            choose.append(j)
            for tag, (v, f) in cases.items():
                change = f - forces
                rms = np.sqrt(np.mean(change**2, axis=(1, 2)))
                peak = abs(change).max((1, 2))
                work[tag].append(np.column_stack((v, rms, peak)))
            if len(choose) % 25 == 0:
                print(phase, len(choose))
        idx = np.ravel(np.asarray(choose)[:, None] * 3 + np.arange(3))
        values[phase + "_rows"] = idx
        values[phase + "_units"] = np.asarray(units)
        print("training / native", np.max(units, axis=0), flush=True)
        for name, data in work.items():
            values[phase + "_" + name] = np.concatenate(data)
    folder = a.root / "forecasts"
    folder.mkdir()
    np.savez(folder / "predictions.npz", **values)
    print(
        save(
            folder / "lock.json",
            dict(
                model=a.pin,
                prior=PRIOR,
                program=digest(__file__),
                reference=digest(reference.__file__),
                predictions=digest(folder / "predictions.npz"),
            ),
        )
    )


def describe(a):
    from nonbonded.identity import read

    folder = a.root / "forecasts"
    manifest = read(folder / "lock.json", a.lock)
    checked(
        manifest
        == dict(
            model=a.pin,
            prior=PRIOR,
            program=digest(__file__),
            reference=digest(reference.__file__),
            predictions=digest(folder / "predictions.npz"),
        ),
        "Changed comparison",
    )
    with np.load(folder / "predictions.npz", allow_pickle=False) as f:
        raw = dict(f)
    summary = {}
    for phase in ("dev", "confirm"):
        _, ids, _ = predict.sealed(a.history, PRIOR, phase)
        _, true, token = score.targets(
            a.history,
            a.previous,
            a.forces,
            a.joint,
            phase,
            ids,
            PRIOR,
            HISTORY if phase == "confirm" else None,
        )
        ix = raw[phase + "_rows"]
        np.testing.assert_array_equal(ix.reshape(-1, 3) % 3, np.tile([0, 1, 2], (len(ix) // 3, 1)))
        target = true[ix]
        ref = raw[phase + "_parent"][:, :4]
        methods = {}
        for name in MODES:
            series = raw[phase + "_" + name]
            delta = series[:, :4] - ref
            qm = series[:, :4] - target
            methods[name] = dict(
                error=metrics.summary(qm),
                change=metrics.summary(delta),
                atom_rms=float(series[:, 4].mean()),
                atom_max=float(series[:, 5].max()),
                atom_peak_p95=float(np.percentile(series[:, 5], 95)),
                by_distance=[
                    dict(qm=metrics.summary(qm[j::3]), change=metrics.summary(delta[j::3]))
                    for j in range(3)
                ],
            )
            print(
                phase,
                len(ix) // 3,
                name,
                methods[name]["error"]["mae"],
                methods[name]["change"]["mae"],
                methods[name]["atom_max"],
            )
        summary[phase] = dict(label=token, frames=len(ix), pairs=len(ix) // 3, methods=methods)
    dest = a.root / "records/evaluation.json"
    checked(not dest.exists(), "Prior results")
    print(save(dest, dict(release=a.pin, lock=a.lock, summary=summary)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "history", "previous", "forces", "joint"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--lock")
    torch.set_num_threads(1)
    args = parser.parse_args()
    (describe if args.lock else generate)(args)
