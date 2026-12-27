"""Consult the harmonic moment tables in stock LAMMPS with and without calibration."""

from __future__ import annotations

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_bonded_profiles as native
from bonded_profiles import bond_moments, moment_export, moment_projection, render, tabulate
from field_response.common import digest, require, save


def calibration(request, cases):
    result = {}
    for name in request["templates"]:
        coords = sorted(cases[name]["instances"][0]["atoms"])
        x = np.array([r[2:] for r in coords])
        result[name] = [(x * s).tolist() for s in (0.997, 1.003)]
    return result


def reject(request, weights, loaded, cal):
    small = {"templates": {"alcohol": request["templates"]["alcohol"]}}
    x = cal["alcohol"]
    bad = copy.deepcopy(x)
    bad[0][2][1] = float("nan")
    overlap = copy.deepcopy(x)
    overlap[0][1] = overlap[0][0]
    bad_choices = (
        {"missing": x},
        {"alcohol": x[:1]},
        {"alcohol": bad},
        {"alcohol": overlap},
        {"alcohol": (np.asarray(x) * 0.1).tolist()},
        {"alcohol": np.asarray(x)[:, :, :2].tolist()},
    )
    n = 0
    for k, values in [("internal", None), *(("gaff2", v) for v in bad_choices)]:
        try:
            moment_export.assemble(small, weights, loaded, k, values)
        except ValueError:
            n += 1
        else:
            raise ValueError("Bad moment inputs accepted")
    return n


def check(a):
    torch.set_num_threads(1)
    require(digest(a.lmp) == native.ENGINE, "Unexpected engine")
    request, cases = native.panel(a.kit)
    weights = a.kit / "weights"
    cal = calibration(request, cases)
    results = {}
    for readout in moment_export.READOUT:
        loaded = moment_export.load(a.folder, readout)
        for key in ("gaff2", "opls-aa"):
            for label, frames in (("graph", None), ("calibrated", cal)):
                name = "-".join((readout, key, label))
                table, rows = moment_export.assemble(request, weights, loaded, key, frames)
                with tempfile.TemporaryDirectory(prefix="moment-static-") as tmp:
                    path = Path(tmp) / "table"
                    stamp = render.save_table(path, table)
                    require(render.read_table(path) == table, "Incorrect serialization")
                for rec in table["templates"].values():
                    info = rec["projection"]
                    lo, hi = info["stiffness_ratio"]
                    require(
                        info["projection"] == "moments"
                        and lo >= 0.65 - 1e-10
                        and hi <= 1.35 + 1e-10
                        and info.get("calibration_frames", 0) == (0 if frames is None else 2),
                        "Bad moment metadata",
                    )
                n = native.invalid(table, cases)
                v = native.check(a.lmp, table, rows, cases, key)
                results[name] = dict(sha=stamp, rejected=n, **v)
                print(name, v["cases"], v["max_E"], v["max_F"], flush=True)
        if readout == "spice":
            negatives = reject(request, weights, loaded, cal)
    receipt = dict(
        program=digest(__file__),
        native=digest(native.__file__),
        compiler=digest(moment_export.__file__),
        projection=digest(moment_projection.__file__),
        feature=digest(bond_moments.__file__),
        base=digest(tabulate.__file__),
        renderer=digest(render.__file__),
        models={p.name: digest(p) for p in a.folder.iterdir() if p.is_file()},
        engine=native.ENGINE,
        inputs=list(cases),
        results=results,
        negative_calibration=negatives,
    )
    print(save(a.out, receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "folder", "lmp", "out"):
        p.add_argument(key, type=Path)
    check(p.parse_args())
