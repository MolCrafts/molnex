"""Check calibrated tables, pose order, local symmetry and rejection in stock LAMMPS."""

from __future__ import annotations

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_bonded_profiles as native
import native_moment_tables as moments
from bonded_profiles import moment_export, render, separated, separated_export, tabulate
from field_response.common import digest, require, save


def invalid(request, weights, loaded, cal):
    key = "alcohol"
    small = {"templates": {key: request["templates"][key]}}
    x = cal[key]
    overlap = copy.deepcopy(x)
    overlap[0][1] = overlap[0][2]
    bad = copy.deepcopy(x)
    bad[1][2][1] = float("inf")
    trials = [("internal", {key: x})]
    for val in (
        None,
        {},
        {"missing": x},
        {key: x[:1]},
        {key: bad},
        {key: overlap},
        {key: (0.1 * np.asarray(x)).tolist()},
        {key: np.asarray(x)[:, :, :2].tolist()},
    ):
        trials.append(("gaff2", val))
    for profile, frames in trials:
        try:
            separated_export.assemble(small, weights, loaded, profile, frames)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid or absent calibration poses")
    return len(trials)


def check(a):
    torch.set_num_threads(1)
    require(digest(a.lmp) == native.ENGINE, "Wrong engine")
    request, cases = native.panel(a.kit)
    weights = a.kit / "weights"
    cal = moments.calibration(request, cases)
    changed = {
        k: (
            np.array(v)[::-1] @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) + [0.5, -3.0, 0.2]
        ).tolist()
        for k, v in cal.items()
    }
    out = {}
    failures = 0
    for readout in moment_export.READOUT:
        loaded = separated_export.load(a.folder, readout)
        for profile in ("gaff2", "opls-aa"):
            key = readout + "-" + profile
            table, rows = separated_export.assemble(request, weights, loaded, profile, cal)
            _, moved = separated_export.assemble(request, weights, loaded, profile, changed)
            peak = max(float(np.max(abs(row[2] - moved[k][2]))) for k, row in rows.items())
            require(peak < 1e-7, "Pose order or rigid transform changed the coefficients")
            with tempfile.TemporaryDirectory(prefix="separated-") as tmp:
                folder = Path(tmp) / "trial"
                stamp = render.save_table(folder, table)
                require(render.read_table(folder) == table, "Serialization mismatch")
            for t in table["templates"].values():
                meta = t["projection"]
                low, high = meta["stiffness_ratio"]
                require(
                    meta["projection"] == "separated"
                    and meta["calibration_frames"] == 2
                    and 0.65 - 1e-9 <= low <= high <= 1.35 + 1e-9,
                    "Changed bound",
                )
            rejected = native.invalid(table, cases)
            result = native.check(a.lmp, table, rows, cases, profile)
            out[key] = dict(sha=stamp, order_error=peak, rejected=rejected, **result)
            print(key, peak, result["cases"], result["max_E"], result["max_F"], flush=True)
        if readout == "spice":
            failures = invalid(request, weights, loaded, cal)
    print(
        save(
            a.out,
            dict(
                program=digest(__file__),
                native=digest(native.__file__),
                frames=digest(moments.__file__),
                compiler=digest(separated_export.__file__),
                parent=digest(moment_export.__file__),
                base=digest(tabulate.__file__),
                projection=digest(separated.__file__),
                renderer=digest(render.__file__),
                engine=native.ENGINE,
                models={p.name: digest(p) for p in a.folder.iterdir() if p.is_file()},
                negative_calibration=failures,
                results=out,
                inputs=list(cases),
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "folder", "lmp", "out"):
        parser.add_argument(name, type=Path)
    check(parser.parse_args())
