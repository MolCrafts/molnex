"""Lock six full-size checks and a small direct integral control before scaling up."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from coulomb_force import calibrate, dataset
from generalization.dft import KCAL
from medium_coulomb import batch
from medium_coulomb.approval import require
from rigid_force.references import digest, read, write


def binding(root):
    return dict(
        **calibrate.verify(root),
        dataset=digest(Path(dataset.__file__)),
        indexes=dataset.INDEX,
        batch=digest(Path(batch.__file__)),
        assessor=digest(Path(__file__)),
    )


def authorize(root, source, contacts, files):
    cases = sorted(files)
    folder = root / "pilot"
    implementation = calibrate.verify(root)
    roster = dataset.Data(source, contacts, "fit")
    result = {}
    maxima = {k: 0.0 for k in ("energy", "exchange", "force")}
    for file in cases:
        f = folder / file
        key = digest(f)
        data = read(f, key)
        i = data["index"]
        require(
            i in range(-1, 6)
            and str(i) not in result
            and data["passed"]
            and data["implementation"] == implementation,
            "Unverified pilot",
        )
        quality = data["result"]["check"]
        require(calibrate.valid(quality, i < 0), "Pilot error")
        record = data["result"]
        static = np.array(record["raw"]["forces"])
        reverse = np.array(record["reverse"]["forces"])
        coarse, fine = np.array(record["fd"])
        require(
            coarse.shape == fine.shape == (4 + int(i < 0), 3)
            and list(calibrate.STEPS) == record["steps"],
            "Inconsistent difference scheme",
        )
        numeric = (4 * fine - coarse) / 3
        np.testing.assert_array_equal(numeric, record["numeric"])
        np.testing.assert_allclose(static, numeric[:4], rtol=0, atol=5e-4)
        np.testing.assert_allclose(static.sum(0), numeric[:4].sum(0), rtol=0, atol=5e-4)
        np.testing.assert_allclose(static, -reverse[[0, 2, 1, 3]], rtol=0, atol=1e-5)
        if i >= 0:
            idx, j = roster.roster.probes()[i]
            require(
                data["origin"] == dict(index=idx, pose=j, source=roster.link, kind="fit"),
                "Unexpected calibration geometry",
            )
            target = roster.pair(idx)["values"][j]
            np.testing.assert_allclose(
                record["raw"]["terms"], np.array(target["terms"]) * KCAL, atol=2e-6, rtol=0
            )
        else:
            require(data["origin"] == dict(kind="water-hydrogen"), "Unknown direct reference")
            np.testing.assert_allclose(
                static.sum(0), numeric[:3].sum(0) + numeric[4], rtol=0, atol=0.01
            )
        for k in maxima:
            maxima[k] = max(maxima[k], quality[k])
        result[str(i)] = dict(file=file, sha256=key, errors=quality, seconds=record["cost"])
    require(len(result) == 7, "Require six fit controls and a direct integral check")
    path = root / "evidence/approval.json"
    require(not path.exists(), "Refuse to replace force approval")
    print(
        maxima,
        write(path, dict(implementation=binding(root), cases=result, maxima=maxima, passed=True)),
    )


def approved(root, pin):
    data = read(root / "evidence/approval.json", pin)
    require(
        data["implementation"] == binding(root) and data["passed"] and len(data["cases"]) == 7,
        "Different calibrated implementation",
    )
    for case in data["cases"].values():
        require(digest(root / "pilot" / case["file"]) == case["sha256"], "Missing reference pilot")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "contacts"):
        p.add_argument(k, type=Path)
    p.add_argument("files", nargs=7)
    authorize(**vars(p.parse_args()))
