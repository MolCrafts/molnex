"""Compare the delivered, externally invoked CLI with all signed confirmation charges."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multiframe import tables
from nonbonded.identity import digest, read, save

PANEL = "fe4ff2ff6b5b49ddb10b3571b85a39ed418932bf9dadb8c9319eaee23117c9e1"
TABLES = "5e7dad831ad111e65b21682ffa912d01089dcad4b0d8c05dff0179e6170756e3"


def request(rows):
    start = 1
    groups = []
    for r in rows:
        ids = list(range(start, start + len(r["z"])))
        groups.append(dict(name=r["uid"], smiles=r["smiles"], ids=[ids]))
        start += len(ids)
    return dict(
        profile="lammps-real-fixed-table-v1",
        templates=groups,
        net_charge=sum(r["net"] for r in rows),
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
    )


def verify(root, dest, *, prepare=False):
    rows = read(root / "independent/panel.json", PANEL)["records"]
    original = rows
    rejected = [r["uid"] for r in rows if "[2H" in r["smiles"]]
    if rejected != ["4771f012fa645c468a667ffe43d2b82f"] or len(original) != 768:
        raise ValueError("Changed isotope coverage")
    rows = [r for r in original if r["uid"] not in rejected]
    path = dest / "all.json"
    if prepare:
        if path.exists():
            raise FileExistsError(path)
        print(save(path, request(rows)))
        return
    work = dest / "all"
    info = read(work / "export.json")
    if (
        read(path) != request(rows)
        or digest(path) != info["request"]
        or info["revision"] != tables.freeze.OUT
        or info["neural_calls_per_step"]
        or info["subnetwork"]["profile"] != "effective"
        or any(digest(work / "native" / k) != v for k, v in info["native"].items())
        or any(digest(work / "records" / k) != v for k, v in info["records"].items())
    ):
        raise ValueError("Unverified package")
    reference, _ = tables.open_tables(
        root / "readout/evaluation/tables.npz", original, TABLES, control=True
    )
    generated = read(work / "records/templates.json")
    peaks = []
    counts = 0
    net = []
    for r in rows:
        k = r["uid"]
        if generated[k]["z"] != r["z"]:
            raise ValueError("Remapped atoms")
        q = np.array(generated[k]["q_e"])
        expected = reference[k]["m24"]
        np.testing.assert_allclose(q, expected, atol=1e-11, rtol=0)
        peaks.append(float(np.max(abs(q - expected))))
        counts += len(q)
        net.append(float(abs(q.sum() - r["net"])))
    if not (len(generated) == len(rows) == 767 and max(net) < 1e-11 and info["atoms"] == counts):
        raise ValueError("Incomplete reproduction")
    result = dict(
        records=len(rows),
        rejected=rejected,
        atoms=counts,
        max_diff=max(peaks),
        net=max(net),
        input=PANEL,
        tables=TABLES,
        inferences=info["inferences"],
        release=info["revision"],
        receipt=digest(work / "export.json"),
        coverage=info["subnetwork"]["elements"],
        source=digest(Path(__file__)),
    )
    print(result)
    print(save(dest / "verified.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--prepare", action="store_true")
    verify(**vars(p.parse_args()))
