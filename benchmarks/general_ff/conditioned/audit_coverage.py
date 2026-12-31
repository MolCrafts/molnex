"""Independently recover held-set error distributions from numeric records only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST = "ffcae8a98cb272abcaf5dd0ca6c5152676d8c4fa74ff52fa6cc66031ce21d04f"


def checked(file, expected):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Wrong file " + file.name)
    return file


def read(file, stamp):
    return json.loads(checked(file, stamp).read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11, equal_nan=False)


def check_subset(data, groups, out):
    ids, inv, c = np.unique(groups, return_inverse=True, return_counts=True)
    if out["scaffolds"] != len(ids) or out["molecules"] != len(data):
        raise ValueError("Wrong scaffold multiplicity")
    values = data["scores"]
    means = np.zeros((len(c), 2, 2))
    np.add.at(means, inv.reshape(-1), values)
    means /= c[:, None, None]
    for level, scores in (("molecule", values), ("scaffold", means)):
        baseline, candidate = scores[:, 0], scores[:, 1]
        delta = candidate - baseline
        report = out[level]
        close(baseline.mean(0), report["baseline"])
        close(candidate.mean(0), report["candidate"])
        close(np.quantile(baseline, 0.99, axis=0), report["baseline_p99"])
        close(np.quantile(candidate, 0.99, axis=0), report["candidate_p99"])
        close(delta.mean(0), report["mean_delta"])
        close((delta < 0).mean(0), report["fraction_improved"])
        close((delta < 0).all(1).mean(), report["both_improved"])
        close((delta > 0).all(1).mean(), report["both_worse"])
    for name, arr in (
        ("graph", values[:, 0]),
        ("errors", values[:, 1]),
        ("atomic", data["atomic_rmse"]),
        ("correction", data["rms_correction"]),
    ):
        close(arr.mean(0), out[name]["mean"])
        close(np.quantile(arr, [0.90, 0.99], axis=0), [out[name]["p90"], out[name]["p99"]])
        close(arr.max(0), out[name]["maximum"])
    for name, key in (
        ("max_shift", "delta_max"),
        ("max_charge", "q_max"),
        ("drift", "drift"),
        ("tie", "tie"),
    ):
        close(data[key].max(), out[name])


def verify_groups(scores, geometry, index, summary, report):
    labels = index["scaffold"]
    elements = index["elements"].astype(int)
    net = geometry["net"]
    flags = index["outside"]
    if (
        len(np.unique(labels)) != 120830
        or len(np.unique(scores["uid"])) != 643430
        or len(labels) != len(net)
        or flags.sum() != 222108
        or np.intersect1d(labels[flags], labels[~flags]).size
    ):
        raise ValueError("Held scaffold or exclusion drift")
    mask = sum(1 << summary["symbols"].index(a) for a in ("H", "C", "N", "O"))
    extra = (elements & ~mask) != 0
    groups = {
        "all": np.ones(len(net), dtype=bool),
        "hcno_only": ~extra,
        "beyond_hcno": extra,
        "multivalent": abs(net) > 1,
        **{"with_" + s: (elements & (1 << i)) != 0 for i, s in enumerate(summary["symbols"])},
        **{f"net_{q}": net == q for q in np.unique(net)},
    }
    done = set()
    for name, mask in groups.items():
        for prefix, select in (("whole", mask), ("excluding_panels", mask & flags)):
            if not select.any():
                continue
            key = prefix + "/" + name
            check_subset(scores[select], labels[select], report["groups"][key])
            done.add(key)
    if done != set(report["groups"]):
        raise ValueError("Subsets changed")
    print(
        len(done), "coverage groups", len(scores), "molecules", len(np.unique(labels)), "scaffolds"
    )


def verify_geometry(scores, geometry, meta, alarms):
    d = geometry["distances"]
    bad = (d[:, 0] < 0.4) | (d[:, 1] > 4)
    reject = bad | (d[:, 2] < 0.35)
    high = abs(geometry["net"]) > 1
    if (
        reject.sum() != 80
        or len(alarms) != 80
        or [s["uid"].decode() for s in scores[reject]] != [a["uid"] for a in alarms]
    ):
        raise ValueError("Rejected input IDs differ")
    close(d[reject], [a["distance"] for a in alarms])
    close(scores["scores"][reject], [a["scores"] for a in alarms])
    close(scores["rms_correction"][reject], [a["correction_e"] for a in alarms])
    close(geometry["net"][reject], [a["net"] for a in alarms])
    close(geometry["pair"][reject], [a["pair"] for a in alarms])
    groups = dict(
        all=np.ones(len(d), bool),
        flagged=bad,
        rejected=reject,
        accepted=~reject,
        accepted_standard=~reject & ~high,
        accepted_higher=~reject & high,
        rejected_standard=reject & ~high,
        rejected_higher=reject & high,
    )
    for k, mask in groups.items():
        entry = meta["groups"][k]
        s = scores["scores"][mask]
        close(len(s), entry["count"])
        close(
            [s.mean(0), s.max(0), np.quantile(s, 0.99, axis=0)],
            [entry["mean"], entry["maximum"], entry["p99"]],
        )
        for r in (1, 5, 10):
            close((s[:, :, 1] > r).sum(0), entry[f"over{r}D"])
        for j, i in enumerate(s[:, :, 1].argmax(0)):
            worst = entry["worst"][j]
            if worst["uid"] != scores["uid"][mask][i].decode():
                raise ValueError("Wrong extreme molecule")
            close([s[i, j, 1], d[mask][i, 1]], [worst["dipole"], worst["longest"]])
    print(int(reject.sum()), "flagged inputs", len(groups), "geometry checks")


def run(root):
    idx = root / "grouping"
    manifest = read(idx / "manifest.json", MANIFEST)
    with np.load(checked(idx / "index.npz", manifest["index"]), allow_pickle=False) as f:
        index = dict(f)
    main = read(root / "coverage/report.json", manifest["coverage"])
    parts = read(root / "coverage/manifest.json", main["manifest"])
    geo = read(root / "geometry/report.json", manifest["geometry"])
    alarms = read(idx / "rejected.json", manifest["rejected"])
    held = []
    geometry = []
    for i in range(8):
        with np.load(
            checked(root / f"coverage/{i}.npz", parts["parts"][str(i)]), allow_pickle=False
        ) as f:
            held.append(f["results"])
        with np.load(
            checked(root / f"geometry/{i}.npz", geo["files"][str(i)]), allow_pickle=False
        ) as f:
            geometry.append(f["records"])
    held = np.concatenate(held)
    geometry = np.concatenate(geometry)
    np.testing.assert_array_equal(held["uid"], geometry["uid"])
    order = hashlib.sha256()
    for uid in held["uid"]:
        order.update(bytes(uid) + b"\n")
    if (
        order.hexdigest() != manifest["order"]
        or not np.isfinite(held["scores"]).all()
        or len(held) != 643430
        or held["scores"].min() < 0
        or max(held["drift"].max(), held["tie"].max()) > 1e-10
    ):
        raise ValueError("Invalid molecule rows")
    verify_geometry(held, geometry, geo, alarms)
    verify_groups(held, geometry, index, manifest, main)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    run(parser.parse_args().path)
