"""Locked SHEF assessment and an explicitly retrospective selection for engine checks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from native_release import export
from nonbonded.identity import digest, read, save

SPEC = "59e068c6c5fa193b33183b89ab857b265472b7c61c38f08e4cd5a7254779583d"
SCORES = "ca4691d3b391e809eb17314f25c969e92ea3475fc16eaa15ab23b4882743aec8"
PANEL = "13b8eb160bb0b3d58b1bbb1aa5f087db8f3eaa63eaf0e4bb5e13140abff8a005"
RELEASE = "9cbe41566d53aee58d8fa43dae0f4d5a113ab57b55a62887dd120f3b42d31fec"
SYMBOLS = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    15: "P",
    16: "S",
    17: "Cl",
    35: "Br",
    53: "I",
}
LABELS = ("Cl", "Br", "I", "S", "P")


def samples(base):
    ev = base / "evaluation"
    scores = read(ev / "shef-results.json", SCORES)
    header = read(ev / "shef.json", scores["source"])
    catalog = read(base / "records/panel.json", PANEL)
    raw = read(base / "records/shef.json", scores["label"]["roster"])
    path = base / "records/coords.npy"
    if (
        raw["coords"] != digest(path)
        or header["arrays"] != digest(ev / "shef.npz")
        or header["versions"]["27A"] != RELEASE
        or scores["pairs"] != 514
        or scores["common_pairs"] != 296
        or scores["frames"] != 514
    ):
        raise ValueError("Unverified source")
    xyz = np.load(path, allow_pickle=False)
    with np.load(ev / "shef.npz", allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    np.testing.assert_array_equal(data["pid"], np.arange(514))
    np.testing.assert_allclose(
        data["sapt"],
        sum(
            data[k]
            for k in (
                "coulomb",
                "reference_exchange",
                "reference_induction",
                "reference_dispersion",
            )
        ),
        rtol=0,
        atol=3.0e-8,
    )
    for k in ("p27", "s27"):
        np.testing.assert_allclose(
            data[k],
            data["cp"]
            + data["rep_" + k]
            + data["disp_" + k]
            + (data["induced"] if k == "p27" else 0.0),
            rtol=0,
            atol=1.0e-10,
        )
    for i, entry in enumerate(header["records"]):
        n = entry["n"]
        x = xyz[entry["start"] : entry["start"] + entry["atoms"]]
        a, b = (catalog[entry[k]] for k in ("left", "right"))
        if len(a["z"]) != n or len(b["z"]) != len(x) - n:
            raise ValueError("Wrong molecules")
        distance = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[:n], x[n:])
        left, right = map(int, np.unravel_index(distance.argmin(), distance.shape))
        np.testing.assert_allclose(distance.min(), data["nearest"][i], atol=1e-10, rtol=0)
        molecules = [
            dict(smiles=t["smiles"], xyz=v.tolist()) for t, v in ((a, x[:n]), (b, x[n:]))
        ]
        req = dict(mode="mutual", steps=0, molecules=molecules)
        try:
            domain, _ = export.decode(req)
        except ValueError as exc:
            reason = str(exc)
        else:
            if domain != entry["elements"]:
                raise ValueError("Different composition")
            reason = ""
        yield dict(
            row=i,
            file=entry["file"],
            number=int(Path(entry["file"]).stem),
            elements=entry["elements"],
            label=entry["label"],
            seen=entry["seen"],
            donor=entry["donor"],
            acceptor=entry["acceptor"],
            request=req,
            reason=reason,
            n=n,
            closest=[left, n + right],
            z=a["z"] + b["z"],
            bonds=a["bonds"] + [[u + n, v + n] for u, v in b["bonds"]],
            nearest=float(distance.min()),
            farthest=float(distance.max()),
            p27=float(data["p27"][i]),
            s27=float(data["s27"][i]),
            total=float(data["total"][i]),
            f_p27=data["f_p27"][i].tolist(),
            f_s27=data["f_s27"][i].tolist(),
            absolute=float(abs(data["p27"][i] - data["total"][i])),
        )


def select(rows):
    if (
        len(rows) != 514
        or len({v["number"] for v in rows}) != 514
        or {v["label"] for v in rows} != set(LABELS)
    ):
        raise ValueError("Changed panel")
    index = {v["number"]: v for v in rows}
    cases = {1325: ["designated"]}
    for label in LABELS:
        subset = sorted(
            (v for v in rows if v["label"] == label and not v["reason"]),
            key=lambda v: (v["absolute"], v["number"]),
        )
        if not subset:
            raise ValueError("No eligible example")
        for tag, at in (("largest", -1), ("median", len(subset) // 2)):
            cases.setdefault(subset[at]["number"], []).append(label + "-" + tag)
    for z in SYMBOLS:
        if any(z in index[k]["elements"] and not index[k]["reason"] for k in cases):
            continue
        i = min(v["number"] for v in rows if not v["reason"] and z in v["elements"])
        cases.setdefault(i, []).append("cover-" + SYMBOLS[z])
    return [dict(index[k], why=why) for k, why in cases.items()]


def build(root, base):
    if digest(root / "evidence/protocol.md") != SPEC:
        raise ValueError("Changed diagnostic protocol")
    items = list(samples(base))
    issues = {d["file"]: d["reason"] for d in items if d["reason"]}
    choice = select(items)
    print("rejections", Counter(issues.values()))
    for v in choice:
        print(
            v["number"],
            v["why"],
            v["donor"],
            v["acceptor"],
            "max",
            round(v["farthest"], 3),
            "error",
            round(v["absolute"], 3),
            v["reason"],
            flush=True,
        )
    result = dict(
        spec=SPEC,
        program=digest(Path(__file__)),
        results=SCORES,
        release=RELEASE,
        rejected=issues,
        selected=choice,
    )
    print(save(root / "records/cases.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    build(**vars(p.parse_args()))
