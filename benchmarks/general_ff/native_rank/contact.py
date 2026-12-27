"""Frozen 43C geometry panel and independent, retrospective energy summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from native_rank import selection, validation
from nonbonded.identity import digest, read, save

LEGACY = "9c22a491e00ee9d606ab3e06949dba3569d347d3f85119a67fc3084906a8c215"
SPEC = "8c9b9570395a72c04d56495f83bd1c3e650a9bfc6f854f2566d07486a3cf64eb"
STUDY = "c520ac7558d46f9bee192233ecf5798018d1c5d1f9d3b1ea622f467f7baeb5f9"
FIXTURES = "976443ce3d026f667d3ccab20f6653863de7c319c068ebfee3a772bf8eb7bc12"
MODES = "absp"


def cases(root, contacts):
    report = read(root / "evidence/shef.json", STUDY)
    arrays = root / "records/shef.npz"
    if (
        digest(arrays) != report["arrays"]
        or digest(root / "evidence/contact.md") != LEGACY
        or digest(root / "evidence/window.md") != SPEC
    ):
        raise ValueError("Unregistered inputs")
    with np.load(arrays, allow_pickle=False) as a:
        data = {k: a[k] for k in a.files}
    used = {}
    for i, case in enumerate(read(contacts / "records/full.json", report["source"])["records"]):
        num = case["number"]
        if not (
            num == data["number"][i]
            and case["label"] == data["label"][i]
            and case["total"] == data["total"][i]
        ):
            raise ValueError("Unmatched results")
        if data["representable"][i]:
            if case["reason"] or data["diameter"][i] > 3 or num in used:
                raise ValueError("Unsupported contact")
            used[num] = (case, {k: v[i].item() for k, v in data.items()})
    if len(used) != 68:
        raise ValueError("Unexpected coverage")
    return used


def requests(records):
    for rank in range(3):
        for mode in MODES:
            kind = mode + str(rank)
            for num, (case, values) in records.items():
                req = dict(
                    permanent_rank=rank,
                    penetration=mode != "a",
                    polarization=mode == "p",
                    short_range="27A" if mode in "sp" else "off",
                    molecules=case["request"]["molecules"],
                    steps=0,
                    profile="gas14",
                )
                expected = None
                if mode in "ab":
                    expected = values[kind]
                elif mode == "s":
                    expected = values["b" + str(rank)] + values["rep"] + values["disp"]
                elif not rank:
                    expected = case["p27"]
                if kind == "s0" and abs(expected - case["s27"]) > 1e-8:
                    raise ValueError("Wrong S baseline")
                yield f"{num}-{kind}", num, kind, req, expected


def summary(records, results):
    def group(indices):
        out = {}
        for mode in MODES:
            key = "coulomb" if mode in "ab" else "total"
            truth = np.array([records[num][1][key] for num in indices])
            for rank in range(3):
                kind = mode + str(rank)
                estimate = np.array([results[f"{num}-{kind}"]["energy"] for num in indices])
                old = np.array([results[f"{num}-{mode}0"]["energy"] for num in indices])
                delta = np.abs(estimate - truth) - np.abs(old - truth)
                err = estimate - truth
                if not np.isfinite(err).all():
                    raise ValueError("Nonfinite energy")
                out[kind] = dict(
                    mae=float(np.mean(abs(err))),
                    bias=float(np.mean(err)),
                    p95=float(np.quantile(abs(err), 0.95)),
                    maximum=float(abs(err).max()),
                    wrong=int(np.sum((estimate >= 0) != (truth >= 0))),
                    improved=int(np.sum(delta < -1e-9)),
                    worse=int(np.sum(delta > 1e-9)),
                    n=len(indices),
                )
        return out

    stats = {"all": group(list(records))}
    for label in ("Cl", "Br", "I", "S", "P"):
        stats[label] = group([num for num, (rec, _) in records.items() if rec["label"] == label])
    return stats


def review(root, contacts, path, sha):
    records = cases(root, contacts)
    index = read(path / "index.json", sha)
    results = index["records"]
    if (
        index["spec"] != SPEC
        or index["study"] != STUDY
        or index["review"] != digest(Path(__file__))
        or index["validation"] != digest(Path(validation.__file__))
    ):
        raise ValueError("Changed review")
    peaks = {k: 0.0 for k in validation.LIMITS}
    old = 0.0
    unchanged = 0
    for name, num, kind, req, target in requests(records):
        sample = results[name]
        entry = path / name
        source = entry / "input"
        meta = read(source / "inference.json", sample["source"])
        deck = read(source / "deck.json", meta["deck"])
        if (
            not sample["passed"]
            or read(source / "request.json", meta["request"]) != req
            or sample["number"] != num
            or sample["mode"] != kind
            or meta["settings"] != selection.flags(req)
            or deck.get("profile") != "gas14"
            or meta.get("profile") != "gas14"
            or deck["network_calls_per_step"]
            or meta["graph_calls_per_step"]
            or meta["base"] != selection.R1
            or any(digest(source / f) != k for f, k in deck["files"].items())
            or digest(source / "parameters.json") != deck["parameters"]
            or digest(entry / "engine/log.lammps") != sample["log"]
            or digest(entry / "engine/frames.dump") != sample["dump"]
            or digest(entry / "observed.npz") != sample["arrays"]
        ):
            raise ValueError(("Failed source checks", name))
        with np.load(entry / "observed.npz") as a:
            if a["thermo"][0, 1] != sample["energy"]:
                raise ValueError(name)
        if target is not None:
            unchanged += 1
            old = max(old, abs(sample["energy"] - target))
        for k, v in sample["comparison"]["maximum"].items():
            if not 0 <= v <= validation.LIMITS[k]:
                raise ValueError((name, k, v))
            peaks[k] = max(peaks[k], v)
    if len(results) != 816 or old > 1e-5 or unchanged != 680:
        raise ValueError((len(results), old, unchanged))
    stats = summary(records, results)
    for k, v in stats.items():
        print(k, v["a0"]["n"], np.round([w["mae"] for w in v.values()], 5))
    print(old, peaks)
    print(
        save(
            root / "evidence" / (path.name + ".json"),
            dict(
                index=sha,
                study=STUDY,
                spec=SPEC,
                program=digest(Path(__file__)),
                checked=len(results),
                matched=unchanged,
                external=old,
                maximum=peaks,
                bounds=validation.LIMITS,
                stats=stats,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "path"):
        p.add_argument(k, type=Path)
    p.add_argument("sha")
    review(**vars(p.parse_args()))
