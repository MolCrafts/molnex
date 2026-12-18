"""Confirm the predeclared score and passing criteria by re-reading every development arm."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from directional_fit import kernel, native, training
from fixed_fit import selection
from fixed_fit.contract import digest, read, require, save


def score(metrics):
    v = metrics["mae"]
    return (v[0] + v[1]) / 2 + (v[2] + v[3]) / 8


def candidates(root):
    data, refs = selection.audit(root, kernel.ARMS, kernel.TOTAL, kernel.REPORT, (2, 8), score)
    require(
        native.NAMES == kernel.ARMS
        and all(not np.any(data[k]["weights"][:, 4:]) for k in kernel.ARMS[:4]),
        "Incompatible elemental readout",
    )
    return data, refs


def decide(records, base):
    ordered = kernel.ARMS
    top = min(ordered, key=lambda k: records[k]["score"])
    element = min(ordered[:4], key=lambda k: records[k]["score"])
    ref = score(dict(mae=base))
    result = records[top]
    passed = bool(result["score"] <= 0.8 * ref and (np.array(result["mae"]) < np.array(base)).all())
    return dict(best=top, element=element), passed


def replay(root, output, token):
    records, sources = candidates(root)
    ledger = read(output / "index.json", token)
    meta = read(root / "cache/fitting.json", sources["data"])
    datafile = root / "cache/fitting.npz"
    require(
        ledger["stage"] == "dev"
        and ledger["sources"] == sources
        and ledger["training"] == meta["protocol"] == native.PROTOCOL
        and ledger["previous"] == native.BASE
        and meta["arrays"] == digest(datafile),
        "Different source or model",
    )
    with np.load(datafile, allow_pickle=False) as f:
        a = dict(f)
    ids = np.flatnonzero(~a["fit"])
    result = np.empty((len(ids), len(kernel.ARMS), 30), float)
    seen = set()
    for i, ix in enumerate(ids):
        key = meta["ids"][ix]
        for j, arm in enumerate(kernel.ARMS):
            name = key + "-" + arm
            pred = ledger["records"][name]
            data = output / name / "observed.npz"
            require(
                pred["frames"] == 30
                and digest(data) == pred["arrays"]
                and not pred["graph_calls"]
                and max(pred["maximum"].values()) < 1e-5,
                "Incomplete replay",
            )
            label = int(a["element"][ix])
            coeff = native.coefficients(
                native.ELEMENTS[label], a["q"][ix], arm, records[arm]["weights"][label]
            )
            require(coeff == pred["parameters"], "Unmatched exported coefficients")
            with np.load(data, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["energy"], pred["values"])
                result[i, j] = archive["energy"] - a["qm"][ix]
            seen.add(name)
    require(set(ledger["records"]) == seen, "Non-development input")
    metrics = training.metrics(result)
    baseline = training.scores(a["p2"][ids] - a["qm"][ids]).mean(0).tolist()
    for k, y in metrics.items():
        np.testing.assert_allclose(y["mae"], records[k]["metrics"]["mae"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(y["score"], records[k]["score"], rtol=0, atol=1e-8)
        y["step"] = records[k]["step"]
        print(k, y, flush=True)
    choice, passed = decide(metrics, baseline)
    require(
        (choice, passed) == decide({k: v["metrics"] for k, v in records.items()}, baseline),
        "Unstable selection",
    )
    path = root / "results/development.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, errors=result, baseline=np.array(baseline), ids=ids)
    print(choice, passed, baseline, flush=True)
    print(
        save(
            root / "results/replay.json",
            dict(
                sources=sources,
                protocol=native.PROTOCOL,
                program=digest(Path(__file__)),
                scores=metrics,
                reference=baseline,
                choice=choice,
                passed=passed,
                arrays=digest(path),
                engine=token,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    replay(**vars(p.parse_args()))
