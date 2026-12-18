"""Audit all 276 locked subsets and score the transfer from uniform fields."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from r1_response import generate, readout
from r1_response.readout import require
from rank_three import audit

TRIMERS = "4c167c9312ea004db87351c7a957cea06d6d67829ed4bb7a71e8be8e9ee86114"
CONTROL = "b11293158d3f89f74558d91ff70c5f614bdf3b6e777f0d72a058f9b45ed47da4"
PILOT = "92b2c2d5856f46b763f7db635f972553e5d94e50ef8eff73d678f53710b3f4c8"


def panel(ids, reference, models):
    tags, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    err = {m: p - reference for m, p in models.items()}
    out = {}
    for m, delta in err.items():
        d = abs(delta)
        out[m] = dict(
            mae=float(d.mean()),
            rmse=float(np.sqrt(np.mean(d**2))),
            maximum=float(d.max()),
            bias=float(delta.mean()),
        )
    change = abs(err["r1"]) - abs(err["element"])
    blocks = np.bincount(inverse, weights=change)
    draws = np.random.default_rng(137).integers(0, len(tags), (4096, len(tags)))
    samples = blocks[draws].sum(1) / counts[draws].sum(1)
    return dict(
        cases=len(ids),
        groups=len(tags),
        scores=out,
        improved=int((change < 0).sum()),
        difference=float(change.mean()),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def run(root, existing, folder, driver):
    s = read(existing / "records/results-65A.json", CONTROL)
    f = existing / "records/results-65A.npz"
    require(digest(f) == s["arrays"], "Different historical scores")
    with np.load(f, allow_pickle=False) as z:
        tags = z["tags"].tolist()
        ref = z["three_reference"]
        groups = z["groups"]
        original = z["original"]
        models = {k: z["three_" + v] for k, v in dict(element="P2", pol="pol", zero="zero").items()}
    r = read(root / "records/native-full.json", TRIMERS)
    pilot = read(root / "records/native-pilot.json", PILOT)
    sig = r["signature"]
    require(
        r["pilot"] == PILOT
        and sig == pilot["signature"]
        and sig["driver"] == digest(driver)
        and sig["generator"] == digest(generate.__file__)
        and sig["model"]["site_response"] == generate.RELEASE
        and sig["spec"] == readout.SPEC
        and len(tags) == len(r["cases"]) == len(set(tags)) == 69
        and sorted(r["order"]) == list(range(69))
        and all(v == r["cases"][k] for k, v in pilot["cases"].items()),
        "Changed protocol or pilot",
    )
    ours = []
    maxima = []
    numerics = []
    contrast = []
    for key in tags:
        case = r["cases"][key]
        independent = audit.parity(case["parts"], "P2")
        require(case["summary"] == independent, "Wrong subset subtraction")
        ours.append(independent["nonadditive"])
        for name, part in case["parts"].items():
            path = folder / key / name
            src = path / "input"
            dest = path / "engine"
            require(
                digest(dest / "frames.dump") == part["frames"]
                and digest(dest / "log.lammps") == part["log"]
                and read(path / "result.json") == part,
                "Native results modified",
            )
            meta = read(src / "inference.json", part["inference"])
            deck = read(src / "deck.json", meta["deck"])
            require(
                all(meta[k] == v for k, v in sig["model"].items())
                and deck["steps"]
                == deck["network_calls_per_step"]
                == meta["graph_calls_per_step"]
                == 0
                and digest(src / "parameters.json") == deck["parameters"]
                and all(digest(src / k) == digest(dest / k) == v for k, v in deck["files"].items()),
                "Stale native deck",
            )
            maxima.append(part["maximum"])
            numerics.extend(part["numerics"].values())
            contrast.append(case["checks"][name])
    models["r1"] = np.array(ours)
    checks = dict(
        maxima={k: max(r[k] for r in maxima) for k in maxima[0]},
        minimum_eigenvalue=min(x["minimum_eigenvalue"] for x in numerics),
        residual=max(x["residual"] for x in numerics),
        permanent_change=max(x["permanent"] for x in contrast),
        alpha_change=max(x["max_alpha"] for x in contrast),
        cases=len(maxima),
    )
    require(
        checks["cases"] == 276
        and checks["minimum_eigenvalue"] > 0
        and checks["residual"] <= 1.0e-10
        and checks["permanent_change"] < 1.0e-9
        and checks["alpha_change"] > 0
        and max(checks["maxima"][k] for k in ("energy", "force", "terms")) < 5.0e-5,
        "Unverified branch",
    )
    subsets = {
        "all": groups > 0,
        "unrepaired": original,
        "water": groups == 1,
        "other": groups != 1,
    }
    panels = {
        k: panel(groups[i], ref[i], {m: x[i] for m, x in models.items()})
        for k, i in subsets.items()
    }
    values = {
        k: dict(reference=float(ref[j]), **{m: float(x[j]) for m, x in models.items()})
        for j, k in enumerate(tags)
    }
    print(panels["all"], panels["other"], checks)
    path = root / "evaluation/transfer.json"
    require(not path.exists(), "Transfer score exists")
    print(
        save(
            path,
            dict(
                protocol=readout.SPEC,
                source=digest(__file__),
                native=TRIMERS,
                base=CONTROL,
                groups=panels,
                checks=checks,
                values=values,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "existing", "folder", "driver"):
        p.add_argument(n, type=Path)
    run(**vars(p.parse_args()))
