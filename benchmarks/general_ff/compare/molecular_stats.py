"""Compare individual templates and paired conformers, resampling scaffolds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from production.statistics_r1 import COLUMNS, SIZES, bootstrap, decide

OWN = ("b8m", "r1", "b7s", "b8m_full", "r1_full")
EXTERNAL = ("ff", "pol_q", "pol")


def match(rows, other):
    if len({r["group"] for r in rows}) != len(rows) or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Not one vote per scaffold")
    keyed = {r["uid"]: r for r in rows}
    if len({r["group"] for r in other}) != len(other):
        raise ValueError("Duplicated second pose")
    result = []
    mean = []
    for r in other:
        p = keyed[r["uid"]]
        if (
            any(p[k] != r[k] for k in ("group", "net", "n", "elements"))
            or set(p["scores"]) != set(r["scores"])
            or p["reference"] == r["reference"]
        ):
            raise ValueError("Invalid repeated measurement")
        midpoint = {
            k: np.mean([p["scores"][k], r["scores"][k]], axis=0).tolist() for k in r["scores"]
        }
        result.append(p)
        mean.append(dict(r, scores=midpoint))
    return result, mean


def compare(rows, methods, paired):
    if not rows or len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Scaffold overlap")
    ordered = sorted(rows, key=lambda r: r["group"])
    data = {m: np.array([r["scores"][m] for r in ordered], float) for m in methods}
    if any(
        x.shape != (len(rows), len(COLUMNS)) or not np.isfinite(x).all() or (x < 0).any()
        for x in data.values()
    ):
        raise ValueError("Malformed score block")
    summary = {
        k: dict(
            mean=x.mean(0).tolist(),
            p50=np.median(x, 0).tolist(),
            p90=np.quantile(x, 0.9, axis=0).tolist(),
            maximum=x.max(0).tolist(),
        )
        for k, x in data.items()
    }
    intervals = {}
    if paired:
        contrasts = [data[a][:, :2] - data[b][:, :2] for a, b in paired]
        limits = bootstrap(np.column_stack(contrasts), [r["group"] for r in ordered]).reshape(
            2, len(paired), 2
        )
        for j, ((a, b), x) in enumerate(zip(paired, contrasts, strict=True)):
            lo, hi = limits[:, j]
            intervals[f"{a}-{b}"] = dict(
                delta=x.mean(0).tolist(),
                lower=lo.tolist(),
                upper=hi.tolist(),
                fraction_better=(x < 0).mean(0).tolist(),
                both_better=float((x < 0).all(1).mean()),
                **decide(hi),
            )
    return dict(
        n=len(rows), charges=Counter(r["net"] for r in rows), metrics=summary, paired=intervals
    )


def summary(rows):
    panels = {}
    for r in rows:
        panels.setdefault(r["subset"], []).append(r)
    panels["matched"], panels["both"] = match(panels["independent"], panels["second"])
    result = {}
    for name, all_cases in panels.items():
        relevant = name in ("independent", "second", "matched", "both")
        part = {}
        for label, required, models in (
            ("own", None, OWN),
            ("ff", "ff", (*OWN, "ff")),
            ("common", "pol", (*OWN, *EXTERNAL)),
        ):
            take = [r for r in all_cases if required is None or required in r["scores"]]
            excluded = [
                r for r in all_cases if required is not None and required not in r["scores"]
            ]
            excluded_types = Counter()
            for r in excluded:
                bad = set(r["elements"]) - {1, 6, 7, 8, 9, 15, 16, 17}
                if required == "ff":
                    bad -= {35, 53}
                if not bad:
                    raise ValueError("Unsupported for unrecognized reasons")
                excluded_types[",".join(map(str, sorted(bad)))] += 1
            if not take:
                continue
            pairs = [("r1", "b8m")]
            if label != "own":
                pairs.extend([("r1", "ff"), ("b8m", "ff"), ("r1_full", "ff")])
            if label == "common":
                pairs.extend(
                    [
                        ("r1", "pol"),
                        ("b8m", "pol"),
                        ("r1_full", "pol"),
                        ("pol", "pol_q"),
                        ("pol", "ff"),
                    ]
                )
            desc = compare(take, models, pairs if relevant else [])
            desc.update(excluded=excluded_types)
            if relevant:
                desc["net"] = {
                    net: compare(
                        [r for r in take if r["net"] == net],
                        models,
                        pairs if label == "common" else [],
                    )
                    for net in (-1, 0, 1)
                }
            part[label] = desc
        result[name] = part
    return dict(columns=COLUMNS, replicates=4096, seed=137, groups=result)


def main(root):
    import hashlib

    p = root / "records/molecular.json"
    meta = json.loads(p.with_suffix(".meta.json").read_bytes())
    if hashlib.sha256(p.read_bytes()).hexdigest() != meta["scores"]:
        raise ValueError("Score hash")
    rows = json.loads(p.read_bytes())
    if (
        Counter(r["subset"] for r in rows) != SIZES
        or len(set(r["key"] for r in rows)) != 3248
        or len(set(r["group"] for r in rows)) != 2864
        or meta["check"] >= 1e-9
    ):
        raise ValueError("Invalid panel coverage")
    result = summary(rows)
    path = root / "molecular.json"
    path.write_text(json.dumps(dict(source=meta, **result), allow_nan=False, indent=2) + "\n")
    for group in ("independent", "second", "matched", "both"):
        r = result["groups"][group]["common"]
        print(
            group,
            r["n"],
            {k: np.round(v["mean"][:2], 5).tolist() for k, v in r["metrics"].items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
