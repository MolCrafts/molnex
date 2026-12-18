"""Build a standalone, offline acceptance review from frozen experiment results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PAIRS = {476: "CCO", 508: "CCxdOXyOmY", 562: "COC"}
MODELS = ("original", "point", "cloud", "b7s", "b7e")


def read(path):
    return json.loads(path.read_bytes())


def metric_groups(data):
    return {
        key: {
            "n": row["molecules"],
            "models": {
                m: {s: v[:2] for s, v in terms.items()} for m, terms in row["metrics"].items()
            },
        }
        for key, row in data.items()
    }


def geometries(root):
    templates = read(root / "source/templates.json")["monomers"]
    sites = read(root / "analysis/mapping.json")
    labels = read(root / "source/box/sites.json")["types"]
    results = read(root / "analysis/report.json")
    checks = read(root / "analysis/records.json")
    out = {}
    for k, label in PAIRS.items():
        left, right = templates["prot"]["CCO"], templates["lig"][label]
        n = len(left["z"])
        bonds = left["pairs"] + [[i + n, j + n] for i, j in right["pairs"]]
        rows = sites["prot"]["CCO"]["atoms"] + sites["lig"][label]["atoms"]
        target = root / f"analysis/{k}.npz"
        if hashlib.sha256(target.read_bytes()).hexdigest() != next(
            x["sha256"] for x in checks if x["block"] == k
        ):
            raise ValueError("Changed matched data")
        with np.load(root / f"source/blocks/{k}.npz") as orig, np.load(target) as data:
            x = orig["coords"]
            radii = np.array([r["sigma"] for r in rows])
            epsilon = np.array([r["epsilon"] for r in rows])
            sigma = (radii[:n, None] + radii[None, n:]) / 2
            eps = np.sqrt(epsilon[:n, None] * epsilon[None, n:])
            d = np.linalg.norm(x[:, :n, None, :] - x[:, None, n:, :], axis=-1)
            u = (sigma / np.minimum(d, 10.0)) ** 6
            edge = 4 * eps * (u * u - u - (sigma / 10.0) ** 12 + (sigma / 10.0) ** 6)
            np.testing.assert_allclose(edge.sum(axis=(1, 2)), data["lj"], rtol=0, atol=1e-8)
            frames = []
            for index, xyz in enumerate(x):
                strongest = np.unravel_index(np.abs(edge[index]).argmax(), edge[index].shape)
                i, j = map(int, strongest)
                frames.append(
                    dict(
                        x=xyz.round(6).tolist(),
                        ref=data["reference"][index, 2].tolist(),
                        kind=int(orig["meta"][index, 1]),
                        min=float(data["minimum"][index]),
                        lj=float(data["lj"][index]),
                        terms={key: float(data[key][index]) for key in MODELS},
                        pair=[i, j + n, float(d[index, i, j]), float(edge[index, i, j])],
                    )
                )
            info = results["pairs"][str(k)]
            if len(frames) != info["groups"]["all"]["count"]:
                raise ValueError("Missing geometry")
            out[k] = dict(
                n=n,
                z=left["z"] + right["z"],
                types=[labels[str(v["type"])]["label"] for v in rows],
                bonds=bonds,
                frames=frames,
                worst=info["worst"]["index"],
                metrics=info["groups"]["all"]["models"],
            )
    return out


def system(root):
    obj = read(root / "analysis/contacts.json")
    answer = {}
    for key in ("point", "cloud"):
        detail = read(root / f"analysis/dynamics/{key}/checks.json")["dynamics"]
        trace = np.array(detail["nve"])
        y = trace[:, 1].tolist()
        drift = ((trace[:, 4] - trace[0, 4]) / 7800).tolist()
        np.testing.assert_allclose(np.max(np.abs(drift)), obj[key]["max_drift"], rtol=0, atol=1e-12)
        answer[key] = dict(
            temp=y,
            drift=drift,
            pressure=trace[:, 5].tolist(),
            contact=[s["min_A"] for s in obj[key]["snapshots"]],
            ion=[s["ammonium_N_acetate_O"]["median"] for s in obj[key]["snapshots"]],
        )
    return answer


def report(args):
    screened = read(args.challenge / "analysis/verification.json")
    if screened["static_values"] != 5600 or screened["entries"] != 160:
        raise ValueError("Incomplete stress test")
    transfer = read(args.penetration / "analysis/penetration.json")
    evidence = read(args.route / "analysis/route_report.json")
    d = dict(
        primary=metric_groups(evidence["base"]),
        challenge=metric_groups(read(args.challenge / "analysis/challenge_report.json")["groups"]),
        shards={},
        scan={},
        pairs=geometries(args.matched),
        system=system(args.periodic),
        examples={},
    )
    for arm in ("b7s", "b7e"):
        m = read(args.route / f"shards/{arm}/manifest.json")
        counts = {k: v["parameters"] for k, v in m["files"].items()}
        if sum(counts.values()) != m["parameters"]:
            raise ValueError("Unexpected model size")
        d["shards"][arm] = counts
    for key in ("scan", "external"):
        for group, t in transfer[key].items():
            d["scan"][key + "_" + group] = [
                t["n"],
                t["pairs"],
                *[t["stats"][k]["pair_mae"] for k in ("b5all", "b7s", "native")],
            ]
    catalogue = read(args.kit / "proof/catalogue.json")
    for key, v in catalogue.items():
        item = read(args.kit / f"proof/{key}.json")
        d["examples"][key] = dict(
            example=v["example"],
            model=v["model"],
            full=v["kind"] == "system",
            compact=v["compact"],
            flags=item["flags"],
            files=len(item["native"]),
            instances=item["molecules"],
            calls=item["inferences"],
        )
    if len(d["examples"]) != 12:
        raise ValueError("Missing export example")
    template = Path(__file__).with_name("review.html.in").read_text()
    data = json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    if template.count("__RESULTS__") != 1:
        raise ValueError("Invalid template")
    args.out.write_text(template.replace("__RESULTS__", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("route", "challenge", "penetration", "periodic", "matched", "kit", "out"):
        p.add_argument(name, type=Path)
    report(p.parse_args())
