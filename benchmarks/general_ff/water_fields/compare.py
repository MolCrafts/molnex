"""Compare the leading-order, two-source work for each fixed monomer at the same geometry."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from recorded_sources import sources_for
from response_transfer import analyze
from response_transfer import decompose as d
from water_fields import setup as s

PROBE = "f80820e4a56bf070619d660a95af6eeac365ea36f14a6fbbdfa7d8aa496ae739"
EXTERNAL = "07f0cc6627ef26713c05b073390d520c03712aecedddd73a8879ebda4a7df53c"
KINDS = ("density", "point", "damped")


def receipt(root, token):
    rec = c.read(root / "records/electronic.json", token)
    head = rec["header"]
    code = sources_for(root / "records/electronic.json")
    sig = s.signature(code)
    require(
        len(token) == 64
        and all(head[k] == v for k, v in sig.items())
        and head["program"] == code(Path(__file__).with_name("external.py"))
        and c.digest(Path(__file__).with_name("external.py")) == EXTERNAL
        and head["pyscf"]["source"] == sig["solver"]
        and head["pyscf"]["threads"] == 1
        and head["pyscf"]["common"] == sig["common"]
        and set(rec["stamps"]) == set(s.TAGS)
        and rec["stamps"]["01a"] == PROBE
        and c.digest(analyze.__file__) == s.PROGRAM
        and c.digest(d.__file__) == s.SPLIT,
        "Different field reference",
    )
    return rec


def receiver(fields, r):
    require(
        len(fields) == 2 and fields[0].shape == fields[1].shape == (3, 3), "Two fields required"
    )
    mu, residual = d.solve(r, fields[1].ravel())
    a = -d.ELECTRIC * (fields[0].ravel() @ mu)
    v, other = d.solve(r, fields[0].ravel())
    b = -d.ELECTRIC * (fields[1].ravel() @ v)
    require(max(other, residual) < 1e-10 and abs(a - b) < 1e-9, "Nonreciprocal classical work")
    return float(0.5 * (a + b))


def partners(source, owners, i, others):
    return np.stack([source[owners == i][:, owners == j].sum(1) for j in others])


def score(reference, frame, alphas):
    ids = frame.fragments
    np.testing.assert_array_equal(ids, np.repeat(np.arange(3), 3))
    require(
        not frame.work.any()
        and reference["reciprocity"] < 1e-6
        and len(reference["sites"]) == 3,
        "Additional intramolecular work or inconsistent Coulomb energy",
    )
    point = d.source(frame)
    models = {}
    for name in d.LABELS:
        alpha = alphas[name]
        block = d.build(frame, alpha)
        thole = d.source(frame, alpha)
        water = []
        for i, source in enumerate(reference["sites"]):
            others = [k for k in range(3) if k != i]
            require(
                source["target"] == i
                and source["partners"] == others
                and source["mutual"] < 1e-5
                and source["checks"]["charge"] < 1e-8
                and source["checks"]["residual"] < 1e-7
                and max(p["difference"] for p in source["sources"].values()) < 1e-8,
                "Unconverged electronic source",
            )
            density = np.array([source["sources"][str(j)]["field"] for j in others])
            ff = dict(
                density=density,
                point=partners(point, ids, i, others),
                damped=partners(thole, ids, i, others),
            )
            n = np.repeat(ids == i, 3)
            a = block.local[n][:, n]
            values = {k: receiver(field, a) for k, field in ff.items()}
            denom = float(np.linalg.norm(density))
            require(denom > 0, "Missing external field")
            errors = {k: float(np.linalg.norm(v - density) / denom) for k, v in ff.items()}
            water.append(
                dict(target=i, reference=source["cross"], values=values, relative_field=errors)
            )
        total = {k: sum(m["values"][k] for m in water) for k in KINDS}
        target = reference["cross"]
        require(
            abs(sum(v["reference"] for v in water) - target) < 1e-10,
            "Inconsistent quantum total",
        )
        require(
            abs(d.independent(block)[1] - total["damped"]) < 1e-8,
            "Unmatched independent contributions",
        )
        terms = np.diff([target, *(total[k] for k in KINDS)]).tolist()
        require(
            abs(sum(terms) + target - total["damped"]) < 1e-10, "Broken signed decomposition"
        )
        models[name] = dict(receivers=water, total=total, shift=terms, reference=target)
    return models


def summarize(entries):
    out = {}
    for m in d.LABELS:
        rows = [item["models"][m] for item in entries]
        obs = [q for item in rows for q in item["receivers"]]
        mae = {}
        per_receiver = {}
        relative = {}
        for k in KINDS:
            mae[k] = float(np.mean([abs(r["total"][k] - r["reference"]) for r in rows]))
            per_receiver[k] = float(
                np.mean([abs(r["values"][k] - r["reference"]) for r in obs])
            )
            relative[k] = float(np.mean([r["relative_field"][k] for r in obs]))
        out[m] = dict(mae=mae, receivers=per_receiver, relative=relative)
    return out


def run(root, diagnostic, source, work, token):
    electronic = receipt(root, token)
    previous = c.read(diagnostic / "records/results.json", s.ANALYSIS)
    graphs, solutions, _, old = analyze.load(diagnostic, source)
    evidence = {}
    peak = 0.0
    raw = []
    fd = None
    for tag, x, params in s.geometry(root, source, work):
        pilot = tag == "01a"
        filename = "probe.json" if pilot else tag + ".json"
        rec = c.read(root / "records" / filename, electronic["stamps"][tag])
        require(
            rec["header"] == electronic["header"]
            and rec["parameters"] == params
            and rec["approval"] == (None if pilot else PROBE)
            and rec["tag"] == tag
            and [v["scale"] for v in rec["values"]] == list(s.SCALES),
            "Wrong scaled geometry",
        )
        if pilot:
            fd = rec["values"][0]["sites"][0]["fd"]["delta"]
            require(fd < 1e-4, "Wrong finite-difference response")
        base, alphas = analyze.frame(
            work / "gradient" / tag / "abc",
            old[tag]["gradient"]["parts"]["abc"],
            graphs,
            solutions,
        )
        np.testing.assert_array_equal(x.reshape(9, 3), base.x)
        entries = []
        for row in rec["values"]:
            scale = row["scale"]
            current = replace(base, x=s.expand(x, scale).reshape(9, 3))
            values = score(row, current, alphas)
            if scale == 1:
                for m, v in values.items():
                    error = abs(
                        v["total"]["damped"] - previous["records"][tag]["models"][m]["leading"]
                    )
                    peak = max(peak, error)
                    require(error < 1e-8, "Wrong leading term at native geometry")
            entries.append(dict(scale=scale, models=values, reference=row["cross"]))
            raw.append(row)
        evidence[tag] = entries
    reports = [
        dict(scale=r, models=summarize([v[j] for v in evidence.values()]))
        for j, r in enumerate(s.SCALES)
    ]
    all_sites = [p for r in raw for p in r["sites"]]
    checks = dict(
        native=peak,
        finite=fd,
        reciprocity=max(v["reciprocity"] for v in raw),
        mixed=max(p["mutual"] for p in all_sites),
        charge=max(p["checks"]["charge"] for p in all_sites),
        residual=max(p["checks"]["residual"] for p in all_sites),
        field=max(s["difference"] for p in all_sites for s in p["sources"].values()),
    )
    print(checks)
    for table in reports:
        print(
            table["scale"],
            {
                m: v["mae"]
                for m, v in table["models"].items()
                if m in ("element", "r1", "gradient")
            },
        )
    print(
        c.save(
            root / "records/results.json",
            dict(
                analysis=s.ANALYSIS,
                spec=s.SPEC,
                inputs=token,
                method=electronic["header"]["program"],
                source=c.digest(__file__),
                cases=evidence,
                summary=reports,
                checks=checks,
                kinds=list(KINDS),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "diagnostic", "source", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("token")
    run(**vars(p.parse_args()))
