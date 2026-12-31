"""Reconcile all native inputs, the gradient fits and the locked three-body controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response import data, fit, induced, rewrite
from r1_response import three_body
from rank_three import audit

CONTROLS = "d3a7395d888523be951d93b673d202e76ed15046653f485d849600b6c2fb4c17"


def reference(existing, parent):
    baseline = c.read(parent / "evaluation/transfer.json", CONTROLS)
    c.require(
        baseline["native"] == data.NATIVE
        and baseline["base"] == three_body.CONTROL
        and baseline["source"] == c.digest(three_body.__file__),
        "Wrong controls",
    )
    values = baseline["values"]
    meta = c.read(existing / "records/results-65A.json", three_body.CONTROL)
    p = existing / "records/results-65A.npz"
    c.require(c.digest(p) == meta["arrays"], "Different trimer data")
    with np.load(p, allow_pickle=False) as z:
        tags = z["tags"].tolist()
        ref = z["three_reference"]
        groups = z["groups"]
        original = z["original"]
    c.require(
        set(tags) == set(values)
        and len(tags) == len(values) == 69
        and [values[t]["reference"] for t in tags] == ref.tolist()
        and (groups == 1).sum() == 3,
        "Reference alignment",
    )
    return tags, ref, groups, original, values


def verify(root, parent, work, original, driver, token, pilot, results):
    graphs, solutions = rewrite.inputs(root, token)
    source = c.read(parent / "records/native-full.json", data.NATIVE)
    p = c.read(root / "records/native-pilot.json", pilot)
    r = c.read(root / "records/native-full.json", results)
    s = r["signature"]
    c.require(
        s == p["signature"]
        and r["pilot"] == pilot
        and p["pilot"] is None
        and sorted(r["order"]) == list(range(69))
        and r["order"][: len(p["order"])] == p["order"]
        and all(r["cases"][t] == v for t, v in p["cases"].items())
        and s["source"] == c.digest(driver)
        and s["spec"] == c.SPEC
        and s["native"] == data.NATIVE
        and s["solutions"] == token
        and s["rewrite"] == c.digest(rewrite.__file__)
        and s["audit"] == c.digest(audit.__file__)
        and set(r["cases"]) == set(source["cases"])
        and len(r["cases"]) == 69,
        "Unverified cases",
    )
    maxima = []
    numerics = []
    changes = []
    values = {}
    for tag, modes in r["cases"].items():
        c.require(set(modes) == set(induced.ARMS), "Missing mode")
        values[tag] = {}
        for mode, case in modes.items():
            summary = audit.parity(case["parts"], "P2")
            c.require(summary == case["summary"], "Unmatched nonadditive energy")
            values[tag][mode] = summary["nonadditive"]
            for k, part in case["parts"].items():
                path = work / mode / tag / k
                src = path / "input"
                dest = path / "engine"
                prev = original / tag / k / "input"
                old = source["cases"][tag]["parts"][k]
                ancestor = c.read(prev / "inference.json", old["inference"])
                before = c.read(prev / "deck.json", ancestor["deck"])
                params = c.read(prev / "parameters.json", before["parameters"])
                rewrite.transform(params["molecules"], graphs, solutions, mode)
                model = c.read(src / "inference.json", part["inference"])
                deck = c.read(src / "deck.json", model["deck"])
                correction = dict(
                    spec=c.SPEC,
                    mode=mode,
                    solutions=token,
                    reference_input=old["inference"],
                    additional_graph_calls=0,
                    scope="per_graph_diagnostic",
                )
                c.require(
                    model == dict(ancestor, deck=model["deck"], site_override=correction)
                    and deck
                    == dict(
                        before,
                        parameters=deck["parameters"],
                        files=deck["files"],
                        site_override=correction,
                    )
                    and c.read(src / "parameters.json", deck["parameters"]) == params
                    and model["request"] == c.digest(src / "request.json")
                    and (src / "system.prm").read_text()
                    == rewrite.export.parameters(params["molecules"])
                    and set(deck["files"]) == rewrite.FILES
                    and all(
                        c.digest(src / f) == c.digest(dest / f) == h
                        and (f == "system.prm" or h == before["files"][f])
                        for f, h in deck["files"].items()
                    )
                    and c.read(path / "result.json") == part
                    and c.digest(dest / "frames.dump") == part["frames"]
                    and c.digest(dest / "log.lammps") == part["log"],
                    "Stale trimer input or output",
                )
                maxima.append(part["maximum"])
                numerics.extend(part["numerics"].values())
                changes.append(case["checks"][k])
    checks = dict(
        cases=len(maxima),
        maxima={k: max(z[k] for z in maxima) for k in maxima[0]},
        permanent_change=max(z["permanent"] for z in changes),
        max_alpha=max(z["max_alpha"] for z in changes),
        minimum_eigenvalue=min(z["minimum_eigenvalue"] for z in numerics),
        residual=max(z["residual"] for z in numerics),
    )
    c.require(
        checks["cases"] == 1104
        and checks["minimum_eigenvalue"] > 0
        and checks["residual"] <= 1.0e-10
        and checks["permanent_change"] < 1e-9
        and max(checks["maxima"][k] for k in ("energy", "terms", "force")) < 5e-5,
        "Native parity failed",
    )
    return values, checks, solutions


def report(tags, ref, groups, original, values):
    models = {
        m: np.array([values[k][m] for k in tags]) for m in values[tags[0]] if m != "reference"
    }
    panels = {}
    for name, idx in {
        "all": groups > 0,
        "water": groups == 1,
        "other": groups != 1,
        "unrepaired": original,
    }.items():
        panel = three_body.panel(groups[idx], ref[idx], {m: z[idx] for m, z in models.items()})
        keys = np.asarray(tags)[idx]
        panel["worst"] = {
            m: str(keys[np.argmax(abs(z[idx] - ref[idx]))]) for m, z in models.items()
        }
        contrasts = {}
        for left, right in [
            ("r1_iso", "r1"),
            ("element_iso", "element"),
            ("r1_iso", "element_iso"),
            ("dipole", "r1_iso"),
            ("gradient", "dipole"),
            ("gradient", "element"),
            ("gradient", "r1"),
        ]:
            result = three_body.panel(
                groups[idx], ref[idx], dict(r1=models[left][idx], element=models[right][idx])
            )
            contrasts[left + "-" + right] = {
                k: result[k] for k in ("improved", "difference", "interval")
            }
            if result["groups"] < 2:
                contrasts[left + "-" + right]["interval"] = None
        if panel["groups"] < 2:
            panel["interval"] = None
        panels[name] = dict(panel, contrasts=contrasts)
    return panels


def properties(rows):
    out = {}
    for k in rows[0]["values"]:
        results = [r["values"][k] for r in rows]
        out[k] = {
            name: float(np.mean([z[name] for z in results]))
            for name in ("uniform", "mixed", "gradient", "full", "relative")
        }
        out[k]["iso_mae"] = float(
            np.mean(
                [
                    abs(z["isotropic"] - induced.isotropic(np.array(r["target"])))
                    for r, z in zip(rows, results, strict=True)
                ]
            )
        )
        if k in ("dipole", "gradient"):
            out[k].update(
                deficient=sum(r["info"][k]["nullity"] > 0 for r in rows),
                nullity=sum(r["info"][k]["nullity"] for r in rows),
                variables=sum(r["info"][k]["variables"] for r in rows),
                worst_condition=max(r["info"][k]["condition"] for r in rows),
                boundary=sum(r["optim"][k]["boundary"] for r in rows),
                optimality=max(r["optim"][k]["gradient"] for r in rows),
            )
    return out


def run(root, existing, parent, work, original, driver, token, pilot, results):
    new, checks, rows = verify(root, parent, work, original, driver, token, pilot, results)
    tags, ref, groups, mask, values = reference(existing, parent)
    for tag in tags:
        values[tag].update(new[tag])
    panels = report(tags, ref, groups, mask, values)
    stats = properties(rows)
    print(stats, checks)
    for k, p in panels.items():
        print(k, {m: round(z["mae"], 5) for m, z in p["scores"].items()})
    print(
        c.save(
            root / "records/results.json",
            dict(
                spec=c.SPEC,
                source=c.digest(__file__),
                solutions=token,
                graphs=fit.GRAPHS,
                pilot=pilot,
                native=results,
                controls=CONTROLS,
                groups=panels,
                checks=checks,
                response=stats,
                values=values,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "existing", "parent", "work", "original", "driver"):
        p.add_argument(k, type=Path)
    for k in ("token", "pilot", "results"):
        p.add_argument(k)
    run(**vars(p.parse_args()))
