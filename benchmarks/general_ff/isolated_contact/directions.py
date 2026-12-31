"""Separate wrong axial signs from whole-vector reversals, without refitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from contact_direction.report import geometry
from field_response import common as c
from generalization import paired
from medium_contacts import panel
from paired_overlap import evaluate, train
from split_readout.kernel import checked

SPEC = "c0bbd13cc9eb90b79a42001b7c38ad1a192407869fa79cc7e1a1e51eed6adfa3"
LOCK = "8c52dfa5a4f8e5bac633fb446f5a5ee54384c0e4bed08a4ed09aad8b517b1fbc"
EVAL = "71b73f06543767563c4b8a0a3ddab2a9f9138caba59e8df7262d5bf1fe9cc598"


def project(f, axes):
    return np.einsum("ij,ikj->ik", f, axes)


def signs(ref, parent, test, axes, indices, names):
    u, v, w = [project(f, axes) for f in (ref, parent, test)]
    before = u * v < 0
    after = u * w < 0
    add = (~before) & after
    remove = before & ~after
    lo, hi = paired.endpoint((after.astype(float) - before), names)
    report = {}
    for j, key in enumerate(("contact", "scan", "vector")):
        report[key] = dict(
            baseline=int(before[:, j].sum()),
            wrong=int(after[:, j].sum()),
            new=indices[add[:, j]].tolist(),
            resolved=indices[remove[:, j]].tolist(),
            interval=[float(lo[j]), float(hi[j])],
            new_above_unit=int(np.sum(add[:, j] & (np.linalg.norm(ref, axis=-1) >= 1.0))),
        )
    return report


def phase(a, doc, report, phase):
    p, ids, rows, t, j, token = evaluate.align(a, doc, phase)
    prior = report["splits"][phase]
    checked(prior["labels"] == token, "Different supervision")
    out = {}
    for i, level in enumerate(("near", "middle", "far")):
        pose = slice(i, None, 3)
        g = [geometry(doc, i, r) for _, r in rows]
        evidence = {}
        details = {}
        norms = {}
        for key in ("j", "s", "p"):
            ref = (j if key == "j" else t)[pose, 1:]
            effective = np.linalg.norm(ref, axis=1)
            checked(np.all(effective > 0), "Missing reference direction")
            true = ref / effective[:, None]
            axes = np.stack(
                [np.stack([r["contact"] for r in g]), np.stack([r["scan"] for r in g]), true],
                axis=1,
            )
            parent = p[evaluate.PARENT[key]][pose, 1:]
            norms[key] = dict(
                minimum=float(effective.min()),
                maximum=float(effective.max()),
                above_unit=int((effective >= 1).sum()),
            )
            variants = dict(contact=p[key + "_contact"][pose, 1:])
            if key != "j":
                variants["move"] = p[key + "_move_contact"][pose, 1:]
                variants["isolated"] = parent
                rest = p["r" + key + "78"][pose, 1:] - (p["j_contact"] - p["j72"])[pose, 1:]
                np.testing.assert_allclose(
                    rest + p["j_contact"][pose, 1:], parent, rtol=0, atol=1.0e-10
                )
            for name, test in variants.items():
                group = key + "_" + name
                evidence[group] = signs(ref, parent, test, axes, ids["indices"], ids["names"])
                if name == "isolated":
                    checked(
                        all(not x["new"] and not x["resolved"] for x in evidence[group].values()),
                        "Changed totals",
                    )
                if key != "j" and name == "contact" and i == 0:
                    loc = (
                        (project(ref, axes)[:, 0] > 0)
                        & (project(parent, axes)[:, 0] > 0)
                        & (project(test, axes)[:, 0] < 0)
                    )
                    checked(
                        ids["indices"][loc].tolist()
                        == prior["attraction"][key]["_contact"]["new_keys"],
                        "Unreproduced attraction",
                    )
                    for y in np.flatnonzero(loc):

                        def sample(z):
                            v = project(z, axes)[y]
                            size = np.linalg.norm(z[y])
                            return dict(
                                force=float(size),
                                contact=float(v[0]),
                                scan=float(v[1]),
                                cosine=float(v[2] / size),
                            )

                        details[str(ids["indices"][y])] = dict(
                            mode=key,
                            pair=g[y]["kind"],
                            ratio=g[y]["ratio"],
                            contacts=g[y]["count"],
                            ref=sample(ref),
                            parent=sample(parent),
                            pred=sample(test),
                        )
        out[level] = dict(direction=evidence, details=details, reference=norms)
    print(
        phase,
        {
            k: [
                (v[m]["baseline"], v[m]["wrong"], len(v[m]["new"]))
                for m in ("contact", "scan", "vector")
            ]
            for k, v in out["near"]["direction"].items()
        },
    )
    return out


def run(a):
    checked(c.digest(a.destination / "evidence/spec.md") == SPEC, "Wrong plan")
    report = c.read(a.root / "records/evaluation.json", EVAL)
    a.pin = LOCK
    checked(
        report["pin"] == LOCK and report["code"] == c.digest(evaluate.__file__), "Different model"
    )
    doc = panel.inputs(a.contacts)
    result = {k: phase(a, doc, report, k) for k in train.COUNTS}
    print(
        c.save(
            a.destination / "records/directions.json",
            dict(spec=SPEC, evaluation=EVAL, program=c.digest(__file__), splits=result),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("destination", "root", "history", "contacts", "previous", "forces", "joint"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
