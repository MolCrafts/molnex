"""Explain every 43C mismatch by replaying the default and gas windows independently."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from native_rank import contact, reference, validation
from nonbonded.identity import digest, read, save


def run(a):
    torch.set_num_threads(1)
    old = read(a.default / "index.json", a.before)
    new = read(a.gas / "index.json", a.after)
    validated = read(a.root / "evidence" / (a.gas.name + ".json"), a.check)
    if (
        old["spec"] != contact.LEGACY
        or new["spec"] != contact.SPEC
        or validated["index"] != a.after
        or old["binary"] != new["binary"]
    ):
        raise ValueError("Different protocols or binaries")
    legacy = old["records"]
    gas = new["records"]
    if set(legacy) != set(gas) or len(gas) != 816:
        raise ValueError("Coverage")
    failures = []
    rows = {}
    for name, num, mode, req, expected in contact.requests(contact.cases(a.root, a.contacts)):
        orig = legacy[name]
        final = gas[name]
        if not final["passed"]:
            raise ValueError(name)
        logs = []
        reference_values = []
        original = None
        for gas14, base in ((False, a.default), (True, a.gas)):
            root = base / name
            src = root / "input"
            meta = read(src / "inference.json")
            deck = read(src / "deck.json", meta["deck"])
            params = read(src / "parameters.json", deck["parameters"])
            profile = "gas14" if gas14 else None
            if not (
                read(src / "request.json", meta["request"])
                == {k: v for k, v in req.items() if gas14 or k != "profile"}
                and all(r.get("profile") == profile for r in (meta, deck, params))
                and all(digest(src / k) == v for k, v in deck["files"].items())
            ):
                raise ValueError(("Invalid inputs", name))
            if not gas14:
                original = params
            elif params != dict(original, profile="gas14"):
                raise ValueError(("Parameter change", name))
            with np.load(root / "observed.npz") as arrays:
                x, f, t = [arrays[k] for k in ("x", "f", "thermo")]
                if not gas14 and not orig["passed"]:
                    validation.compare(params, x, f, t, 0)
                np.testing.assert_allclose(x[0], params["initial"], atol=1e-10, rtol=0)
                logs.append(float(t[0, 1]))
                e, _, _ = reference.evaluate(params, x, original=True, grad=False)
                reference_values.append(float(e.sum()))
        error = (logs[1] - logs[0]) - (reference_values[1] - reference_values[0])
        delta = logs[0] - expected if expected is not None else None
        if not orig["passed"]:
            if not (
                delta is not None and abs(delta) > 1e-5 and "Reference energy" in orig["error"]
            ):
                raise ValueError(("Unexplained failure", name, orig))
            failures.append(name)
        if (
            not np.isfinite(error)
            or abs(error) > 1e-5
            or max(abs(x - y) for x, y in zip(logs, reference_values, strict=True)) > 1e-5
            or (expected is not None and abs(logs[1] - expected) > 1e-5)
            or (delta is not None and orig["passed"] != (abs(delta) <= 1e-5))
        ):
            raise ValueError((name, delta, error))
        rows[name] = dict(
            number=num,
            mode=mode,
            matched=orig["passed"],
            default=logs[0],
            gas=logs[1],
            old_minus_untruncated=delta,
            window=reference_values[0] - reference_values[1],
            residual=error,
            legacy=digest(a.default / name / "observed.npz"),
            legacy_input=digest(a.default / name / "input/inference.json"),
        )
    residual = max(abs(d["residual"]) for d in rows.values())
    biggest = max(rows, key=lambda k: abs(rows[k]["window"]))
    print(len(failures), residual, biggest, rows[biggest]["window"])
    print(
        save(
            a.root / "evidence/window.json",
            dict(
                program=digest(Path(__file__)),
                spec=contact.SPEC,
                before=a.before,
                after=a.after,
                check=a.check,
                failures=failures,
                peak_residual=residual,
                peak_window=biggest,
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "default", "gas"):
        p.add_argument(k, type=Path)
    for k in ("before", "after", "check"):
        p.add_argument(k)
    run(p.parse_args())
