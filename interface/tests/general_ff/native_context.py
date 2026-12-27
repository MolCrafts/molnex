"""End-to-end offline graph, projected context and native MD tests for the matched switch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cross_domain.context import hidden, parameters
from cross_domain.deploy import infer
from cross_domain.freeze import LOCK, OUT, require
from medium.shards import load
from native_short_range import matrix
from nonbonded.identity import digest, read, save
from nonbonded.pair_export import NAMES, common_row, cross_inputs
from nonbonded.tables import MANIFEST
from reference import ELEMENTS


def run(args):
    model, _ = load(args.production / "shards/b8m", ELEMENTS, "joint", expected_hash=MANIFEST)
    context = {}
    choices = {k: require(args.profile, k) for k in ("static", "mutual")}

    def test_case(root, production, folder, name, x, a, b, steps, mode):
        n = len(a["q"])
        request = folder.parent / (folder.name + ".json")
        save(
            request,
            dict(
                steps=steps,
                mode=mode,
                molecules=[
                    dict(smiles=r["smiles"], xyz=y.tolist()) for r, y in ((a, x[:n]), (b, x[n:]))
                ],
            ),
        )
        infer(args.profile, production, request, folder)
        request.replace(folder / "request.json")
        actual = read(folder / "parameters.json")["molecules"]
        left, right = cross_inputs(*[actual[q] for q in NAMES])
        error = 0.0
        all_sites = []
        for r, k in zip((a, b), NAMES, strict=True):
            s = r["smiles"]
            if s not in context:
                context[s] = hidden(r, model)[1]
            w, t = choices[mode]
            cat, fields = parameters(r, context[s], t, w)
            np.testing.assert_array_equal(actual[k]["category"], cat)
            for key, value in common_row(r, mode == "mutual").items():
                if key in ("q", "core", "grid", "alpha"):
                    error = max(error, float(np.max(abs(np.asarray(value) - actual[k][key]))))
                elif value != actual[k][key]:
                    raise ValueError((name, k, key))
            all_sites.append((cat, fields))
        for i, ci in enumerate(all_sites[0][0]):
            for j, cj in enumerate(all_sites[1][0]):
                for obs, ref in (
                    (left[i, j, 3:], all_sites[0][1][i, cj]),
                    (right[i, j, 3:], all_sites[1][1][j, ci]),
                ):
                    error = max(error, float(np.max(abs(obs - ref))))
        if error > 1e-10:
            raise ValueError("Incorrect pair assignment")
        return digest(folder / "deck.json"), error

    matrix(args, test_case, LOCK, OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("profile", "root", "production", "output", "lmp"):
        p.add_argument(k, type=Path)
    p.add_argument("--lib", required=True)
    run(p.parse_args())
