"""Check the 151 forecasts, then exercise the sealed parameters in the stock test harness."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_axis_balance as cases
import native_axis_deformation as checks
import native_recovered as engines
import native_three_work as native
from axis_balance import motion, panel, species_fit, species_labels
from deformation_native import codec, validation
from field_response.common import digest, require, save
from native_rank.validation import peak
from permanent_export import topology
from three_axis import export, fixtures, forecast


def check_pair(name, top, graphs, params, lmp):
    positions, centers, permutations, trace = cases.probes(name)
    source = [graphs[name], graphs["H2O"]]
    rows, tables = zip(*(motion.apply(row, params) for row in source), strict=True)
    for row, base, table in zip(rows, source, tables, strict=True):
        if base is graphs["H2O"] or base is graphs["NMe3"]:
            require(base is row and not np.any(table.sites), "Control changed")

    def files(h, skew):
        return export.native(top, rows, cases.pair(name, h, skew), "graph")

    original = files(0.0, False)
    configured = codec.inject(original, rows, tables)
    for h, skew in ((-0.38, True), (0.006, False), (0.28, True)):
        trial = codec.inject(files(h, skew), rows, tables)
        require(
            all(trial[k] == configured[k] for k in ("system.prm", "system.in"))
            and trial["system.data"].split("MNXdeform\n")[-1]
            == configured["system.data"].split("MNXdeform\n")[-1],
            "Coordinates changed a table",
        )
    with tempfile.TemporaryDirectory() as folder:
        measured, _ = native.parent.native(lmp, Path(folder) / "active", configured, positions)
        errors = checks.validate(rows, tables, measured, centers, permutations, trace)
        indices = list(centers.values())
        subset = positions[indices]
        off, _ = native.parent.native(lmp, Path(folder) / "disabled", original, subset)
        e, f = zip(*(validation.derivatives(rows, [None, None], p) for p in subset), strict=True)
        errors["off"] = max(peak(e - off[2][:, 1]), peak(f - off[1]))
        require(errors["off"] < 1.0e-8, "Disabled response changed")
        if name == "NMe3":
            for i in range(4):
                cols = slice(1, None) if i == 2 else slice(None)
                np.testing.assert_allclose(
                    measured[i][indices, cols], off[i][:, cols], atol=1e-9, rtol=0
                )
    return dict(
        frames=len(positions) + len(subset),
        errors=errors,
        permutations=len(permutations),
        strain=6 * len(subset),
    )


def run(a):
    torch.set_num_threads(1)
    require(digest(a.lmp) == engines.EXTENDED, "Unexpected engine")
    models, params, seal = species_fit.frozen(a.root, a.source, a.response)
    for row in species_labels.rows(a.root, True):
        values = species_fit.predictions(row, models, params)
        require(
            species_fit.hash_row(row, values) == seal["predictions"][row["uid"]], "Changed forecast"
        )
    old, control, token = native.load(a.tables, 2)
    graphs = {k: control["tables"][ref] for k, ref in old.refs.items()}
    graphs.update(models[0])
    request = fixtures.request(2, ("H2O", "NMe3"))
    request["templates"].update({k: forecast.smiles(*v[:2]) for k, v in panel.SPECIES.items()})
    top = topology.decode(request)
    results = {}
    for name in (*panel.SPECIES, "NMe3"):
        result = check_pair(name, top, graphs, params, a.lmp)
        print(name, result["frames"], max(result["errors"].values()), flush=True)
        results[name] = result
    count = sum(r["frames"] for r in results.values())
    require(count == 3096, "Incomplete coverage")
    print(
        save(
            a.root / "records/native.json",
            dict(
                lock=digest(a.root / "records/lock.json"),
                source=token,
                implementation=digest(motion.__file__),
                engine=engines.EXTENDED,
                validation=digest(validation.__file__),
                program=digest(__file__),
                harness=digest(checks.__file__),
                frames=count,
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "response", "tables", "lmp"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
