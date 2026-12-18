"""Apply a fixed per-graph site solution to a matched, isolated native input."""

from __future__ import annotations

import shutil

import numpy as np

from field_response import common as c
from field_response import fit, induced
from native_rank import export
from rank_three import design

FILES = {"system.in", "system.data", "system.prm", "system.key"}


def inputs(root, stamp):
    data = c.read(root / "records/fits.json", stamp)
    graphs = c.roster(root, fit.GRAPHS)
    c.require(
        data["spec"] == c.SPEC
        and data["graphs"] == fit.GRAPHS
        and data["pilot"] == fit.PILOT
        and data["source"] == c.digest(fit.__file__)
        and data["induced"] == c.digest(induced.__file__)
        and len(data["records"]) == 24,
        "Unrecognized field solution",
    )
    for (row, rec, h), values in zip(
        fit.quantum_records(root, data["parts"]), data["records"], strict=True
    ):
        c.require(
            h == values["quantum"]
            and row["index"] == values["index"]
            and rec["tensor"] == values["target"]
            and all(row[m] == values["values"][m]["alpha"] for m in ("r1", "element")),
            "Changed quantum system or source sites",
        )
    return graphs, data["records"]


def transform(molecules, graphs, solutions, mode):
    c.require(mode in induced.ARMS, "Unsupported correction")
    for table in molecules.values():
        entry = graphs["maps"][table["smiles"]]
        i = entry["index"]
        row = graphs["records"][i]
        found = solutions[i]
        n = len(row["z"])
        atoms = np.asarray(entry["to_parent"], int)
        c.require(
            row["index"] == found["index"] == i
            and sorted(atoms.tolist()) == list(range(n))
            and table["thole"] == c.THOLE
            and table["net"] == 0
            and table["z"] == np.asarray(row["z"])[atoms].tolist(),
            "Wrong graph transfer",
        )
        np.testing.assert_allclose(table["alpha"], np.asarray(row["r1"])[atoms], rtol=0, atol=1e-11)
        alpha = np.asarray(found["values"][mode]["alpha"], float)
        c.require(
            alpha.shape == (n,) and (alpha > c.LOW).all() and (alpha < c.HIGH).all(),
            "Unstable site",
        )
        table["alpha"] = alpha[atoms].tolist()


def render(src, dest, old, req, names, info, graphs, solutions, mode, token):
    previous = c.read(src / "inference.json", old["inference"])
    params, deck = design.verify_input(src, req, names, info)
    c.require(
        set(deck["files"]) == FILES
        and all(c.digest(src / k) == h for k, h in deck["files"].items())
        and export.parameters(params["molecules"]) == (src / "system.prm").read_text(),
        "Unverified original deck",
    )
    adjust = dict(
        spec=c.SPEC,
        mode=mode,
        solutions=token,
        reference_input=old["inference"],
        additional_graph_calls=0,
        scope="per_graph_diagnostic",
    )
    transform(params["molecules"], graphs, solutions, mode)
    dest.mkdir(parents=True)
    for k in ("request.json", "system.in", "system.data", "system.key"):
        shutil.copyfile(src / k, dest / k)
    (dest / "system.prm").write_text(export.parameters(params["molecules"]))
    items = {k: c.digest(dest / k) for k in FILES}
    label = c.save(dest / "parameters.json", params)
    new = dict(deck, files=items, parameters=label, site_override=adjust)
    key = c.save(dest / "deck.json", new)
    c.save(dest / "inference.json", dict(previous, deck=key, site_override=adjust))
    design.verify_input(dest, req, names, dict(info, site_override=adjust))
    return new
