"""Export rigid finite LAMMPS clusters including intramolecular distant neighbors."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from native_rank import export, reference, selection
from native_release import finite
from native_tables import inference
from native_tables.export import request
from nonbonded.identity import digest, parse, read, save
from nonbonded.induction import ELECTRIC, exclusions

SPEC = "49ba57288e00675570c6ecf812ca5f4c8490b8ba2a4be61b4a14acae102c48e8"


def decode(req):
    cfg = selection.flags(req)
    items = finite.decode(
        dict(
            mode="mutual" if req["polarization"] else "static",
            molecules=req["molecules"],
            steps=req["steps"],
            **selection.profile(req),
        ),
        dinitrogen=True,
    )
    unique = dict.fromkeys(s for s, _ in items.values())
    elements = sorted({z for s in unique for z in parse(s)["z"]})
    return cfg, items, elements


@torch.inference_mode()
def reference_zero(params):
    """Return isolated rigid energies. A lone polarization group has zero direct field."""
    amoeba = export.use_amoeba(params["settings"])
    per_body = {}
    source = torch.as_tensor(params["initial"], dtype=torch.float64).unsqueeze(0)
    start = 0
    for name, row in params["molecules"].items():
        n = len(row["z"])
        x = source[:, start : start + n]
        start += n
        value = 0.0
        count = 0
        if amoeba:
            i, j = np.nonzero(np.triu(~exclusions(row), 1))
            count = len(i)
            if count:
                q = x.new_tensor(row["q"])
                mu, quad = reference.moments({name: row}, x, original=True)
                value = (
                    ELECTRIC
                    * reference.permanent(
                        x, q, mu, quad, torch.from_numpy(i), torch.from_numpy(j)
                    ).item()
                )
        per_body[name] = dict(distant_pairs=count, pe=value)
    if start != source.shape[1]:
        raise ValueError("Body count mismatch")
    total = sum(a["pe"] for a in per_body.values())
    if not np.isfinite(total):
        raise ValueError("Invalid monomer reference")
    return dict(unit="kcal/mol", reference_pe=total, bodies=per_body, rigid_only=True)


def render(dest, req, items, model, meta):
    report = export.render(dest, req, items, model, meta)
    deck = read(dest / "deck.json", report["deck"])
    params = read(dest / "parameters.json", deck["parameters"])
    shift = reference_zero(params)
    params.update(interaction=shift, cluster_spec=SPEC)
    code = dest / "system.in"
    with code.open("a") as stream:
        # Keep raw thermo columns and forces. Provide the rigid interaction
        # at the final frame as an explicit native LAMMPS scalar.
        stream.write(
            f"variable isolated equal {shift['reference_pe']:.17g}\n"
            "variable interaction equal pe-v_isolated\n"
            'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
        )
    deck["files"]["system.in"] = digest(code)
    deck.update(parameters=save(dest / "parameters.json", params), cluster_spec=SPEC)
    report.update(deck=save(dest / "deck.json", deck), cluster_spec=SPEC, interaction=shift)
    save(dest / "inference.json", report)
    return report


def execute(root, req, destination=None, *, slice_only=False):
    cfg, items, elements = decode(req)
    plan = selection.plan(root, cfg, elements)
    if destination is None:
        return plan
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "compiled"
        if slice_only:
            inference.copy_selection(root, stage, plan)
        else:
            plan = render(stage, req, items, selection.load(root, plan), plan)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return plan


def main(argv=None, default=Path("weights")):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=default)
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--plan", action="store_true")
    out.add_argument("--slice", type=Path)
    out.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    report = execute(
        a.weights, request(a.request), a.out or a.slice, slice_only=a.slice is not None
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
