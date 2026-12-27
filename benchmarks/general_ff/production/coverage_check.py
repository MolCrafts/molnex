"""Compare R1 and the pilot on the complete held source archive and distinct scaffolds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from coverage_report import read_all

from medium.broad import METHODS, OLD, ROUTE, part, verify_records
from medium.scaffold_summary import DIAGNOSTIC, collapsed, describe, masks, split, unique_index
from medium.validate_reference import checked, digest, read
from production.freeze import ORIGINAL
from production.panel_tables import inventory
from production.validation_panel import NINE
from train import save_json

PILOT_COVERAGE = "32520af542526c4e1e2982edadb586004728aacbe18a4b8eced2b47c14cd3d82"
GEOMETRY = "d4778ef0d08fb80d0c5068d703de2c52257dff2ae172627517eab4acd7e372f4"


def membership(root, scale, route, challenge, conditioned):
    checked(scale / "analysis/coverage/manifest.json", OLD)
    metadata, base = read_all(scale)
    books, _ = inventory(root, conditioned, route, challenge)
    diag = read(checked(scale / "diagnostic.json", DIAGNOSTIC))
    blocked = {r[3].encode() for r in diag["records"]}
    extra = read(checked(scale / "external/panel.json", NINE))
    blocked.update(r["group"].encode() for r in extra["records"])
    order = base["uid"].argsort()
    ids = base["uid"][order]
    groups = {}
    for key, (_, rows) in books.items():
        uids = [r["uid"].encode() for r in rows]
        positions = order[np.searchsorted(ids, uids)]
        np.testing.assert_array_equal(base["uid"][positions], uids)
        np.testing.assert_array_equal(base["net"][positions], [r["net"] for r in rows])
        np.testing.assert_array_equal(base["n"][positions], [len(r["z"]) for r in rows])
        np.testing.assert_array_equal(base["group"][positions], [r["group"].encode() for r in rows])
        groups[key] = positions
        if key not in ("independent", "alternate"):
            blocked.update(base["group"][positions])
    selected = set(base["group"][groups["independent"]])
    if len(selected) != 1152 or not set(base["group"][groups["alternate"]]) < selected:
        raise ValueError("New conformers do not share their source graphs")
    clean = split(base, metadata["tags"], blocked, selected)
    previous = read(checked(conditioned / "geometry/report.json", GEOMETRY))
    frames = []
    for i in range(8):
        with np.load(checked(conditioned / f"geometry/{i}.npz", previous["files"][str(i)])) as data:
            frames.append(data["records"])
    records = np.concatenate(frames)
    np.testing.assert_array_equal(records["uid"], base["uid"])
    np.testing.assert_array_equal(records["net"], base["net"])
    distance = records["distances"]
    invalid = (distance[:, 0] < 0.4) | (distance[:, 1] > 4.0)
    if invalid.sum() != previous["bonds"]["flagged"] or invalid.sum() != 80:
        raise ValueError("Changed source geometry flags")
    diagnostic = dict(
        held=len(base),
        scaffolds=len(np.unique(base["group"])),
        excluded=int((~clean).sum()),
        clean=int(clean.sum()),
        clean_scaffolds=len(np.unique(base["group"][clean])),
        new_scaffolds=len(selected),
        prior_overlap=len(blocked & selected),
        monitor_overlap=len(
            set(base["group"][base["tag"] == metadata["tags"].index("historic")]) & selected
        ),
        flagged=int(invalid.sum()),
        new_flagged=int(invalid[groups["independent"]].sum()),
        geometry=GEOMETRY,
        catalogue=OLD,
        selection=digest(root / "independent/selection.json"),
    )
    return metadata, base, clean, invalid, diagnostic


def comparisons(base, control, candidate, mask):
    index, count = unique_index(base["group"][mask])
    scores = {}
    for name in ("b8m", "b8m_full", "b8m_direct"):
        j = METHODS.index(name)
        a = candidate["scores"][mask, j, :2]
        b = control["scores"][mask, j, :2]
        scores[name] = dict(
            molecule=describe(a, b),
            scaffold=describe(collapsed(a, index, count), collapsed(b, index, count)),
        )
    return dict(
        count=int(mask.sum()), scaffolds=len(count), largest=int(count.max()), comparison=scores
    )


def run(root, scale, route, challenge, conditioned, audit_only=False):
    _, base, clean, flags, diagnostic = membership(root, scale, route, challenge, conditioned)
    path = root / "analysis/held-audit.json"
    if path.exists() and read(path) != diagnostic:
        raise ValueError("Changed held sample")
    save_json(diagnostic, path)
    print("audit", diagnostic, flush=True)
    if audit_only:
        return
    pilot = conditioned / "prior/coverage"
    head = read(checked(pilot / "manifest.json", PILOT_COVERAGE))
    out = root / "coverage"
    result = read(out / "report.json")
    meta = read(checked(out / "manifest.json", result["manifest"]))
    if (
        meta["model"] != read(root / "analysis/frozen.json")["source"]
        or head["model"] != ORIGINAL
        or any(
            head[k] != meta[k]
            for k in ("catalogue", "code", "columns", "methods", "physical", "effective")
        )
        or meta["methods"] != list(METHODS)
        or meta["columns"][:2] != ["esp_1.6", "dipole_D"]
    ):
        raise ValueError("Different protocol for source diagnostics")
    controls = route / "analysis/coverage"
    arm = read(checked(controls / "manifest.json", ROUTE))

    def merge(directory, manifest):
        return np.concatenate([part(directory, i, manifest["parts"][str(i)]) for i in range(8)])

    prior = merge(pilot, head)
    candidate = merge(out, meta)
    older = merge(controls, arm)
    error = max(verify_records(data, base, older) for data in (prior, candidate))
    sets = dict(masks(base))
    sets.update(
        historic=base["tag"] == 0,
        negative=base["net"] < 0,
        neutral=base["net"] == 0,
        positive=base["net"] > 0,
        flagged=flags,
        in_range=~flags,
    )
    groups = {}
    for category, allowed in (("all", np.ones(len(base), bool)), ("excluding_panels", clean)):
        for name, mask in sets.items():
            use = allowed & mask
            if use.any():
                groups[category + "/" + name] = comparisons(base, prior, candidate, use)
        print(
            category,
            groups[category + "/all"]["comparison"]["b8m"]["scaffold"]["mean_delta"],
            flush=True,
        )
    save_json(
        dict(
            audit=digest(path),
            pilot=PILOT_COVERAGE,
            manifest=result["manifest"],
            max_reference_error=error,
            groups=groups,
        ),
        out / "pilot-comparison.json",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for tag in ("root", "scale", "route", "challenge", "conditioned"):
        cli.add_argument(tag, type=Path)
    cli.add_argument("--audit-only", action="store_true")
    opts = cli.parse_args()
    run(opts.root, opts.scale, opts.route, opts.challenge, opts.conditioned, opts.audit_only)
