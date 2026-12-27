"""Exercise only the extension directory and the isolated v3 source tree."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import molpy as mp
import numpy as np

DATA = "2f189a4ae36f13eae187829101a0b24a070622a972d85c3faac1c04f115b4d4e"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(valid, why):
    if not valid:
        raise ValueError(why)


def serialize(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
    return digest(path)


def request(row, pose=0, *, change=False):
    x = np.asarray(row["x"])[pose]
    mol = [
        dict(smiles=s, xyz=v.tolist())
        for s, v in zip(row["molecules"], (x[: row["n"]], x[row["n"] :]), strict=True)
    ]
    if change:
        from chemistry import mapped_mol

        for rec in mol:
            graph = mapped_mol(rec["smiles"])
            mp.core.AtomMap.from_rows(range(len(rec["xyz"]) - 1, -1, -1)).assign(graph)
            rec.update(
                smiles=mp.io.smiles.write_smiles(
                    graph, canonical=False, hydrogens="explicit_all", include_stereo=True
                ),
                xyz=rec["xyz"][::-1],
            )
        mol.reverse()
    return dict(steps=0, profile="gas16", molecules=mol)


def packed(row, sites, w):
    left, right = sites.values()
    xyz = np.asarray(row["x"])
    n = row["n"]
    delta = xyz[:, None, n:] - xyz[:, :n, None]
    r = np.linalg.norm(delta, axis=-1)
    from isolated_contact.blocks import RADII, SCALES

    size = np.add.outer([RADII[e] for e in left["z"]], [RADII[e] for e in right["z"]])
    den = np.asarray(SCALES) ** 2 - 0.67**2
    b = np.maximum((np.asarray(SCALES) ** 2 - (r / size)[..., None] ** 2) / den, 0.0)
    energy = (b**4 * w[None]).sum((1, 2, 3))
    force = (8 * b**3 * w[None] / den / size[None, :, :, None] ** 2).sum(-1)
    vector = (delta * force[..., None]).sum((1, 2))
    return np.column_stack((energy, vector))


def all_rows(a, cases):
    from isolated_contact import blocks
    from isolated_contact import electrostatic as e
    from rank_coulomb import selection

    model = a.kit / "weights"
    extra = a.extension / "weights"
    plan = selection.plan(model, list(blocks.RADII), 2)
    graphs = selection.load(model, plan)
    matrices = {}
    methods = {}
    maximum = 0.0
    seen = {}
    for label, row in cases.items():
        el, names, items = e.decode(dict(request(row), permanent_rank=2))
        checked(el == row["elements"], "Missing elements")
        if tuple(el) not in matrices:
            blocks.plan(extra, el, e.SIGN, items)
            matrices[tuple(el)] = blocks.matrix(extra, el)
        details = matrices[tuple(el)]
        sites, w = e.tables(items, graphs, details)
        checked(list(sites) == names and len(sites) == 2, "More graph runs than molecules")
        for smiles, site in sites.items():
            if smiles in seen:
                checked(site == seen[smiles], "Context-dependent molecule")
            else:
                seen[smiles] = site
        expected = {k: np.asarray(v) for k, v in row["expected"].items()}
        j = packed(row, sites, w) + expected["base"]
        peak = float(abs(j - expected["J"]).max())
        checked(peak < 1.0e-8, (label, peak))
        maximum = max(maximum, peak)
        for key in ("S", "P"):
            resolved = (expected[key] - expected["base"]) - (j - expected["base"])
            checked(abs(resolved + j - expected[key]).max() < 1.0e-9, "Inconsistent complement")
        methods[label] = peak
        if len(methods) % 50 == 0:
            print(len(methods), maximum)
    checked(len(cases) == 704 and len(matrices) == 37 and len(seen) == 192, "Wrong coverage")
    return dict(
        count=len(cases),
        rows=3 * len(cases),
        templates=len(seen),
        sets=len(matrices),
        maximum=maximum,
        errors=methods,
    )


def file_hashes(path):
    return {p.name: digest(p) for p in path.iterdir() if p.is_file()}


def args(a, mode, req, **kw):
    default = dict(
        kit=a.kit,
        mode=mode,
        axes=None,
        compact=False,
        plan=False,
        request=req,
        weights=None,
        out=None,
        slice=None,
    )
    return SimpleNamespace(**(default | kw))


def fileset(root, plan, mode):
    files = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}
    checked(files == plan["files"], "Disabled weight copied")
    has_j = any(k.startswith("114J/") for k in files)
    short = [k for k in files if k.startswith("78A/") and k.endswith(".npy")]
    expected = (
        [] if mode == "J" else ["78A/half_" + ("static" if mode == "S" else "mutual") + ".npy"]
    )
    checked(
        (mode == "J") == has_j
        and short == expected
        and not any(f.startswith("60A/") for f in files),
        "Crossed weight families",
    )
    return dict(
        files=len(files),
        readout=plan.get("contact_parameters", 0),
        parameters=plan["retained_r1_parameters"],
        bytes=sum((root / k).stat().st_size for k in files),
    )


def decks(a, cases, entry):
    import ff

    from native_tables import inference
    from offline.outputs import readback

    records = {}
    ordered = [(tag, row, False) for tag, row in cases.items() if row["native"]]
    for tag in ("dev-2599", "dev-2863", "confirm-2913"):
        ordered.append((tag, cases[tag], True))
    calls = []
    original = inference.evaluate_graph

    def count(smiles, model):
        calls.append(smiles)
        return original(smiles, model)

    inference.evaluate_graph = count
    for mode in "JSP":
        for tag, row, change in ordered:
            if mode != "J" and not row["guard"]:
                continue
            spec = mode + "-" + tag + ("-remap" if change else "")
            req = request(row, change=change)
            dest = a.work / spec
            with tempfile.TemporaryDirectory(dir=a.work) as tmp:
                tmp = Path(tmp)
                path = tmp / "request.json"
                serialize(path, req)
                selected = tmp / "weights"
                plan = entry.execute(args(a, mode, path, slice=selected))
                layout = fileset(selected, plan, mode)
                calls.clear()
                info = entry.execute(args(a, mode, path, weights=selected, out=dest, axes="auto"))
                checked(
                    calls == [m["smiles"] for m in req["molecules"]], "Uncached graph evaluation"
                )
                live, deck = readback(dest)
                checked(
                    live == info
                    and live["files"] == plan["files"]
                    and live["graphs"] == 2
                    and not live["graph_calls_per_step"]
                    and not deck["network_calls_per_step"],
                    "Changed plan or network call",
                )
                equal = None
                if mode != "J":
                    baseline = tmp / "v3"
                    original_request = tmp / "baseline.json"
                    serialize(
                        original_request,
                        dict(
                            req,
                            permanent_rank=2,
                            short_range="78A",
                            polarization=mode == "P",
                            penetration=True,
                        ),
                    )
                    ff.execute(
                        SimpleNamespace(
                            request=original_request,
                            target="cluster",
                            weights=a.kit / "weights",
                            axes="auto",
                            compact=False,
                            out=baseline,
                            slice=None,
                            quick=False,
                        )
                    )
                    equal = file_hashes(baseline) == file_hashes(dest)
                    checked(equal, ("Branch contamination or metadata changes", spec))
                records[spec] = dict(
                    tag=tag,
                    change=change,
                    mode=mode,
                    axes=info["axes"],
                    info=digest(dest / "inference.json"),
                    slice=layout,
                    exact_v3=equal,
                )
                print(len(records), spec, layout["files"], len(info["axes"]["projected"]))
    inference.evaluate_graph = original
    return dict(records=records)


def run(a):
    checked(digest(a.fixture) == DATA, "Changed fixtures")
    cases = json.loads(a.fixture.read_bytes())["records"]
    sys.path[:0] = [str(a.extension), str(a.kit)]
    entry = importlib.import_module("contact")
    entry.setup(a.kit)
    a.work.mkdir(parents=True)
    if a.action == "all":
        info = all_rows(a, cases)
    else:
        info = decks(a, cases, entry)
    for name in (
        "isolated_contact.blocks",
        "isolated_contact.electrostatic",
        "isolated_contact.mesh",
        "native_tables.inference",
        "nonbonded.pair_export",
    ):
        root = a.extension if name.startswith("isolated_contact") else a.kit
        checked(
            Path(sys.modules[name].__file__).resolve().is_relative_to(root.resolve()),
            "Source outside the kit",
        )
    files = {
        str(p.relative_to(a.extension)): digest(p)
        for p in [
            a.extension / "contact.py",
            *sorted((a.extension / "isolated_contact").glob("*.py")),
        ]
    }
    print(
        serialize(
            a.work / "record.json",
            dict(
                program=digest(Path(__file__)),
                fixture=DATA,
                kit=entry.BASE,
                extension=files,
                task=a.action,
                **info,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("extension", "kit", "fixture", "work"):
        p.add_argument(key, type=Path)
    p.add_argument("action", choices=("all", "decks"))
    run(p.parse_args())
