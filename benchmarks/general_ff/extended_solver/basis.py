"""Derive model-free numerical settings from the checked 74 inputs only."""

from __future__ import annotations

import hashlib
import itertools
import shutil
from pathlib import Path

import numpy as np

from extended_box import audit, export, fixtures, reference
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_solver import basis

SPEC = "5f5495c325d3183643868425054233b594cc4827ba528911cdc0016cecc66700"
ROOTS = {
    "all1": "5e0f666a1c5a7bc06a82e989b193ba9d7e8c4d66da94f2cac8697864b36d050b",
    "sym1": "38469c86d4593ed3b4ebd55ae63d8ec795b018736d7b941cc5d577e1b37e8cea",
    "traj1": "f597d6b13b4f82454fbb7b021a8626bb5c90f38abc4a19531d33e7bcfe29e1a1",
}
CONTROL = "935ba0579301486f7ea656e3cf0cc0ffe12f97efdace9b8f44396bb0736776db"
POINT = "0b66bbcf5a8ae424be2e134f9ef497995c91d697c6d62284e0ea7e7bb010c9b5"
MOTIONS = {"initial": "mix", "translate": "shifted", "reorder": "reordered"}
VARIANTS = ("strict", "quick")
POINTS = tuple(
    "-".join(a) for a in itertools.product(fixtures.BASE, fixtures.SETTINGS, ("initial",))
) + tuple(
    "-".join(a) for a in itertools.product(audit.MD, fixtures.SETTINGS, ("translate", "reorder"))
)
TARGET = tuple("-".join(a) for a in itertools.product(audit.MD, fixtures.SETTINGS, ("initial",)))


def program(driver):
    return {
        name: digest(p)
        for name, p in (
            ("driver", driver),
            ("launch", driver.with_name("native_extended_box.py")),
            ("wrapper", driver.with_name("run_with_molpy.py")),
            ("basis", Path(__file__)),
            ("audit", Path(audit.__file__)),
            ("reference", Path(reference.__file__)),
            ("prior", Path(basis.__file__)),
            ("export", Path(export.__file__)),
            ("fixtures", Path(fixtures.__file__)),
        )
    }


def parents(source, trajectories=False):
    names = ("traj1",) if trajectories else ("all1", "sym1")
    out = {}
    for name in names:
        doc = read(source / name / "native.json", ROOTS[name])
        expected = (
            set(TARGET)
            if trajectories
            else {k for k in POINTS if (name == "all1") == k.endswith("-initial")}
        )
        require(
            doc["spec"] == export.SPEC
            and doc["engine"] == audit.SERIAL
            and set(doc["cases"]) == expected
            and not doc["failed"],
            "Unverified source",
        )
        for key, row in doc["cases"].items():
            out[key] = source / name / key, row
    return out


def schedule(targets=None):
    if targets is None:
        return [(n, "quick", 0) for n in POINTS]
    require(
        bool(targets) and set(targets) <= set(TARGET) and len(targets) == len(set(targets)),
        "Only qualified groups",
    )
    rng = np.random.default_rng(137)
    out = []
    for rep in range(1, 4):
        for i in rng.permutation(len(targets)):
            for ix in rng.permutation(2):
                out.append((targets[i], VARIANTS[ix], rep))
    return out


def base_values(case, prior, variant):
    folder, record = prior
    original = folder / "input"
    h = read(original / "inference.json", record["input"])
    d = read(original / "deck.json", h["deck"])
    req = read(original / "request.json", h["request"])
    params = read(original / "parameters.json", d["parameters"])
    name, mode, op = case.split("-")
    require(
        variant in VARIANTS
        and mode in fixtures.SETTINGS
        and op in MOTIONS
        and req == fixtures.sample(name, mode, steps=d["steps"], transform=op)
        and d["mesh"] == [64, 8]
        and params["extension"] == h["extension"] == d["extension"] == export.SPEC
        and d["network_calls_per_step"] == h["graph_calls_per_step"] == 0
        and len(params["instances"]) == 4
        and h["graphs"] == 2
        and params["polarization"] == mode.startswith("P")
        and digest(original / "charges.tsv") == d["charges"]
        and set(d["files"]) == set(export.box.cell.FILES)
        and all(digest(original / k) == v for k, v in d["files"].items()),
        "Different input or physical profile",
    )
    solver = (
        ("P36-6" if mode[0] == "P" else "S36") if variant == "quick" else basis.REFERENCE[mode[0]]
    )
    text = basis.solver((original / "system.key").read_text(), solver)
    d["mesh"] = list(basis.SETTINGS[solver][:2])
    d["files"]["system.key"] = hashlib.sha256(text.encode()).hexdigest()
    require(
        (d["files"]["system.key"] == digest(original / "system.key")) == (variant == "strict"),
        "Solver change",
    )
    if variant == "quick":
        d["numerical_settings"] = dict(spec=SPEC, solver=solver, parent=h["deck"])
    return original, h, d, params, text


def stage(case, prior, variant, out):
    src, h, d, _, text = base_values(case, prior, variant)
    out.mkdir()
    for leaf in [*d["files"], "charges.tsv", "request.json", "parameters.json"]:
        if leaf == "system.key":
            (out / leaf).write_text(text)
        else:
            shutil.copyfile(src / leaf, out / leaf)
    h["deck"] = save(out / "deck.json", d)
    return save(out / "inference.json", h)


def permitted(root, stamp, driver):
    require(isinstance(stamp, str) and len(stamp) == 64, "Missing proof")
    result = read(root / "records/points.json", stamp)
    require(
        result["spec"] == SPEC
        and result["program"] == program(driver)
        and result["parent"] == POINT
        and result["limits"] == audit.LIMITS
        and set(result["cases"]) == set(POINTS),
        "Wrong proof",
    )
    targets = accepted(result["cases"], result["symmetry"])
    require(targets == result["accepted"] and targets, "Qualification required")
    return targets


def accepted(cases, symmetries):
    result = []
    for name in TARGET:
        k = name.removesuffix("-initial")
        if not symmetries[k]["passed"]:
            continue
        rows = [cases[k + "-" + op] for op in MOTIONS]
        if all(
            v["passed"] and all(0 <= err < audit.LIMITS[key] for key, err in v["errors"].items())
            for v in rows
        ):
            result.append(name)
    return result
