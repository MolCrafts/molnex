"""Numerical settings for the two archived 60A boxes. No integration or parameter fitting."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np

from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_box import audit, export

SPEC = "7878adcccdbac60fc405ecc0d570cdba37cedaac4223cc68b08917cbd9995930"
PARENT = "8593b5e16577432ae19a5af12a8500415a5e436b1bdce7020aebfed7c9947a41"
ARCHIVE = "9f626009758ad72f6a10b39ae57de1485155b11248b4ba9bf414cafe9ad61ea7"
BOXES = ("water", "mix")
FORMS = (*BOXES, "shifted", "reordered")
SETTINGS = {
    **{f"S{g}": (g, n, None) for g, n in ((64, 8), (48, 7), (36, 7))},
    **{f"P{g}-{e}": (g, n, e) for g, n in ((64, 8), (48, 7), (36, 7)) for e in (10, 6)},
}
REFERENCE = {"S": "S64", "P": "P64-10"}


def plan(cases):
    if len(set(cases)) != len(cases) or not set(REFERENCE.values()) <= set(cases) <= set(SETTINGS):
        raise ValueError("Need both strict controls and only approved settings")
    rng = np.random.default_rng(137)
    return [rng.permutation(sorted(cases)).tolist() for _ in range(3)]


def validate(root, archive, evidence):
    if digest(root / "evidence/spec.md") != SPEC:
        raise ValueError("Protocol changed")
    source = read(evidence, PARENT)
    if source["archive"] != ARCHIVE:
        raise ValueError("Wrong release")
    for f, h in source["files"].items():
        if (archive / f).is_symlink() or digest(archive / f) != h:
            raise ValueError("Changed archive file " + f)
    return source["files"]


def solver(key, case):
    if case not in SETTINGS:
        raise ValueError("Unsupported combination")
    mesh, order, eps = SETTINGS[case]
    polar = eps is not None
    expect = ["cutoff 12.0", "ewald", "ewald-alpha 0.36"]
    if polar:
        expect.append("pewald-alpha 0.37")
    expect.append("pme-order 8")
    if polar:
        expect.append("ppme-order 8")
    expect.append("pme-grid 64")
    if polar:
        expect += ["polarization MUTUAL", "polar-iter 250", "polar-eps 1e-10"]
    if key != "\n".join(expect) + "\n":
        raise ValueError("Expected the archived AMOEBA configuration")
    values = {"pme-grid": mesh, "pme-order": order, "ppme-order": order, "polar-eps": f"1e-{eps}"}
    out = []
    for line in expect:
        field = line.split()[0]
        out.append(f"{field} {values[field]}" if field in values else line)
    return "\n".join(out) + "\n"


def stage(archive, verified, dest, box, case, point):
    if box not in FORMS or (box not in BOXES and not point) or case not in SETTINGS:
        raise ValueError("Wrong benchmark fixture")
    name = box + "-60A-" + case[0]
    src = archive / "box" / name

    def value(leaf):
        return read(src / leaf, verified[f"box/{name}/{leaf}"])

    request = value("request.json")
    params = value("parameters.json")
    deck = value("deck.json")
    cfg, items, _ = export.decode(request)
    x = np.concatenate([p.reshape(-1, 3) for _, p in items.values()])
    mesh, order, eps = SETTINGS[case]
    steps = 128 if box in BOXES else 0
    if (
        params["frozen"] != selection.READOUTS["60A"]
        or params["polarization"] != (eps is not None)
        or cfg["polarization"] != params["polarization"]
        or cfg["permanent_rank"] != 2
        or not cfg["penetration"]
        or cfg["short_range"] != "60A"
        or request["steps"] != steps
        or deck["steps"] != steps
        or deck["save_every"] != 8
        or deck["network_calls_per_step"]
        or deck["mesh"] != [64, 8]
        or len(x) != deck["atoms"]
        or len(x) != (9 if box == "water" else 33)
    ):
        raise ValueError("Unmatched physical profile or geometry")
    dest.mkdir(parents=True)
    files = {}
    target = 0 if point else steps
    for leaf, h in deck["files"].items():
        if h != verified[f"box/{name}/{leaf}"] or digest(src / leaf) != h:
            raise ValueError("Unverified engine input")
        out = dest / leaf
        if leaf == "system.key":
            out.write_text(solver((src / leaf).read_text(), case))
        elif leaf == "system.in" and steps != target:
            text = (src / leaf).read_text()
            if not text.endswith("run 128\n") or text.count("run 128") != 1:
                raise ValueError("Wrong input schedule")
            out.write_text(text.removesuffix("run 128\n") + "run 0\n")
        else:
            shutil.copyfile(src / leaf, out)
        files[leaf] = digest(out)
        if files[leaf] != h and not (
            leaf == "system.key"
            and case != REFERENCE[case[0]]
            or leaf == "system.in"
            and steps != target
        ):
            raise ValueError("Extra input change")
    if case != REFERENCE[case[0]] and files["system.key"] == deck["files"]["system.key"]:
        raise ValueError("Solver settings not applied")
    current = dict(deck, files=files, mesh=[mesh, order], steps=target)
    save(dest / "deck.json", current)
    return current, params, x


def timing(text, steps, seconds):
    if steps <= 0:
        return {}
    (loop,) = re.findall(r"Loop time of (\S+) on 1 procs for " + str(steps) + " steps", text)
    (cpu,) = re.findall(r"(\S+)% CPU use with 1 MPI tasks", text)
    if (
        float(loop) != seconds
        or not np.isfinite(seconds)
        or not seconds > 0
        or not 0 < float(cpu) <= 120
    ):
        raise ValueError("Bad engine timings")
    detail = {}
    for part in ("Mpole", "Induce", "Polar"):
        (v,) = re.findall(part + r"\s+time:\s+([\d.eE+-]+)", text)
        if not 0 <= float(v) < seconds * 1.01:
            raise ValueError("Invalid AMOEBA timing")
        detail[part] = float(v)
    return dict(cpu=float(cpu), seconds=seconds, step_ms=1000 * seconds / steps, **detail)


def signature(driver, wrapper, engine):
    return dict(
        spec=SPEC,
        parent=PARENT,
        weights=selection.READOUTS["60A"],
        engine=digest(engine),
        driver=digest(driver),
        wrapper=digest(wrapper),
        basis=digest(Path(__file__)),
        audit=digest(Path(audit.__file__)),
    )
