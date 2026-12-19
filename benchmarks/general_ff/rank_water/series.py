"""Create pressure, force, MPI and NVT variants without evaluating forces."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from liquid_check import audit
from liquid_check import system as water
from native_tables import frames
from nonbonded.identity import digest, read
from polar_liquid import cells, matched
from rank_cost import decks
from rank_solver import basis
from rank_water import prepare

BASE = "52310e4e8b0ca34737e125497d24e92c717d1f2290904f36e7d2dafc2f189b38"
MODES = prepare.MODES
STARTS = ("initial", "warm")
SHIFTS = ("lo", "base", "hi", *decks.PROBES[1:])
GRIDS = (36, 48, 64)
COUNTS = (4, 8)
SMOKE = 64
CHUNKS = {"pressure": 0, "smoke": SMOKE, "production": matched.END}


def key(mode, grid):
    if grid not in GRIDS or mode not in MODES:
        raise ValueError("Unknown water variant")
    return f"S{grid}" if mode == "S" else f"P{grid}-" + ("10" if grid == 64 else "6")


def plan(mode, stage, grid, ranks, seed=None):
    if ranks not in COUNTS or stage not in CHUNKS:
        raise ValueError("Unexpected run")
    prefix = key(mode, grid) + f"-np{ranks}-"
    if stage == "pressure":
        if ranks != 4 or seed is not None:
            raise ValueError("Single-point calculations use four processes and zero velocities")
        pairs = [(g, s) for g in STARTS for s in SHIFTS]
    else:
        if seed not in water.SEEDS or (stage == "smoke" and seed != water.SEEDS[0]):
            raise ValueError("Unknown velocity seed")
        pairs = [("initial", "base")]
    for base, probe in pairs:
        name = prefix + (base + "-" + probe if stage == "pressure" else str(seed))
        yield dict(
            name=name,
            base=base,
            probe=probe,
            mode=mode,
            grid=grid,
            stage=stage,
            ranks=ranks,
            seed=seed,
            steps=CHUNKS[stage],
        )


def adjustment(initial, probe):
    if initial.shape != (water.N, 3, 3) or not np.isfinite(initial).all():
        raise ValueError("Unexpected geometry")
    scale = cells.SCALE.get(probe, 1.0)
    if probe in ("hi", "lo"):
        y = initial + water.center(initial) * (scale - 1)
    else:
        y = decks.coordinates(initial, probe)
    return y, water.BOX * scale


def coordinates(data, xyz, box):
    frame = frames.water_frame(data.encode(), water.N, water.BOX)
    return frames.move_water(frame, xyz, box).decode()


def schedule(text, steps):
    suffix = "restart 8192 restart.a restart.b\nrun 65536\n"
    if (
        not text.endswith(suffix)
        or text.count("rigid/nvt molecule temp 298.15 298.15 100") != 1
    ):
        raise ValueError("Unexpected engine input")
    if steps == matched.END:
        return text
    if steps not in (0, SMOKE):
        raise ValueError("Unregistered duration")
    cfg = text.removesuffix(suffix)
    if steps == SMOKE:
        cfg = cfg.replace("custom 4096 frames.dump", "custom 64 frames.dump").replace(
            "custom 256 oxygen.dump", "custom 64 oxygen.dump"
        )
    return cfg + f"run {steps}\n"


def reference(root, source, mode):
    base = root / "inputs"
    h = read(base / "index.json", BASE)
    folder = base / mode
    r = h["records"][mode]
    info = read(folder / "inference.json", r["inference"])
    d = read(folder / "deck.json", info["deck"])
    if (
        h["spec"] != prepare.SPEC
        or digest(root / "evidence/spec.md") != prepare.SPEC
        or h["program"] != digest(Path(prepare.__file__))
        or h["weights"] != prepare.WEIGHTS
        or digest(folder / "rigid.in") != r["program"]
        or info["graphs"] != 1
        or info["graph_calls_per_step"]
        or d["network_calls_per_step"]
        or any(digest(folder / k) != v for k, v in d["files"].items())
    ):
        raise ValueError("Changed water files")
    path, old, coords = prepare.inputs(source)
    audit.close(r["q"], old["q"], 1e-12)
    return folder, path, coords


def write(inputs, case, dest):
    folder, path, coords = inputs
    mode = case["mode"]
    if folder.name != mode:
        raise ValueError("Incorrect branch")
    dest.mkdir(parents=True)
    for leaf in ("system.prm", "system.table"):
        (dest / leaf).write_bytes((folder / leaf).read_bytes())
    k = basis.solver((folder / "system.key").read_text(), key(mode, case["grid"]))
    (dest / "system.key").write_text(k)
    if case["seed"] is None:
        xyz, box = adjustment(coords[case["base"]], case["probe"])
        data = coordinates((folder / "system.data").read_text(), xyz, box)
    else:
        data = (path / str(case["seed"]) / "system.data").read_text()
        frames.check_start(folder / "system.data", data.encode())
    (dest / "system.data").write_text(data)
    (dest / "system.in").write_text(schedule((folder / "rigid.in").read_text(), case["steps"]))
    return {leaf: digest(dest / leaf) for leaf in cells.export.FILES}
