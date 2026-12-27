"""Compare binding a large static charge table with replicating a pre-charged cell."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from bulk_md import digest, series
from native_cloud import execute
from native_conditioned import SOURCES, checked_deck
from native_medium import ENGINE, LIBRARY, checked_engine
from native_tables import frames

START = """include system.in.init
variable beg timer
read_data system.data
include system.in.settings
dielectric 1.0000346111527092
pair_modify shift yes table 0
"""
SINGLE = """variable end timer
print "MNX_LOAD $(v_end-v_beg:%.12g)"
fix hold all nve
kspace_style pppm 1e-5
thermo_style custom step atoms pe ecoul elong
thermo_modify norm no lost error format float %.17g
run 0
write_dump all custom out.dump id mol type q x y z fx fy fz modify sort id format float %.17g
"""
PLAN = "07384e517ffc981561edc873dee8260bd8f2eee5b5f2c439c5bccc910322d661"


def read(p):
    return json.loads(p.read_bytes())


def offline(a, tmp, name, params):
    command = [sys.executable, str(a.kit / "src" / (name + ".py")), *map(str, params)]
    env = dict(
        os.environ,
        PYTHONPATH=a.dependencies,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    out = tmp / (name + ".json")
    err = tmp / (name + ".err")
    with out.open("xb") as f, err.open("xb") as log:
        actions = [(os.POSIX_SPAWN_DUP2, f.fileno(), 1), (os.POSIX_SPAWN_DUP2, log.fileno(), 2)]
        start = time.perf_counter()
        pid = os.posix_spawn(sys.executable, command, env, file_actions=actions)
        _, status, usage = os.wait4(pid, 0)
        seconds = time.perf_counter() - start
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(err.read_text()[-1200:])
    return read(out), dict(
        seconds=seconds, rss_mib=usage.ru_maxrss / 1024, code=digest(Path(command[1]))
    )


def write_large(a, tmp, out, charged):
    name = "in.precharged" if charged else "in.original"
    n = a.repeat
    text = START + ("include charges.in\n" if charged else "") + "kspace_style pppm 1e-5\n"
    dest = "precharged.data" if charged else "expanded.data"
    text += f"replicate {n} {n} {n}\nwrite_data {dest} nocoeff\n"
    (tmp / name).write_text(text)
    execute(tmp, a.engine, a.library_path, name, out)
    shutil.copyfile(tmp / name, out / name)
    return tmp / dest


def expand(a, tmp):
    one = a.root / "results/reference-box"
    count = a.repeat**3
    spec = read(one / "records/request.json")
    for t in spec["templates"]:
        original = t["ids"]
        t["ids"] = [[k + 7800 * j for k in ids] for j in range(count) for ids in original]
    if spec["net_charge"] != 0 or len(spec["templates"]) != 4:
        raise ValueError("Expected four templates and a neutral cell")
    p = tmp / "expanded.json"
    p.write_text(json.dumps(spec, separators=(",", ":"), allow_nan=False))
    table = tmp / "table"
    result, latency = offline(a, tmp, "export_reference", [p, table, "--weights", a.weights])
    old = read(one / "export.json")
    if (
        result != read(table / "export.json")
        or result["atoms"] != 7800 * count
        or result["molecules"] != 1000 * count
        or result["neural_calls_per_step"] != 0
        or result["inferences"] != 4
        or result["inference_batches"] != 1
        or result["subnetwork"] != dict(old["subnetwork"], request=digest(p))
        or len(list(a.weights.rglob("*.pt"))) != 7
    ):
        raise ValueError("Changed graph or model size")
    for k, v in read(table / "records/templates.json").items():
        template = read(one / "records/templates.json")[k]
        if v != dict(template, molecules=template["molecules"] * count):
            raise ValueError("Prediction varied with number of copies")
    for sub in ("records", "native"):
        for name, h in result[sub].items():
            if digest(table / sub / name) != h:
                raise ValueError("Exported record mismatch")
    return table, result, latency


def observe(a, tmp, out, name, source, expected):
    shutil.copyfile(source, tmp / "system.data")
    deck = "in." + name
    (tmp / deck).write_text(START + SINGLE)
    shutil.copyfile(tmp / deck, out / deck)
    started = time.perf_counter()
    log = execute(tmp, a.engine, a.library_path, deck, out)
    elapsed = time.perf_counter() - started
    [interval] = re.findall(r"^MNX_LOAD ([.0-9e+-]+)$", log, re.MULTILINE)
    [thermo] = series(log, "Step Atoms PotEng E_coul E_long".split())
    n = len(expected)
    frame = frames.single_dump(tmp / "out.dump", frames.SITES + frames.FORCE, n, step=0)
    if (
        thermo.shape != (1, 5)
        or thermo[0, 0] != 0
        or thermo[0, 1] != n
        or frame.shape != (n, 10)
        or not np.isfinite(frame).all()
        or not np.array_equal(frame[:, 0], np.arange(1, n + 1))
        or len(np.unique(frame[:, 1])) != a.repeat**3 * 1000
        or not 0 < float(interval) < elapsed
    ):
        raise ValueError("Unexpected large-cell measurement")
    np.testing.assert_allclose(frame[:, 3], expected, rtol=0, atol=1e-10)
    return frame, dict(
        energy=thermo[0, 2:].tolist(),
        setup_s=float(interval),
        process_s=elapsed,
        data=digest(source),
        dump=digest(tmp / "out.dump"),
        charge_error=float(abs(frame[:, 3] - expected).max()),
    )


def run(a):
    checked_engine(a.engine.resolve())
    if digest(a.root / "evidence/scaling.md") != PLAN:
        raise ValueError("Wrong engineering registration")
    original = a.root / "results/reference-box"
    box = a.kit / "examples/box"
    charges, _ = checked_deck(box, original)
    if digest(original / "export.json") != digest(a.kit / "proof/reference-box.json"):
        raise ValueError("Wrong small-cell export")
    out = a.root / "scale" / str(a.repeat)
    if (out / "report.json").exists():
        raise FileExistsError(out)
    out.mkdir(exist_ok=True, parents=True)
    n = 7800 * a.repeat**3
    with tempfile.TemporaryDirectory(dir=a.work) as t:
        tmp = Path(t)
        for k in SOURCES:
            shutil.copyfile(box / k, tmp / k)
        shutil.copyfile(charges, tmp / "charges.in")
        uncharged = write_large(a, tmp, out, False)
        reference = write_large(a, tmp, out, True)
        print("replicated", n, flush=True)
        table, export, first = expand(a, tmp)
        print("export", first, flush=True)
        bound = tmp / "bound.data"
        receipt, second = offline(
            a, tmp, "bind_charges", [table, uncharged, a.kit / "examples/box-types.json", bound]
        )
        if (
            receipt["source"] != digest(uncharged)
            or receipt["output"] != digest(bound)
            or receipt["atoms"] != n
            or receipt["bonds"] != 6800 * a.repeat**3
            or receipt["receipt"] != digest(table / "export.json")
        ):
            raise ValueError("Incorrect binding")
        print("bound", second, flush=True)
        q = np.loadtxt(original / "records/charges.tsv", usecols=(0, 2), skiprows=1)
        np.testing.assert_array_equal(q[:, 0], np.arange(1, 7801))
        expected = np.tile(q[:, 1], a.repeat**3)
        left, original_large = observe(a, tmp, out, "oracle", reference, expected)
        print("oracle", original_large["setup_s"], flush=True)
        right, applied = observe(a, tmp, out, "bound", bound, expected)
        np.testing.assert_array_equal(left[:, [0, 1, 2, 4, 5, 6]], right[:, [0, 1, 2, 4, 5, 6]])
        d = np.abs(left - right).max(0)
        delta = dict(
            charge=float(d[3]),
            force=float(d[7:].max()),
            energy=float(abs(np.subtract(original_large["energy"], applied["energy"])).max()),
        )
        if not (
            delta["energy"] <= 1e-6 and delta["force"] <= 1e-8 and delta["charge"] <= 1e-10
        ):
            raise ValueError(delta)
        print("single", delta, flush=True)
        result = dict(
            engine=ENGINE,
            library=LIBRARY,
            protocol=PLAN,
            code=digest(Path(__file__)),
            repeat=a.repeat,
            export=export,
            timing=dict(export=first, bind=second),
            bound=receipt,
            bytes={
                k: p.stat().st_size
                for k, p in {
                    "data": bound,
                    "table": table / "records/charges.tsv",
                    "include": table / "native/charges.in",
                    "templates": table / "records/templates.json",
                }.items()
            },
            direct=applied,
            precharged=original_large,
            errors=delta,
            decks={k.name: digest(k) for k in out.glob("in.*") if k.suffix != ".log"},
        )
        (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "kit", "weights", "work", "engine"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--library-path")
    parser.add_argument("--dependencies", default="")
    parser.add_argument("--repeat", type=int, choices=(2, 5), required=True)
    run(parser.parse_args())
