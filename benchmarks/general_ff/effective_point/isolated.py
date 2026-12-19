"""Replay the old and new profiles via the same installed command-line entry point."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEMO = "effective-0-off"
SHARDS = {"core.npz", "context.npz", "z1.npz", "z6.npz", "z7.npz", "z8.npz"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def child(a):
    here = Path.cwd()
    sys.path[:0] = [str(here), *map(str, a.libs)]
    import compact_ff

    opened = set()

    def track(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0]))
            if p.suffix in {".npz", ".pt", ".pth", ".safetensors"} and (
                args[1] is None or "r" in args[1]
            ):
                opened.add(p.resolve())

    sys.addaudithook(track)
    rejects = {}

    def invoke(*args, fail=None):
        opened.clear()
        sys.argv = ["compact_ff.py", *map(str, args)]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                compact_ff.main()
        except ValueError as e:
            if fail:
                rejects[fail] = str(e)
                return
            raise
        check(not fail, "Invalid combination accepted")
        return buf.getvalue().strip(), {p.relative_to(here).as_posix() for p in opened}

    point = ("topology.json", "--variant", "effective", "--motion", "off")
    if a.step == "slice":
        cfg, seen = invoke("plan", *point)
        result = json.loads(cfg)
        check(not seen and set(result["files"]) == SHARDS, "Planner opened or included extra data")
        detail, seen = invoke("slice", *point, "--out", "model")
        reads = {"weights/" + name for name in SHARDS}
        check(
            seen == reads | {"model/subset.pt"}
            and json.loads(detail)["combined"] == result["combined"] == 1132544,
            "Effective count or data",
        )
        invoke("plan", "topology.json", "--variant", "effective", "--motion", "all", fail="motion")
        invoke(
            "slice",
            "rank1.json",
            "--variant",
            "effective",
            "--motion",
            "off",
            "--out",
            "bad",
            fail="dipole",
        )
        invoke("plan", "rank2.json", "--variant", "effective", "--motion", "off", fail="quadrupole")
    elif a.step == "infer":
        check(not (here / "weights").exists(), "Unisolated model")
        detail, reads = invoke("infer", "topology.json", "model", "--out", "table")
        check(
            reads == {"model/subset.pt"} and detail == sha(here / "table/parameters.json"),
            "Unexpected weight or table",
        )
        invoke("infer", "rank1.json", "model", "--out", "bad", fail="model_rank")
        (here / "model/subset.sha256").write_text("x")
        invoke("infer", "topology.json", "model", "--out", "bad2", fail="model_damage")
    else:
        check(not (here / "weights").exists() and not (here / "model").exists(), "Unisolated table")
        detail, reads = invoke("render", "table", "poses.json", "--motion", "off", "--out", "off")
        check(
            not reads and json.loads(detail) == {k.name: sha(k) for k in (here / "off").iterdir()},
            "Render accessed weight or changed data",
        )
        invoke(
            "render", "table", "poses.json", "--motion", "on", "--out", "bad", fail="render_motion"
        )
        path = here / "table/parameters.json"
        path.write_bytes(path.read_bytes() + b" ")
        invoke(
            "render", "table", "poses.json", "--motion", "off", "--out", "bad2", fail="table_damage"
        )
    allowed = [here, Path(sys.base_prefix), *a.libs]
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and not f.startswith("<"):
            check(any(Path(f).resolve().is_relative_to(t) for t in allowed), "Foreign import " + f)
    check(
        "molpy" in sys.modules
        and any(Path(sys.modules["molpy"].__file__).resolve().is_relative_to(t) for t in a.libs)
        and "molnex" not in sys.modules and "rdkit" not in sys.modules,
        "Unexpected chemistry backend or editable installation",
    )
    (here / "result.json").write_text(
        json.dumps(dict(read=sorted(reads), failures=rejects, output=detail), sort_keys=True) + "\n"
    )


def run(a):
    from compact_delivery import isolation

    a.dest.mkdir(parents=True)
    # This fixture expects the original 11 examples. Exercise the new reader on every one.
    old = a.dest / "legacy"
    shutil.copytree(a.kit, old, ignore=shutil.ignore_patterns(DEMO))
    legacy = a.dest / "compatibility"
    isolation.run(argparse.Namespace(kit=old, dest=legacy, libs=a.libs))
    prior = json.loads((legacy / "proof.json").read_bytes())
    examples = a.kit / "examples"
    profile = examples / DEMO
    steps = {}
    for k in ("slice", "infer", "render"):
        d = a.dest / k
        d.mkdir()
        for f in (Path(__file__), a.kit / "compact_ff.py", profile / "topology.json"):
            shutil.copy(f, d)
        shutil.copytree(a.kit / "src", d / "src")
        for j in (1, 2):
            shutil.copy(examples / f"physical-{j}-off/topology.json", d / f"rank{j}.json")
        if k == "slice":
            (d / "weights").mkdir()
            for name in (*SHARDS, "index.json"):
                shutil.copy(a.kit / "weights" / name, d / "weights")
        if k == "infer":
            shutil.copytree(a.dest / "slice/model", d / "model")
        if k == "render":
            shutil.copy(examples / "poses.json", d)
            shutil.copytree(a.dest / "infer/table", d / "table")
        subprocess.run(
            [
                sys.executable,
                "-ISBu",
                str(d / Path(__file__).name),
                "--step",
                k,
                "--libs",
                *map(str, a.libs),
            ],
            cwd=d,
            timeout=240,
            check=True,
            env={**os.environ, "PYTHONPATH": ""},
        )
        steps[k] = json.loads((d / "result.json").read_bytes())
        print(k, steps[k]["read"], flush=True)
    for step, part in (("infer", "table"), ("render", "off")):
        check(
            isolation.files(profile / part) == isolation.files(a.dest / step / part),
            "Example mismatch",
        )
    proof = dict(
        steps=steps,
        physical=sha(legacy / "proof.json"),
        program=sha(Path(__file__)),
        entry=prior["entry"],
    )
    (a.dest / "proof.json").write_text(json.dumps(proof, sort_keys=True) + "\n")
    print(sha(a.dest / "proof.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--libs", type=Path, nargs="+", required=True)
    p.add_argument("--step", choices=("slice", "infer", "render"))
    a = p.parse_args()
    if a.step:
        child(a)
    else:
        run(a)
