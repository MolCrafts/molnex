"""Replay an extracted distribution using a fresh isolated interpreter for each stage."""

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


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def files(p):
    return {q.name: sha(q) for q in p.iterdir() if q.is_file()}


def child(a):
    here = Path.cwd()
    sys.path[:0] = [str(here), *map(str, a.libs)]
    import compact_ff as cli

    requests = here / "requests"
    opened = set()

    def track(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0]))
            if p.suffix in {".pt", ".npz", ".pth", ".safetensors"}:
                if args[1] is None or "r" in args[1]:
                    opened.add(p.resolve())

    sys.addaudithook(track)

    def invoke(*args, rejected=False):
        sys.argv = ["compact_ff.py", *map(str, args)]
        log = io.StringIO()
        opened.clear()
        try:
            with contextlib.redirect_stdout(log):
                cli.main()
        except ValueError as e:
            if rejected:
                return str(e)
            raise
        check(not rejected, "Unexpected acceptance")
        return log.getvalue().strip(), set(opened)

    results = {}
    rejects = {}
    for spec in sorted(requests.glob("*.json")):
        name = spec.stem
        variant, rank, motion = name.split("-")
        base = here / "results" / name
        base.mkdir(parents=True)
        model = here / "models" / name
        table = here / "tables" / name
        deck = base / "table"
        if a.step == "slice":
            cfg = (spec, "--variant", variant, "--motion", motion)
            txt, seen = invoke("plan", *cfg)
            check(not seen, "Planner read weights")
            plan = json.loads(txt)
            text, seen = invoke("slice", *cfg, "--out", base / "model")
            # subset.write immediately reopens the newly created subset for its SHA-256.
            target = base / "model" / "subset.pt"
            expected = {here / "weights" / k for k in plan["files"]}
            check(
                seen == expected | {target},
                ("Unexpected tensor access", seen ^ (expected | {target})),
            )
            seen.remove(target)
            check(json.loads(text)["combined"] == plan["combined"], "Count changed")
            if rank == "0":
                check(
                    {p.name for p in seen} == {"core.npz", "z1.npz", "z6.npz", "z7.npz", "z8.npz"},
                    "Disabled branch access",
                )
                rejects["point_motion"] = invoke(
                    "slice",
                    spec,
                    "--variant",
                    variant,
                    "--motion",
                    "all",
                    "--out",
                    base / "bad",
                    rejected=True,
                )
            if rank == "1":
                check("quadrupole.npz" not in plan["files"], "Rank 2 leak")
            if variant == "physical":
                check("context.npz" not in plan["files"], "Extra context")
            results[name] = dict(budget=json.loads(text), read=sorted(p.name for p in seen))
        elif a.step == "infer":
            check(not (here / "weights").exists(), "Unexpected installation")
            text, seen = invoke("infer", spec, model, "--out", deck)
            check(
                seen == {model / "subset.pt"} and sha(deck / "parameters.json") == text,
                "Nonlocal archive",
            )
            results[name] = dict(files=files(deck), read=sorted(p.name for p in seen))
            if rank == "0":
                rejects["mismatched_rank"] = invoke(
                    "infer",
                    requests / "physical-1-off.json",
                    model,
                    "--out",
                    base / "bad",
                    rejected=True,
                )
                bad = base / "damaged"
                shutil.copytree(model, bad)
                (bad / "subset.sha256").write_text("0" * 64 + "  subset.pt\n")
                rejects["model_stamp"] = invoke(
                    "infer", spec, bad, "--out", base / "damaged_table", rejected=True
                )
        else:
            check(
                not (here / "weights").exists() and not (here / "models").exists(),
                "Weights are present",
            )
            results[name] = {}
            for branch in ("off",) if motion == "off" else ("off", "on"):
                text, seen = invoke(
                    "render", table, here / "poses.json", "--motion", branch, "--out", base / branch
                )
                check(
                    not seen and files(base / branch) == json.loads(text), "Render opened weights"
                )
                results[name][branch] = dict(files=json.loads(text), read=[])
            if rank == "0":
                rejects["missing_motion"] = invoke(
                    "render",
                    table,
                    here / "poses.json",
                    "--motion",
                    "on",
                    "--out",
                    base / "bad",
                    rejected=True,
                )
                bad = base / "damaged"
                shutil.copytree(table, bad)
                with (bad / "parameters.json").open("ab") as fd:
                    fd.write(b" ")
                rejects["table_digest"] = invoke(
                    "render",
                    bad,
                    here / "poses.json",
                    "--motion",
                    "off",
                    "--out",
                    base / "other",
                    rejected=True,
                )
        print(a.step, name, flush=True)
    allow = [here, Path(sys.base_prefix), *a.libs]
    origins = {str(m.__file__) for m in sys.modules.values() if getattr(m, "__file__", None)}
    for v in origins:
        if not v.startswith("<"):
            check(any(Path(v).resolve().is_relative_to(t) for t in allow), "Unexpected module " + v)
    check(
        "molpy" in sys.modules
        and any(Path(sys.modules["molpy"].__file__).resolve().is_relative_to(t) for t in a.libs)
        and "molnex" not in sys.modules and "rdkit" not in sys.modules,
        "Unexpected chemistry backend or editable installation",
    )
    check(len(results) == 11, "Missing profiles")
    (here / "result.json").write_text(
        json.dumps(dict(results=results, failures=rejects), sort_keys=True) + "\n"
    )


def run(a):
    a.dest.mkdir(parents=True)
    examples = a.kit / "examples"
    results = {}
    for step in ("slice", "infer", "render"):
        path = a.dest / step
        requests = path / "requests"
        requests.mkdir(parents=True)
        shutil.copy(a.kit / "compact_ff.py", path)
        shutil.copy(__file__, path / "isolation.py")
        shutil.copytree(a.kit / "src", path / "src")
        if step == "slice":
            shutil.copytree(a.kit / "weights", path / "weights")
        if step == "render":
            shutil.copy(examples / "poses.json", path)
        for spec in sorted(examples.glob("*/topology.json")):
            name = spec.parent.name
            shutil.copy(spec, requests / (name + ".json"))
            if step == "infer":
                shutil.copytree(a.dest / "slice/results" / name / "model", path / "models" / name)
            if step == "render":
                shutil.copytree(a.dest / "infer/results" / name / "table", path / "tables" / name)
        subprocess.run(
            [
                sys.executable,
                "-ISBu",
                str(path / "isolation.py"),
                "--step",
                step,
                "--libs",
                *map(str, a.libs),
            ],
            cwd=path,
            env={**os.environ, "PYTHONPATH": ""},
            timeout=300,
            check=True,
        )
        results[step] = json.loads((path / "result.json").read_bytes())
    count = 0
    for name, row in results["infer"]["results"].items():
        t = examples / name / "table"
        check(row["files"] == files(t), "Parameter files differ")
        book = json.loads((t / "parameters.json").read_bytes())
        check(
            book["meta"]["budget"] == results["slice"]["results"][name]["budget"], "Count mismatch"
        )
        for branch, detail in results["render"]["results"][name].items():
            check(detail["files"] == files(examples / name / branch), "Changed deck")
            count += 1
    check(count == 19 and sum(len(p["failures"]) for p in results.values()) == 5, "Coverage")
    record = a.dest / "proof.json"
    record.write_text(
        json.dumps(
            dict(program=sha(Path(__file__)), entry=sha(a.kit / "compact_ff.py"), steps=results),
            sort_keys=True,
        )
        + "\n"
    )
    print(sha(record))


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
