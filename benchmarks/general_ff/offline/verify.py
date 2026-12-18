"""Replay plans and physically isolated slices using only the extracted CPU package."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

CASES = [
    ("charge", "box-charges", "R1"),
    ("charge", "box-charges", "physical"),
    ("charge", "box-charges", "24A"),
    ("cloud", "cloud", ""),
    ("cloud", "cloud-energy", ""),
    ("cluster", "cluster-charge", ""),
    ("cluster", "cluster-27A", ""),
    ("cluster", "cluster-30A", ""),
    ("cluster", "cluster-30A-static", ""),
    *[("box", q + "-" + v, "") for q in ("water", "box") for v in ("27A", "30A", "30A-static")],
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def verify_tree(root, files):
    for k, h in files.items():
        if sha(root / k) != h:
            raise ValueError(("Invalid kit", k))


def execute(path, command, fail=False):
    p = subprocess.run(
        [sys.executable, "-S", "-u", *map(str, command)],
        capture_output=True,
        cwd=path,
        text=True,
        timeout=240,
        check=False,
    )
    if (p.returncode != 0) != fail:
        raise ValueError((str(command), p.returncode, p.stderr[-1700:]))
    if fail:
        return p.stderr.strip().splitlines()[-1]
    return json.loads(p.stdout)


def record(folder, output, tag, *, case=None, negative=False):
    path = output / tag
    default = path / "full"
    inp = path / "request.json"
    target, name, mode = case or next(t for t in CASES if (t[2] or t[1]) == tag)
    opts = ["--model", mode] if mode else []
    path.mkdir()
    shutil.copyfile(folder / "requests" / (name + ".json"), inp)
    cmd = [target, inp, *opts]
    plan = execute(path, [folder / "ff.py", *cmd, "--plan"])
    chosen = execute(path, [folder / "ff.py", *cmd, "--slice", "selected"])
    print(tag, "elements", plan["elements"], flush=True)
    selected = path / "selected"
    files = index(selected)
    z = sorted(int(m.group(1)) for k in files if (m := re.fullmatch(r"b8m/z([0-9]+)\.pt", k)))
    if z != plan["elements"] or any(
        sha(folder / "weights" / k) != h for k, h in files.items() if k.startswith("b8m/z")
    ):
        raise ValueError((tag, "Element selection", z))
    given = execute(path, [folder / "ff.py", *cmd, "--out", "full"])
    sandbox = output / "stripped"
    if (sandbox / "weights").exists():
        raise ValueError("Isolation test contaminated")
    actual = execute(path, [sandbox / "ff.py", *cmd, "--weights", "selected", "--out", "isolated"])
    if given != actual or index(default) != index(path / "isolated"):
        raise ValueError(("Specialization changed output", tag))
    if any(p.suffix == ".pt" for p in default.rglob("*")):
        raise ValueError("Weights in output")
    if target == "charge":
        execute(
            path,
            [
                sandbox / "src/bind_charges.py",
                "isolated",
                folder / "examples/system.data",
                folder / "examples/types.json",
                "charged.data",
            ],
        )
    if target == "box" or target == "cluster":
        deck = json.loads((default / "deck.json").read_bytes())
        verify_tree(default, deck["files"])
        if deck["network_calls_per_step"] or given["graph_calls_per_step"]:
            raise ValueError("Expected ordinary native LAMMPS inputs")
    rejection = None
    if negative or tag in ("R1", "24A", "cluster-30A", "box-30A-static", "cloud"):
        missing = next(k for k in files if re.fullmatch(r"b8m/z[0-9]+\.pt", k))
        (selected / missing).rename(path / "detached")
        rejection = execute(
            path, [sandbox / "ff.py", *cmd, "--weights", "selected", "--out", "absent"], True
        )
        if (path / "absent").exists():
            raise ValueError("Missing weight fallback")
        (path / "detached").rename(selected / missing)
    return dict(
        inputs=sha(inp),
        target=target,
        model=mode,
        plan=plan,
        selection=chosen,
        files=files,
        outputs=index(default),
        rejected=rejection,
        report=given,
        bound=sha(path / "charged.data") if target == "charge" else None,
    )


def run(kit, evidence, token, out):
    if sha(evidence) != token:
        raise ValueError("Changed source index")
    verify_tree(kit, json.loads(evidence.read_bytes())["files"])
    out.mkdir()
    sandbox = out / "stripped"
    shutil.copytree(kit / "src", sandbox / "src")
    shutil.copyfile(kit / "ff.py", sandbox / "ff.py")
    results = {}
    for _, name, mode in CASES:
        tag = mode or name
        results[tag] = record(kit, out, tag)
        (out / tag / "check.json").write_text(json.dumps(results[tag], sort_keys=True) + "\n")
        print(tag, "verified", len(results[tag]["files"]), flush=True)
    dest = out / "index.json"
    dest.write_text(
        json.dumps(
            dict(source=token, records=results, checker=sha(Path(__file__))),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    print(sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("token")
    p.add_argument("out", type=Path)
    run(**{k: v.resolve() if isinstance(v, Path) else v for k, v in vars(p.parse_args()).items()})
