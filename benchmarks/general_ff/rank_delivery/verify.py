"""Exercise the extracted program in subprocesses outside the research source tree."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Only the driver sees the source tree. Each spawned interpreter sees the package and dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline import verify as offline

LEGACY = "e3fb28afefd4d372e961c8f8fa4ad110b495696eb2fd652d429a7299bd21d9c0"
SPEC = "0c677361d8752cebefe6eb2996532f970fb52cd970534698c1591d7a4d59564c"


def legacy(kit, dest, old, case):
    target, name, mode = case
    tag = mode or name
    ref = old["records"][tag]
    folder = dest / tag
    folder.mkdir()
    src = kit / "requests" / (name + ".json")
    opts = ["--model", mode] if mode else []
    if offline.sha(src) != ref["inputs"] or ref["model"] != mode or ref["target"] != target:
        raise ValueError(("Changed control request", tag))
    report = offline.execute(folder, [kit / "ff.py", target, src, *opts, "--out", "regression"])
    if report != ref["report"] or offline.index(folder / "regression") != ref["outputs"]:
        raise ValueError(("Changed existing output", tag))
    print(tag, "unchanged", flush=True)
    return tag, ref["outputs"]


def recheck(kit, dest, old, workers):
    if offline.sha(old) != LEGACY or len(offline.CASES) != 15:
        raise ValueError("Incorrect baseline check")
    archive = json.loads(old.read_bytes())
    dest.mkdir()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tested = dict(executor.map(lambda c: legacy(kit, dest, archive, c), offline.CASES))
    if len(tested) != 15:
        raise ValueError("Incomplete coverage")
    return tested


def candidate(kit, dest, stamp, name, version="60A"):
    target = "cluster" if name.split("-")[0] in ("cluster", "far") else "box"
    case = (target, name, "")
    out = offline.record(
        kit, dest, name, case=case, negative=name in ("cluster-60A-P", "mix-60A-S")
    )
    plan = out["plan"]
    req = json.loads((dest / name / "request.json").read_bytes())
    mode = "mutual" if name.endswith("-P") else "static"
    if (
        plan["short_range"] != stamp
        or plan["mode"] != mode
        or not plan["arm"].endswith("_" + mode)
        or plan["settings"]["permanent_rank"] != 2
        or plan["settings"]["short_range"] != version
        or not plan["settings"]["penetration"]
        or plan["settings"]["polarization"] != (mode == "mutual")
        or set(plan["files"]) != set(out["files"])
        or out["files"] != plan["files"]
        or len([f for f in out["files"] if f.endswith(".npy")]) != 1
    ):
        raise ValueError(("Opaque fallback or unused arrays", name))
    src = dest / name
    sandbox = dest / "stripped"
    failures = []
    if name in ("cluster-60A-P", "mix-60A-S", "far-60A-P"):
        cases = [
            dict(permanent_rank=0),
            dict(permanent_rank=1),
            dict(penetration=False),
            dict(polarization=not req["polarization"]),
        ]
        if name.startswith("far"):
            cases += [dict(profile="gas14"), dict(steps=1)]
        for i, change in enumerate(cases):
            path = src / f"bad-{i}.json"
            path.write_text(json.dumps(dict(req, **change)))
            message = offline.execute(
                src,
                [sandbox / "ff.py", target, path, "--weights", "selected", "--out", "blocked"],
                True,
            )
            if (src / "blocked").exists() or "Cannot build" not in message:
                raise ValueError(("Invalid rejection", name, change, message))
            failures.append(dict(change=change, message=message))
    out["negative_cases"] = failures
    print("verified", name, len(failures), flush=True)
    return name, out


def run(kit, old, dest, workers, record=None, token=None):
    if not 1 <= workers <= 6 or not kit.is_absolute() or not dest.is_absolute():
        raise ValueError("Expected absolute paths and 1–6 local workers")
    manifest = {}
    if record is not None:
        if not token or offline.sha(record) != token:
            raise ValueError("Changed archive metadata")
        manifest = json.loads(record.read_bytes())
        if manifest["spec"] != SPEC or offline.index(kit) != manifest["files"]:
            raise ValueError("Unexpected extracted files")
    dest.mkdir()
    summary = dict(
        legacy=recheck(kit, dest / "regression", old, workers),
        source=token,
        prior=LEGACY,
        driver=offline.sha(Path(__file__)),
        checker=offline.sha(Path(offline.__file__)),
    )
    if manifest:
        stripped = dest / "stripped"
        shutil.copytree(kit / "src", stripped / "src")
        shutil.copyfile(kit / "ff.py", stripped / "ff.py")
        tags = manifest["requests"]
        want = {
            f"{label}-60A-{m}"
            for label in ("cluster", "far", "water", "mix", "shifted", "reordered")
            for m in ("S", "P")
        }
        if set(tags) != want or len(tags) != 12:
            raise ValueError("Unexpected example requests")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            summary["records"] = dict(
                executor.map(lambda n: candidate(kit, dest, manifest["release"], n), tags)
            )
    index = dest / "index.json"
    index.write_text(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")
    print(offline.sha(index))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "old", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--record", type=Path)
    p.add_argument("--token")
    run(**vars(p.parse_args()))
