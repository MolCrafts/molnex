"""Exercise the release in a source-only kit with one physical slice per mode."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REFERENCE = "6d1c09549a669fb1f2923581821add1bbfd06ada738d2d797b0186b92d234da8"
ATLAS = "60be94385abf371e362afd232749c3b1e47eba7aa82573126b45a993e8efb0e5"


def trial(a, tmp, s):
    kit = tmp / "kit"
    addon = tmp / "addon"
    shutil.copytree(a.kit / "src", kit / "src")
    shutil.copyfile(a.kit / "SHA256SUMS", kit / "SHA256SUMS")
    shutil.copytree(a.extension, addon)
    sys.path.insert(0, str(addon))
    entry = importlib.import_module("contact")
    entry.setup(kit)
    s.checked(
        s.digest(addon / "isolated_contact/geometry.json") == ATLAS
        and Path(entry.__file__).resolve() == addon / "contact.py",
        "Source mismatch",
    )
    req = addon / "requests/case-2599.json"
    raw = json.loads(req.read_bytes())
    records = {}
    plans = {}
    for mode in "JSP":
        weights = tmp / mode
        out = entry.execute(s.args(a, mode, req, slice=weights))
        plans[mode] = out
        records[mode] = s.fileset(weights, out, mode)
    shutil.rmtree(addon / "weights")
    # A consumed disabled file fails this run, even if the reader swallows the error.
    blocked = []
    forbidden = [a.extension / "weights", a.kit / "weights", kit / "weights", addon / "weights"]

    def access(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            filename = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
            if any(filename.is_relative_to(p) for p in forbidden):
                blocked.append(str(filename))
                raise RuntimeError("Unexpected access to disabled weights")

    sys.addaudithook(access)
    src = SimpleNamespace(kit=kit)
    rejects = {}

    def deny(key, *, val=None, path=None, mode="J", weights=None, expect="", **overrides):
        path = path or req
        if val is not None:
            path = tmp / (key + ".json")
            path.write_text(val if isinstance(val, str) else json.dumps(val))
        config = s.args(src, mode, path, weights=weights or tmp / mode, **overrides)
        try:
            entry.execute(config)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            s.checked(expect in str(exc), (key, expect, str(exc)))
            rejects[key] = type(exc).__name__
            print("denied", key, str(exc)[:75])
        else:
            raise ValueError(("Silently accepted", key))

    for mode in "JSP":
        for k in "JSP":
            if mode != k:
                deny("wrong-" + mode + "-" + k, mode=mode, weights=tmp / k)
        deny("subset-" + mode, mode=mode, path=addon / "requests/case-2863.json")
    for key, obj in (
        ("step", dict(raw, steps=1)),
        ("bool", dict(raw, steps=False)),
        ("profile", dict(raw, profile="liquid")),
        ("rank", dict(raw, permanent_rank=0)),
        ("polarization", dict(raw, polarization=True)),
        ("third", dict(raw, molecules=raw["molecules"] * 2)),
        ("duplicate", '{"steps":0,' + json.dumps(raw)[1:]),
        ("same", dict(raw, molecules=[raw["molecules"][0]] * 2)),
    ):
        deny(key, val=obj)
    deny("mode", mode="JS", weights=tmp / "J")
    deny("no-output", compact=True)
    deny("invalid-axis", axes="silent", out=tmp / "fail")
    deny("projection-required", out=tmp / "fail", axes="graph", expect="no stable exact")
    deny(
        "foreign-chemistry",
        val=dict(
            raw,
            molecules=[
                dict(
                    smiles="[O:1]([H:2])[H:3]",
                    xyz=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                ),
                raw["molecules"][1],
            ],
        ),
    )
    for key in (
        "swap-site",
        "relax",
        "shape",
        "clash",
        "far",
        "atom-id",
        "isotope",
        "charge",
        "field",
        "nonnumeric",
        "nan",
    ):
        obj = copy.deepcopy(raw)
        left, right = obj["molecules"]
        x = left["xyz"]
        y = right["xyz"]
        if key == "swap-site":
            x[6], x[7] = x[7], x[6]
        if key == "relax":
            x[0][1] += 0.005
        if key == "shape":
            x[1].pop()
        if key == "nan":
            x[0][0] = float("nan")
        if key == "nonnumeric":
            x[0][0] = str(x[0][0])
        if key == "clash":
            right["xyz"] = (np.asarray(y) - y[0] + np.asarray(x[0]) + [0.89, 0.0, 0.0]).tolist()
        if key == "far":
            diff = np.mean(y, axis=0) - np.mean(x, axis=0)
            right["xyz"] = (np.asarray(y) + diff * 3 / np.linalg.norm(diff)).tolist()
        if key == "field":
            left["total"] = 1.0
        if key in ("atom-id", "isotope", "charge"):
            left["smiles"] = left["smiles"].replace(
                "[H:1]", {"atom-id": "[H:2]", "isotope": "[2H:1]", "charge": "[H+:1]"}[key], 1
            )
        deny(
            key,
            val=obj,
            expect="binding" if key in ("swap-site", "relax") else "",
            out=tmp / "fail" if key == "swap-site" else None,
        )
    for name in (
        "114J/manifest.json",
        "114J/center-6.npy",
        "114J/pair-6-7.npy",
        "72A/r2_k_joint.npy",
        "b8m/z1.pt",
    ):
        file = tmp / "J" / name
        prev = file.read_bytes()
        file.unlink()
        deny("missing-" + file.name)
        file.write_bytes(prev[:-1] + bytes([prev[-1] ^ 1]))
        deny("corrupt-" + file.name)
        file.write_bytes(prev)
    index = addon / "isolated_contact/geometry.json"
    data = index.read_bytes()
    index.write_bytes(b"[]")
    deny("corrupt-binding")
    index.write_bytes(data)
    s.checked(not (tmp / "fail").exists(), "Failed export left a partial table")
    # Keep the other alternatives inaccessible throughout an actual export.
    baseline = json.loads((a.suite / "record.json").read_bytes())["records"]
    for mode in "JSP":
        if mode == "S":
            shutil.rmtree(addon / "isolated_contact")
            for k in list(sys.modules):
                if k == "isolated_contact" or k.startswith("isolated_contact."):
                    del sys.modules[k]
            importlib.invalidate_caches()
        weights = tmp / mode
        others = [tmp / k for k in "JSP" if k != mode]
        forbidden.extend(others)
        expected = a.suite / (mode + "-dev-2599")
        target = tmp / ("export-" + mode)
        plan = entry.execute(s.args(src, mode, req, weights=weights, plan=True))
        info = entry.execute(s.args(src, mode, req, weights=weights, out=target))
        keys = s.file_hashes(target)
        s.checked(
            info["files"] == plan["files"] == plans[mode]["files"]
            and keys == s.file_hashes(expected)
            and keys["inference.json"] == baseline[expected.name]["info"],
            ("Changed export", mode),
        )
        deny("overwrite-" + mode, mode=mode, out=target)
        deny("overwrite-weights-" + mode, mode=mode, slice=weights)
        s.checked(
            s.file_hashes(target) == keys and s.fileset(weights, plan, mode) == records[mode],
            "Overwrote existing files",
        )
        records[mode].update(verified=keys["inference.json"], emitted=len(keys))
        del forbidden[-len(others) :]
    s.checked(not blocked, ("Disabled weights read", blocked))
    return dict(
        records=records,
        disabled_reads=len(blocked),
        rejected=rejects,
        template=ATLAS,
        source=REFERENCE,
        program=s.digest(Path(__file__)),
    )


def run(a):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    s = importlib.import_module("standalone")
    sys.path.pop(0)
    s.checked(s.digest(a.suite / "record.json") == REFERENCE, "Different reference cases")
    a.work.mkdir()
    with tempfile.TemporaryDirectory(dir=a.work) as tmp:
        result = trial(a, Path(tmp), s)
    print(s.serialize(a.work / "result.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("extension", "kit", "suite", "work"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
