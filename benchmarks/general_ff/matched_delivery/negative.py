"""Exercise CLI rejection behavior on new output paths and deliberately broken copies."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

from exercise import checked, load, sha


def run(kit, suite, out, pin):
    checked(sha(kit / "SHA256SUMS") == pin, "Different release")
    out.mkdir(parents=True)
    spec = importlib.util.spec_from_file_location("ff", kit / "ff.py")
    ff = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff)
    base = load(suite / "abc-P/request.json")
    source = suite / "abc-P/subset"
    good = load(suite / "abc-P/deck/inference.json")
    temp = out / "weights"
    shutil.copytree(source, temp)
    records = {}

    def reject(name, req, path=temp, target="cluster"):
        src = out / (name + ".json")
        src.write_text(json.dumps(req, allow_nan=False))
        destination = out / ("output-" + name)
        sys.argv = [
            str(kit / "ff.py"),
            target,
            str(src),
            "--weights",
            str(path),
            "--out",
            str(destination),
        ]
        stream = io.StringIO()
        try:
            with contextlib.redirect_stdout(stream):
                ff.main()
        except SystemExit as exc:
            checked(
                str(exc).startswith("Cannot build") and not destination.exists(),
                "Non-atomic failure",
            )
            records[name] = str(exc).replace(str(out), "$TMP")
        else:
            raise AssertionError("Incorrectly allowed " + name)
        finally:
            sys.path = list(dict.fromkeys(sys.path))

    for n, options in {
        "off": dict(penetration=False),
        "lower": dict(permanent_rank=1),
        "boolean": dict(permanent_rank=True),
        "missing_profile": dict(profile="other"),
        "float_steps": dict(steps=0.0),
        "integrating": dict(steps=1),
        "number_switch": dict(polarization=1),
        "choose_parent": dict(parent="65A"),
        "choose_short": dict(short_arm="half_static"),
        "other_branch": dict(polarization=False),
    }.items():
        reject(n, dict(base, **options))
    reject("legacy", base, suite / "abc-J/subset")
    reject("extra_element", base, suite / "www-P/subset")
    reject(
        "single_ion",
        dict(base, molecules=[dict(smiles="[Cl-:1]", xyz=[[0, 0, 0]]), base["molecules"][1]]),
        kit / "weights",
    )
    for n, relative, other in (
        ("manifest", "78A/manifest.json", "65A/manifest.json"),
        ("mismatched", "78A/half_mutual.npy", "78A/half_static.npy"),
        ("parent", "72A/manifest.json", "78A/manifest.json"),
        ("parent_coeff", "72A/r2_k_joint.npy", "78A/half_static.npy"),
        ("feature", "72A/projection.npz", "72A/manifest.json"),
    ):
        changed = temp / relative
        try:
            shutil.copyfile(kit / "weights" / other, changed)
            reject(n, base)
            checked("mismatch" in records[n].lower() or "does not match" in records[n], records[n])
        finally:
            shutil.copyfile(source / relative, changed)
    checked(
        all(sha(source / k) == v == sha(temp / k) for k, v in good["files"].items()),
        "Changed original",
    )
    shutil.rmtree(temp)
    target = out / "rejected.json"
    target.write_text(
        json.dumps(dict(kit=pin, program=sha(Path(__file__)), failures=records), sort_keys=True)
        + "\n"
    )
    print(len(records), sha(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "suite", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    run(**vars(parser.parse_args()))
