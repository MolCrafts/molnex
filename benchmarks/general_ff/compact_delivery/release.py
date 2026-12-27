"""Build a reproducible local research kit. Do not bundle the MD engine or datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from compact_delivery import package

NATIVE = "030692a9670154c252e97280e00080b2c3fbf0ebad3b9371be268a7d6b71ebde"
ISOLATION = "9685d544ff05332d3aa6cca27d5c3e3b80e578c80f42519cf3abc19453be3e84"
CHECKS = "8d14df7186fc2ccf3d4857977abaf407c6f6f9e086e6f254809a32b92c422cbb"
ENTRY = "515493313bc2d1495250f2629a1573a0ccc2eb86cb09e65e03ba6eebcb5d1798"
SPEC = "23e0d2217d78a8920e0ae65abc9a9902776a8a8f07f6f56348cabce3ed0615aa"
HERE = package.HERE
NAME = "general-ff-compact-research"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(v):
    return (
        json.dumps(v, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def assemble(kit, isolated, native, derivatives):
    iso = json.loads(package.checked(isolated, ISOLATION))
    cli = package.checked(kit / "compact_ff.py", ENTRY)
    report = json.loads(package.checked(native, NATIVE))
    test = json.loads(package.checked(derivatives, CHECKS))
    source = kit / "examples"
    weights = kit / "weights"
    index = json.loads(package.checked(weights / "index.json", package.INDEX))
    if (
        test["stock"] != report["stock"]
        or test["archive"] != package.DEMO
        or iso["entry"] != sha(cli)
    ):
        raise ValueError("Different releases")
    results = {}
    for profile, details in iso["steps"]["slice"]["results"].items():
        base = source / profile
        table = base / "table"
        expected = iso["steps"]["infer"]["results"][profile]["files"]
        for name, h in expected.items():
            package.checked(table / name, h)
        for switch, arm in iso["steps"]["render"]["results"][profile].items():
            key = profile + "-" + switch
            r = report["results"][key]
            if r["inputs"] != arm["files"] or arm["read"]:
                raise ValueError("Replay mismatch")
            for k, h in r["inputs"].items():
                package.checked(base / switch / k, h)
            results[key] = dict(
                energy_kcal_mol=r["e"],
                engine=r["engine"],
                peak_force_kcal_mol_A=r["force_max"],
                single_point_error=r["errors"],
                derivative_checks=test["checks"][key]["errors"],
                derivative_frames=test["checks"][key]["frames"],
            )
    for k, d in index["shards"].items():
        package.checked(weights / k, d["hash"])
    if sum(row["derivative_frames"] for row in results.values()) != 4663:
        raise ValueError("Incomplete verification")
    summary = dict(
        name=NAME,
        spec=SPEC,
        production=False,
        engine="LAMMPS 30 Sep 2026",
        stock=report["stock"],
        extended=report["clean"],
        derivative_engine=test["engine"],
        units={"energy": "kcal/mol", "force": "kcal/(mol angstrom)", "virial": "kcal/mol"},
        files_per_profile=iso["steps"]["slice"]["results"],
        rejected=[k for t in iso["steps"].values() for k in t["failures"]],
        stock_rejected=list(report["rejected"]),
        single_point_cases=len(results),
        cases=results,
        receipts=dict(isolated=ISOLATION, single_points=NATIVE, derivatives=CHECKS),
    )
    contents = {
        p.relative_to(kit).as_posix(): p.read_bytes() for p in kit.rglob("*") if p.is_file()
    }
    if len(contents) != 261 or any(
        k.split("/")[0] not in ("src", "compact_ff.py", "weights", "examples") for k in contents
    ):
        raise ValueError("Unrecognized content")
    for name in ("README.md", "requirements.txt"):
        contents[name] = (HERE / name).read_bytes()
    contents["validation.json"] = encode(summary)
    for k, b in contents.items():
        if Path(k).suffix.lower() not in {
            ".py",
            ".md",
            ".txt",
            ".h",
            ".npz",
            ".json",
            ".sha256",
            ".data",
            ".key",
            ".prm",
            ".in",
        } or any(
            t in b
            for t in (b"/home/", b"/root/", b"/mnt/", b"/tmp/", b"/mdata/", b"/opt/", b"/usr/")
        ):
            raise ValueError("Unexpected content " + k)
    contents["manifest.json"] = encode({"files": {k: sha(v) for k, v in contents.items()}})
    contents["SHA256SUMS"] = "".join(
        f"{sha(contents[k])}  {k}\n" for k in sorted(contents)
    ).encode()
    return contents


def release(contents, out):
    target = out / (NAME + ".zip")
    with zipfile.ZipFile(target, "x") as z:
        for name, b in sorted(contents.items()):
            slot = zipfile.ZipInfo(NAME + "/" + name, (2026, 12, 16, 0, 0, 0))
            slot.external_attr = 0o100644 << 16
            slot.create_system = 3
            z.writestr(slot, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(target) as f:
        if f.testzip() is not None:
            raise ValueError("Corrupt archive")
    token = sha(target.read_bytes())
    (out / (target.name + ".sha256")).write_text(f"{token}  {target.name}\n")
    print(len(contents), target.stat().st_size, token)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "isolated", "native", "derivatives", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    release(assemble(a.kit, a.isolated, a.native, a.derivatives), a.out)
