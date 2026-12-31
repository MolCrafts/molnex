"""Deterministic distribution of the isolated charge-policy update."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from compact_delivery.release import encode, sha
from effective_point import stage
from field_response.common import digest, read, require

STAGING = "810c5c7eea1d109c523c0c1014318be62eada6ca7e2368eb098497ce2d8be797"
ISOLATION = "f5159eb8aea1168ee4535a296a6a5bf7ee1fa0ff9242bc2da7c712a6c933d80b"
NATIVE = "533cf66f0d9e6f963dc358fc39bb97426fa7bf7c1cb111705741c57fdd2c588b"
NAME = "general-ff-compact-v2"


def content(a):
    check = read(a.snapshot, STAGING)
    iso = read(a.isolated / "proof.json", ISOLATION)
    compatibility = read(a.isolated / "compatibility/proof.json", iso["physical"])
    native = read(a.native, NATIVE)
    require(
        check["spec"] == stage.SPEC
        and check["program"] == digest(stage.__file__)
        and iso["entry"] == compatibility["entry"] == check["contents"]["compact_ff.py"]
        and len(compatibility["steps"]["slice"]["results"]) == 11
        and native["snapshot"] == STAGING,
        "Unexpected kit",
    )
    summary = dict(
        name=NAME,
        production=False,
        physical_profiles=11,
        effective_profiles=1,
        input_decks=20,
        legacy="validation-physical.json",
        receipts=dict(
            new_model=STAGING,
            isolated=ISOLATION,
            native=NATIVE,
            physical=iso["physical"],
            original=stage.ORIGINAL,
        ),
        profile=stage.DEMO,
        files=iso["steps"],
        comparison=check["comparison"],
        example=check["example"],
        native=native["summary"],
        units=dict(energy="kcal/mol", force="kcal/(mol angstrom)", charge="e", distance="angstrom"),
    )
    files = {}
    for k, h in check["contents"].items():
        p = a.kit / k
        require(
            p.resolve().is_relative_to(a.kit.resolve()) and digest(p) == h, "Unexpected kit file"
        )
        files[k] = p.read_bytes()
    files["README.md"] = (stage.HERE / "README.md").read_bytes()
    files["validation.json"] = encode(summary)
    for k, blob in files.items():
        require(
            not any(
                t in blob
                for t in (b"/home/", b"/root/", b"/mnt/", b"/tmp/", b"/mdata/", b"/opt/", b"/usr/")
            ),
            "Local path in " + k,
        )
    files["manifest.json"] = encode(dict(files={k: sha(v) for k, v in files.items()}))
    files["SHA256SUMS"] = "".join(f"{sha(files[k])}  {k}\n" for k in sorted(files)).encode()
    return files


def run(a):
    files = content(a)
    a.out.mkdir(parents=True)
    target = a.out / (NAME + ".zip")
    with zipfile.ZipFile(target, "x") as z:
        for k, blob in sorted(files.items()):
            item = zipfile.ZipInfo(NAME + "/" + k, (2026, 12, 16, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            item.create_system = 3
            z.writestr(item, blob, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(target) as z:
        require(z.testzip() is None, "Failed CRC")
    token = digest(target)
    (a.out / (target.name + ".sha256")).write_text(f"{token}  {target.name}\n")
    print(len(files), target.stat().st_size, token)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "snapshot", "isolated", "native", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
