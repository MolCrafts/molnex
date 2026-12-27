"""Pack only already verified rigid gas examples. Never ship model weights or fit examples."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from nonbonded.identity import digest, read, save
from split_readout.kernel import checked

PARENT = "15bae10ae4ce5ac1534a21869b0a85b632fd08bd9c60911c96ba21813f3ad2a7"
PROFILES = ("J", "S", "P")
LABELS = ("abc", "ab", "bc", "ca", "rotated", "remap", "www", "bw")


def run(root, work, driver, out):
    record = read(root / "records/full.json", PARENT)
    checked(
        record["passed"]
        and record["label"] == "full"
        and record["origin"] == "4574e93090d291401d86bf0cfabc9035f9a33ddf6c24a3ac80bf18db09a6b40d",
        "Unverified data",
    )
    dest = out / "cases"
    dest.mkdir(parents=True)
    refs = {}
    for mode in PROFILES:
        for tag in LABELS:
            name = mode + "-" + tag
            folder = work / name / "input"
            score = record["records"][mode][tag]
            info = read(folder / "inference.json", score["inference"])
            deck = read(folder / "deck.json", info["deck"])
            params = read(folder / "parameters.json", deck["parameters"])
            checked(
                not deck["steps"]
                and not info["graph_calls_per_step"]
                and params["interaction"]["rigid_only"]
                and all(digest(folder / f) == pin for f, pin in deck["files"].items()),
                "Different native input",
            )
            (dest / name).mkdir()
            for path in (
                "system.data",
                "system.table",
                "system.prm",
                "system.in",
                "system.key",
                "parameters.json",
                "inference.json",
                "request.json",
                "deck.json",
                "sites.tsv",
            ):
                shutil.copyfile(folder / path, dest / name / path)
            refs[name] = {
                k: score[k] for k in ("force", "energy", "interaction", "terms", "correction")
            }
    shutil.copyfile(driver, dest / "replay.py")
    shutil.copyfile(Path(__file__).with_name("REPLAY.md"), dest / "README.md")
    save(
        dest / "reference.json",
        dict(source=PARENT, binary=record["binary"], release=record["origin"], cases=refs),
    )
    items = sorted(p for p in dest.rglob("*") if p.is_file())
    checksum = dest / "SHA256SUMS"
    checksum.write_text("".join(f"{digest(p)}  {p.relative_to(dest).as_posix()}\n" for p in items))
    output = out / "examples.zip"
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in [*items, checksum]:
            z.write(p, p.relative_to(dest).as_posix())
    with zipfile.ZipFile(output) as z:
        checked(z.testzip() is None, "Fault in bundle")
        z.extractall(out / "staged")
    print(digest(output), digest(checksum))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "driver", "out"):
        args.add_argument(key, type=Path)
    run(**vars(args.parse_args()))
