"""Release the standard-library converter and only the three public rigid inputs."""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from native_sections import tables
from nonbonded.identity import digest, read

PARENT = "bbe09e0578ffad05cd9aa28579bdb17905eb5b50dc2cb3db21347748c5eb6085"
RESULT = "43ab7dab3dca428075ec436e084f4b218794d93d5e8823bbea4d5870373da1f0"
FIXTURES = ("cluster-60A-P", "mix-60A-P", "water-60A-S")


def csvfile(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write(root, md, folder):
    report = read(root / "records/summary.json", RESULT)
    source = read(root / "records/cases.json", PARENT)
    src = Path(__file__).parent
    if (
        digest(src / "tables.py") != report["signature"]["converter"]
        or report["calls"] != 264
        or set(source["cases"]) != set(report["cases"])
        or len(source["cases"]) != 40
    ):
        raise ValueError("Stale timing or release")
    for f in ("tables.py", "README.md", "RESULTS.md"):
        (folder / f).write_bytes((src / f).read_bytes())
    (folder / "LICENSE").write_bytes((src.parents[2] / "LICENSE").read_bytes())
    independent = []
    median = []
    for tag, receipt in sorted(source["cases"].items()):
        case = read(root / "cases" / (tag + ".json"), receipt)
        for row in case["entries"]:
            independent.append(
                dict(
                    tag=tag,
                    total=row["staged"] + row["compile"],
                    **{k: v for k, v in sorted(row.items()) if k not in ("log", "dump")},
                )
            )
        for key, fields in sorted(report["cases"][tag].items()):
            median.append(dict(tag=tag, mode=key, **fields))
        if tag not in FIXTURES:
            continue
        base = md / tag / "full"
        deck, stamp, _ = tables.source(base)
        if stamp != case["parent"] or deck["steps"] != 128:
            raise ValueError("Wrong fixture")
        into = folder / "examples" / tag
        into.mkdir(parents=True)
        for k in ("deck.json", *deck["files"]):
            (into / k).write_bytes((base / k).read_bytes())
        tables.source(into)
    if len(independent) != 264 or len(median) != 88:
        raise ValueError("Missing measurements")
    csvfile(folder / "measurements.csv", independent)
    csvfile(folder / "cases.csv", median)
    files = sorted(f for f in folder.rglob("*") if f.is_file())
    index = "".join(f"{digest(f)}  {f.relative_to(folder).as_posix()}\n" for f in files)
    (folder / "SHA256SUMS").write_text(index)


def make(root, md, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        write(root, md, folder)
        with ZipFile(dest, "x") as f:
            for v in sorted(folder.rglob("*")):
                if v.is_file():
                    path = v.relative_to(folder).as_posix()
                    data = v.read_bytes()
                    if b"/mdata/" in data or b"/tmp/" in data:
                        raise ValueError("Local path")
                    f.writestr(ZipInfo(path), data, compress_type=ZIP_DEFLATED, compresslevel=8)
    print(digest(dest), dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "md", "dest"):
        p.add_argument(k, type=Path)
    make(**vars(p.parse_args()))
