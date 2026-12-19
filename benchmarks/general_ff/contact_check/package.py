"""Publish 11 fully replayable gas pairs, contact metadata and all 514 error rows."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

from contact_check import check_output, decks, story
from medium.bundle import Bundle
from nonbonded.identity import digest, read

LOCAL = Path(__file__).resolve().parent


def table(details, plan):
    buf = io.StringIO(newline="")
    sheet = csv.writer(buf)
    attrs = "engine offset energy parts force total_force delta net switched".split()
    sheet.writerow(
        [
            "number",
            "label",
            "mode",
            "profile",
            "nearest_A",
            "diameter_A",
            "CC",
            "model",
            "model_minus_CC",
            "excluded",
            "dynamics_rejection",
            *attrs,
        ]
    )
    for entry in plan["records"]:
        number = str(entry["number"])
        for tag in ("s27", "p27"):
            result = details["cases"][number][tag]
            for group in ("default", "gas"):
                row = result.get(group)
                reason = entry["reason"] if group == "default" else ""
                if bool(row) == bool(reason):
                    raise ValueError("Incorrect eligibility")
                sheet.writerow(
                    [
                        number,
                        entry["label"],
                        tag,
                        group,
                        entry["nearest"],
                        entry["farthest"],
                        entry["total"],
                        entry[tag],
                        entry[tag] - entry["total"],
                        reason,
                        plan["rejected_dynamics"].get(entry["file"], ""),
                        *([row[k] for k in attrs] if row else [""] * len(attrs)),
                    ]
                )
    return buf.getvalue().encode("utf-8-sig")


def pack(a):
    evidence = read(a.root / "evidence/all-native.json", a.digest)
    book = read(a.gas / "results.json", evidence["digests"]["gas"])
    plan = read(a.root / "records/full.json", story.PLAN)
    orig = read(a.root / "records/cases.json", decks.INDEX)
    selected = {c["number"] for c in orig["selected"]} | {297}
    if len(selected) != 11 or book["failures"] or len(book["checks"]) != 1034:
        raise ValueError("Unexpected gas coverage")
    b = Bundle()
    b.add("README.md", LOCAL / "NATIVE.md")
    b.add("LICENSE", LOCAL.parents[2] / "LICENSE")
    b.add("check_output.py", LOCAL / "check_output.py")
    b.add("all-native.json", a.root / "evidence/all-native.json", a.digest)
    b.add("native.csv", table(evidence, plan))
    b.add("shef.csv", story.csv_bytes(story.rows(a.base, a.root)[0]))
    for key in sorted(selected):
        for tag in ("static", "mutual"):
            name = str(key) + "-" + tag
            code = book["decks"][name]
            folder = a.gas / "decks" / name
            info = read(folder / "inference.json", code)
            deck = read(folder / "deck.json", info["deck"])
            recorded = a.gas / "trial/fftw" / name
            stamp = book["checks"]["fftw/" + name]["digest"]
            audit = read(recorded / "audit.json", stamp)
            if audit["source"] != code:
                raise ValueError("Mixed deck")
            files = {
                **deck["files"],
                "request.json": info["request"],
                "parameters.json": deck["parameters"],
                "inference.json": code,
                "deck.json": info["deck"],
            }
            for file, sha in files.items():
                b.add("cases/" + name + "/" + file, folder / file, sha)
            for file, sha in [
                ("audit.json", stamp),
                ("log.lammps", audit["log"]),
                ("frames.dump", audit["snapshot"]),
            ]:
                b.add("cases/" + name + "/recorded/" + file, recorded / file, sha)
            print(name, audit["engine"], audit["target"])
    b.write(a.output / "general-ff-42-lammps.zip")


def verify(root):
    count = 0
    for folder in sorted((root / "cases").iterdir()):
        check_output.check(folder, folder / "recorded")
        count += 1
    if count != 22:
        raise ValueError("Missing example")
    with (root / "native.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    if len(records) != 2056 or sum(bool(r["excluded"]) for r in records) != 52:
        raise ValueError("Unexpected coverage")
    print(count, len(records), digest(root / "all-native.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    packer = cmd.add_parser("pack")
    for n in ("root", "gas", "base", "output"):
        packer.add_argument(n, type=Path)
    packer.add_argument("digest")
    check = cmd.add_parser("verify")
    check.add_argument("root", type=Path)
    a = p.parse_args()
    if a.command == "pack":
        pack(a)
    else:
        verify(a.root)
