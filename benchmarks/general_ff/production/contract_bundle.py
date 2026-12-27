"""Build a small portable copy of the locked pre-training evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

from medium.bundle import Bundle, read
from production.verify_contract import verify


def include(bundle, root, prefix=""):
    verify(root)
    src = Path(__file__).resolve().parent
    for target, name in (
        ("README.md", "CONTRACT.md"),
        ("verify_contract.py", "verify_contract.py"),
    ):
        bundle.add(prefix + target, src / name)
    cfg = read(root / "calibration/b8mr1/config.json")
    for name, stamp in cfg["code"].items():
        bundle.add(prefix + "src/" + name, root / "src" / name, stamp)
    for name in (
        "initial-spec.md",
        "initial-spec.sha256",
        "analysis/replay-2048.json",
        "analysis/held-audit.json",
        "jobs/r1cal.job",
        "jobs/r1cal.log",
        "jobs/r1cal.probe.json",
    ):
        bundle.add(prefix + name, root / name)
    for name in ("evidence", "calibration/b8mr1"):
        bundle.tree(root / name, prefix + name, {".json", ".jsonl", ".md"})


def build(root, output):
    b = Bundle()
    include(b, root)
    b.add("LICENSE", Path(__file__).resolve().parents[3] / "LICENSE")
    b.write(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.root, a.output)
