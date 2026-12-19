"""Bundle portable numerical verification, leaving coordinates, raw labels and weights separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medium.bundle import Bundle, digest, read
from production.contract_bundle import include
from production.portable import CHECKS, DOCS, validate
from production.review_data import ADVANCED
from production.verify_contract import require

PROJECT = DOCS.parents[2]


def sources(b, root):
    include(b, root)
    b.items["FREEZE.md"] = b.items.pop("README.md")
    b.add("README.md", DOCS / "EVIDENCE.md")
    b.add("LICENSE", PROJECT / "LICENSE")
    b.add("medium/telemetry.py", DOCS.parent / "medium/telemetry.py")
    b.tree(DOCS, "production", {".py", ".in"})
    for name in ("quantum.py", "recover_qm.py"):
        require(
            digest(root / "cpu/production" / name) == digest(DOCS / name),
            "Different verification worker",
        )
    b.add(
        "cpu/challenge_qm.py",
        root / "src/transfer/challenge_qm.py",
        "c96f86f2f084f8273259e9a7219563746984cae154edc65ef2cfb83a46b82954",
    )
    for name in (
        "native_production",
        "native_medium",
        "native_export_system",
        "native_medium_table",
        "native_medium_timing",
        "native_medium_profiles",
        "native_switches",
        "native_response",
        "native_penetration",
        "test_production",
        "test_production_statistics",
    ):
        b.add(f"checks/{name}.py", PROJECT / f"interface/tests/general_ff/{name}.py")


def build(root, kit, target):
    validate(root, kit)
    b = Bundle()
    sources(b, root)
    for name in (
        "analysis/frozen.json",
        "analysis/controls.json",
        "analysis/pilot-history.jsonl",
        "analysis/pilot-contacts.json",
        "analysis/pilot-matched.json",
        "analysis/selected.json",
        "analysis/roundtrip.json",
        "analysis/records.json",
        "analysis/molecular.json",
        "analysis/diagnostic-records.json",
        "analysis/diagnostics.json",
        "analysis/resources.json",
        "cpu/references.json",
        "shards/b8m/manifest.json",
        "coverage/pilot-comparison.json",
        "coverage/report.json",
        "coverage/manifest.json",
        "contacts/report.json",
        "matched/analysis/report.json",
        "jobs/r1fit.log",
        "cpu/r1qm.intervention",
        "logs/r1qm.log",
        "logs/r1qm2.log",
        "runs/b8mr1/metrics.jsonl",
        "runs/b8mr1/terminal.json",
        "runs/b8mr1/complete.json",
        *CHECKS,
    ):
        b.add(name, root / name)
    for path in sorted((root / "analysis").glob("replay-*.json")):
        if path.name != "replay-2048.json":
            b.add("analysis/" + path.name, path)
    for k, v in read(root / "analysis/frozen.json")["telemetry"].items():
        name = f"telemetry/{k}/samples.csv"
        b.add(name, root / name, v["source"])
    for phase in ("static", "dynamics"):
        base = f"periodic/analysis/{phase}"
        for k, h in read(root / base / "verification.json")["checks"].items():
            name = f"{base}/{k}/checks.json"
            b.add(name, root / name, h)
    b.add("periodic/exports.json", root / "periodic/exports.json")
    b.tree(root / "periodic/analysis/timing", "periodic/analysis/timing", {".json"})
    for task, (block, *_) in ADVANCED.items():
        folder = root / "profiles"
        raw = folder / (task + ".json")
        data = read(raw)
        data["full_sha256"] = digest(raw)
        data[block] = {k: dict(errors=r["errors"]) for k, r in data[block].items()}
        b.add(f"profiles/{task}.json", json.dumps(data, allow_nan=False).encode())
        b.add(
            f"profiles/{task}/catalogue.json", folder / task / "catalogue.json", data["catalogue"]
        )
    b.tree(kit / "proof", "proof", {".json"})
    b.tree(root / "delivery", "delivery", {".md", ".html", ".json"})
    b.write(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "kit", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    build(a.root, a.kit, a.output)
