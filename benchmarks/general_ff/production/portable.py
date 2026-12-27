"""Assemble the separately versioned, offline-only R1 bundles and replay certificates."""

from __future__ import annotations

import argparse
from pathlib import Path

from medium.bundle import Bundle, check_release, digest, hcno, native, read
from production.verify_contract import KEY, STRUCTURE

DOCS = Path(__file__).resolve().parent
CHECKS = (
    "periodic/analysis/static/verification.json",
    "periodic/analysis/dynamics/verification.json",
    "matched/native/verification.json",
    "table/native-check/verification.json",
    "scale/2/report.json",
    "scale/5/report.json",
)


def validate(study, kit, *, test=False):
    catalog = check_release(study, kit)
    cert = read(kit / "proof/release.json")
    stage = read(study / "analysis/frozen.json")
    files = study / "periodic/exports"
    for name, case in catalog.items():
        record = read(kit / "proof" / (name + ".json"))
        if (
            record != read(files / name / "export.json")
            or record["subnetwork"]["source"] != cert["source"]
            or record["request"] != digest(kit / "examples" / (case["example"] + ".json"))
        ):
            raise ValueError("Changed exported request " + name)
    engine = read(kit / "proof/engine.json")["engine"]
    for path in CHECKS:
        if test and "dynamics" in path:
            continue
        info = read(study / path)
        if info["engine"] != engine:
            raise ValueError("Different external engine")
        if path.startswith("scale"):
            if (
                info["export"]["weight_manifest"] != cert["manifest"]
                or info["atoms"] != 7800 * info["repeat"] ** 3
                or info["export"]["inferences"] != 4
                or info["export"]["inference_batches"] != 1
                or not all(
                    0 <= info["errors"][k] <= tol
                    for k, tol in (("charge", 1e-10), ("force", 1e-8), ("energy", 1e-6))
                )
            ):
                raise ValueError("Large-system mismatch")
        if path.startswith("periodic"):
            for name, h in info["checks"].items():
                if h != digest((study / path).parent / name / "checks.json"):
                    raise ValueError("Changed periodic observation")
    if (
        cert["pilot_test"] != test
        or cert["source"] != stage["source"]
        or cert["architecture"] != STRUCTURE
        or cert["manifest"] != stage["manifest"]
        or cert["exporter"] != digest(kit / "src/export_system.py")
        or cert["auxiliary_response"] != digest(kit / "weights/response.pt")
    ):
        raise ValueError("Inconsistent offline archive")
    if not test and not (
        stage["key"] == KEY == cert["key"]
        and stage["step"] == cert["step"] == 110760
        and stage["replay"]["terminal_verified"]
        and read(study / "analysis/molecular.json")["source"] == stage["source"]
    ):
        raise ValueError("Unverified final record")


def assemble(study, kit, weights, out, *, test=False):
    validate(study, kit, test=test)
    results = (
        b"Integration test of an earlier checkpoint. Not an R1 release.\n"
        if test
        else study / "delivery/RESULTS.md"
    )
    prefix = "integration" if test else "general-ff-22"
    for mode, doc in (("native", "NATIVE.md"), ("hcno", "HCNO.md"), ("medium", "DEPLOY.md")):
        if mode == "native":
            b = native(study, kit, study / "periodic/exports")
        elif mode == "hcno":
            b = hcno(study, kit, weights)
            b.add("examples/box-types.json", kit / "examples/box-types.json")
        else:
            b = Bundle()
            b.tree(kit)
        if mode != "medium":
            del b.items["README.md"]
            b.add("proof/release.json", kit / "proof/release.json")
        b.add("README.md", DOCS / doc)
        b.add("RESULTS.md", results)
        if mode != "hcno":
            for path in CHECKS:
                if test and "dynamics" in path:
                    continue
                b.add("proof/tests/" + path, study / path)
        b.write(out / f"{prefix}-{mode}.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "kit", "hcno", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot-test", action="store_true")
    a = p.parse_args()
    assemble(a.root, a.kit, a.hcno, a.destination, test=a.pilot_test)
