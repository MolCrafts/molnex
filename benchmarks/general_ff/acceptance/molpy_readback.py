"""Recheck the three delivered directories and both sets of numerical receipts.

Use the recorded comparison SHA-256 as the trust anchor. Reconstruct the
pre-validation directories in scratch from the checked payload. There is no
need to retain a second copy of the weights, raw LAMMPS output or trajectories.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from acceptance import molpy_release as build
from acceptance.molpy_validation import CHECKS, REPORTS, compare
from acceptance.release import sync
from field_response.common import digest, read, require


def original_files(directory, name):
    """Separate exactly the reports added by publish() from the original inputs."""
    files = build.check_payload(directory)
    require(REPORTS[name] <= files.keys(), "Incomplete validation reports")
    return {
        k: build.read_verified(directory / k, token)
        for k, token in files.items()
        if k not in REPORTS[name]
    }


def verify(kit, receipts, token):
    before = receipts / "before"
    after = receipts / "after"
    proof = read(after / "comparison.json", token)
    require(proof["matches"] == sorted(CHECKS), "Incomplete set of engine receipts")
    stamp = proof["verified_staging"]
    read(before / "index.json", stamp)
    with tempfile.TemporaryDirectory(prefix="molpy-readback-") as work:
        scratch = Path(work)
        stage = scratch / "stage"
        stage.mkdir()
        runtime = kit / build.RUNTIME
        build.runtime(runtime, stage / build.RUNTIME, verified=build.check_payload(runtime))
        for name in build.PROGRAM:
            sync(original_files(kit / name, name), name, stage)

        # compare() creates its result exclusively. Never rewrite an archived receipt.
        replay = scratch / "after"
        for key, (relative, _) in CHECKS.items():
            dest = replay / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            expected = proof["verified_delivery"]["checks"][key]
            dest.write_bytes(build.read_verified(after / relative, expected))
        compare(stage, before, stamp, kit, replay)
        require(digest(replay / "comparison.json") == token, "Different comparison")
    print(f"Verified {len(CHECKS)} receipts and the delivered MolPy directories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("comparison_sha256")
    args = parser.parse_args()
    verify(args.kit, args.receipts, args.comparison_sha256)
