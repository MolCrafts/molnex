"""Reconstruct experiment 137's payload and verify it against the archived file list.

The old summary contained volatile log hashes from an ephemeral filesystem. Recompute
it against local builds separately. No changes to the original snapshots are made.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from compact_delivery import package
from effective_point import effective, entry, release, stage
from field_response.common import digest, read, require, save


def recover(root: Path, dest: Path):
    def experiment(i):
        (folder,) = root.glob(f"general-ff-{i}-*")
        return folder

    archived = read(experiment(137) / "records/kit1.json", release.STAGING)
    require(archived["program"] == digest(stage.__file__), "Stage program changed")
    package.stage(
        experiment(127),
        experiment(131),
        experiment(131) / "demo1",
        experiment(129) / "example3/poses.json",
        dest,
    )
    (dest / "src/compact_delivery").mkdir()
    (dest / "src/compact_parts.py").rename(dest / "src/compact_delivery/parts.py")
    (dest / "src/effective_point").mkdir()
    shutil.copyfile(entry.__file__, dest / "compact_ff.py")
    shutil.copyfile(effective.__file__, dest / "src/effective_point/effective.py")
    shutil.copyfile(package.HERE / "requirements.txt", dest / "requirements.txt")
    demo = stage.example(dest)
    require(demo == archived["example"], "Different point example")
    target = dict(archived["contents"])
    previous_summary = target.pop("validation-physical.json")
    current = {f.relative_to(dest).as_posix(): digest(f) for f in dest.rglob("*") if f.is_file()}
    require(current == target, "A source, parameter, example or input changed")
    check = stage.examine(
        argparse.Namespace(
            dest=dest,
            prune=experiment(126),
            student=experiment(127),
            profiles=experiment(136),
        )
    )
    require(check == archived["comparison"], "Different historical atoms")
    return dict(
        historical=release.STAGING,
        omitted_old_report=previous_summary,
        recovered_files=len(current),
        comparison=check,
        example=demo,
        program=digest(__file__),
        payload=current,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dest", "receipt"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(save(a.receipt, recover(a.root, a.dest)))
