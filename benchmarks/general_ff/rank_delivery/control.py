"""Exercise the new 128-step fixtures on the sealed 30A control before unblinding."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_delivery import stage, verify


def control(kit, dest, base, period, old):
    prior = read(old, "8f6741fdd10d01e954e49a78b657ad7f8b4a013cbd3779148d3fcc808b3f4993")
    if (
        prior["prior"] != stage.LEGACY
        or digest(kit / "weights/30A/manifest.json") != selection.READOUTS["30A"]
    ):
        raise ValueError("Incorrect control")
    labels = stage.requests(kit, base, period, "30A")
    dest.mkdir()
    import shutil

    shutil.copytree(kit / "src", dest / "stripped/src")
    shutil.copyfile(kit / "ff.py", dest / "stripped/ff.py")
    with ThreadPoolExecutor(max_workers=4) as executor:
        for k, v in executor.map(
            lambda s: verify.candidate(kit, dest, selection.READOUTS["30A"], s, "30A"), labels
        ):
            prior.setdefault("records", {})[k] = v
    print(save(dest / "index.json", dict(**prior, control=selection.READOUTS["30A"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "dest", "base", "period", "old"):
        p.add_argument(k, type=Path)
    control(**vars(p.parse_args()))
