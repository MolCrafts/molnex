"""Check the unified entry against the actual frozen output bytes of all 27 older examples."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_delivery import verify

PRIOR = "95cf0c2c1ca84927d52779d69858b17df176fa7197024cede37c75865ac8432d"


def check(kit, dest, legacy, previous, workers):
    if verify.offline.sha(previous) != PRIOR or not 1 <= workers <= 6:
        raise ValueError("Wrong baseline or worker count")
    baseline = json.loads(previous.read_bytes())
    cases = baseline["records"]
    if len(cases) != 12:
        raise ValueError("Missing 60A control")
    dest.mkdir()
    old = verify.recheck(kit, dest / "regression", legacy, workers)
    if old != baseline["legacy"]:
        raise ValueError("Changed pre-60A controls")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        newer = dict(
            executor.map(
                lambda k: verify.legacy(kit, dest, baseline, (cases[k]["target"], k, "")), cases
            )
        )
    result = dict(
        prior=PRIOR,
        program=verify.offline.sha(Path(__file__)),
        legacy=old,
        rank=newer,
        kit=verify.offline.sha(kit / "sources.json"),
        entry=verify.offline.sha(kit / "ff.py"),
    )
    out = dest / "index.json"
    out.write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    print(verify.offline.sha(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "dest", "legacy", "previous"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    check(**vars(p.parse_args()))
