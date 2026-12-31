"""Record fresh predictions without loading any target. No MD or force implementation here."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import native_transfer_panel as engine
from cluster_transfer import audit, data
from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_validation import native, panel


def run(a):
    torch.set_num_threads(1)
    if digest(a.binary) != data.ENGINE:
        raise ValueError("Unapproved LAMMPS")
    rows = panel.pairs(a.root)
    policy = native.signature(a.name)
    source = dict(
        caller=digest(Path(__file__)),
        verification=digest(Path(native.__file__)),
        reader=engine.source(),
    )
    nums = native.layout(rows, a.shard, a.count)
    trial = panel.pilot(rows)
    mark = dict(policy=policy, source=source, numbers=nums, pilot=trial)
    folder = a.dest
    if folder.exists():
        if read(folder / "start.json") != mark or (folder / "index.json").exists():
            raise ValueError("Incompatible existing run")
    else:
        folder.mkdir(parents=True)
        save(folder / "start.json", mark)
    elements = sorted({z for i in nums for z in rows[i]["elements"]})
    records = {}
    start = time.monotonic()
    for b in policy["branches"]:
        info = selection.plan(a.weights, data.setting(b), elements)
        if info["short_range"] != policy["weights"]:
            raise ValueError("Changed readout")
        model = selection.load(a.weights, info)
        for i in nums:
            tag = f"{b}-{i:04d}"
            dst = folder / tag
            repeated = i in trial
            if dst.exists():
                item = read(dst / "result.json")
                audit.check_case(dst, item, rows[i], b, repeated)
            else:
                item = engine.measure(a, rows[i], b, dst, model, info, None, repeat=repeated)
                save(dst / "result.json", item)
                if not repeated:
                    for sub in ("first", "scan", "engine"):
                        (dst / sub / "system.table").unlink()
            records[tag] = item
            if repeated or len(records) % 8 == 0:
                print(
                    tag,
                    len(records),
                    round(time.monotonic() - start, 2),
                    item["maximum"]["force"],
                    flush=True,
                )
        del model
    if policy != native.signature(a.name) or source["reader"] != engine.source():
        raise ValueError("Verification code changed mid-run")
    print(
        save(
            folder / "index.json", dict(**mark, records=records, seconds=time.monotonic() - start)
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "binary", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("name", choices=tuple(native.SUITES))
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    run(p.parse_args())
