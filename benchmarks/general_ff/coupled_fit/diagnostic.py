"""Check the 31B stress test against scalar, packed-geometry and stock-engine outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from coupled_fit import baseline, cache, fields
from fixed_fit.contract import digest, read, require, save

DIRECT = "aea1094d60defa052fc75c83355122d5659f32f92519052636f5e3369cbe724d"
ACCELERATOR = "ab10c6351ff6630008c85b8308315b77320a64135350c9e5bf665f4c3945386c"


def check(root, previous, large, contacts, direct, fast):
    a, pairs = baseline.baseline(previous, large, contacts)
    parent = read(root / "records/diagnostic.json", baseline.DIAGNOSTIC)
    p = root / "cache/diagnostic.npz"
    require(parent["arrays"] == digest(p), "Changed fixed terms")
    with np.load(p, allow_pickle=False) as f:
        expected = cache.shifted(a, dict(f))
    sig = read(root / "records/native-dev-diagnostic.json", DIRECT)
    static = dict(branch="31B", approved=False, weights=fields.lookup.SIGNED)
    errors = cache.compare_native(root, "diagnostic", DIRECT, static, pairs, expected)
    require(
        read(direct / "signature.json") == sig["signature"]
        and sig["signature"]["program"] == digest(root / "evidence/native_coupled_direct.py")
        and sig["graphs"] == 25
        and sig["frames"] == 96
        and len(sig["results"]) == 32,
        "Native direct reference changed",
    )
    stats = []
    receipts = {}
    for key, stamp in sorted(sig["results"].items()):
        case = read(direct / key / "result.json", stamp)
        scan = read(direct / key / "scan/scan.json", case["scan"])
        raw = direct / key / "engine"
        new = fast / key / "engine"
        proof = fast / key / "parity.json"
        meta = read(proof)
        split = read(new / "sections.json", meta["sections"])
        require(
            meta["parent"] == stamp
            and meta["program"] == ACCELERATOR
            and meta["frames"] == 3
            and split["source"] == scan["files"]
            and meta["binary"] == sig["signature"]["engine"]
            and case["engine"]["dump"]
            == meta["engine"]["dump"]
            == digest(raw / "frames.dump")
            == digest(new / "frames.dump")
            and meta["engine"]["log"] == digest(new / "log.lammps")
            and case["engine"]["log"] == digest(raw / "log.lammps")
            and all(digest(new / k) == v for k, v in split["inputs"].items()),
            "Engine or curve change",
        )
        stats.append([split[k] for k in ("sections", "pairs", "commands", "conversion", "elapsed")])
        receipts[key] = digest(proof)
    stats = np.asarray(stats)
    log = root / "logs/nativediagnosticdev1.log"
    raw = [float(v) for v in re.findall(r"returncode=0 elapsed_s=([0-9.]+)", log.read_text())]
    require(len(raw) == 32 and np.min(raw) > 0, "Missing direct timings")
    timing = dict(
        direct=float(np.sum(raw)),
        compiled=float(stats[:, 4].sum()),
        build=float(stats[:, 3].sum()),
        sections=int(stats[:, 0].sum()),
        pairs=int(stats[:, 1].sum()),
        commands=int(stats[:, 2].sum()),
    )
    print(errors, timing)
    print(
        save(
            root / "records/engine-diagnostic.json",
            dict(
                program=digest(Path(__file__)),
                spec=fields.SPEC,
                static=static,
                native=DIRECT,
                diagnostic=baseline.DIAGNOSTIC,
                reference=cache.STRESS,
                timing=timing,
                log=digest(log),
                parity=receipts,
                errors=errors,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "large", "contacts", "direct", "fast"):
        p.add_argument(k, type=Path)
    check(**vars(p.parse_args()))
