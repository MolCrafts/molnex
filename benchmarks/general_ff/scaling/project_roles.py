"""Independently reproduce the MBIS split from the signed pre-MolPy indices.

This pass never opens coordinates, densities, or evaluation labels. Its
checksums allow the separately parsed MolPy indices to be checked byte for
byte before the first density is converted.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import scaffold_audit as audit
import scaffold_registry as registry
from extend_density import NATIVE_CENSUS
from ion_model import ION_PANEL
from train import PANEL, save_json

SELECTION = "c1af7b9844806c6ad83b5ca4c0a1d333f36b2f86c7ca8d16832b4c0f86a99dc5"
# Reviewed once on the original release, with the original 0.05 e criterion.
# These records still have to fail an independent physical check on every rebuild.
EXCLUDED = {4: "923eff5f047452b194e5ea47f140c101"}
ROLES = {registry.FIT: "train", registry.HELD: "held", registry.RESERVED: "reserved"}
BITS = {"fit": registry.FIT, "held": registry.HELD, "reserved": registry.RESERVED}


def project(history, panels):
    reg = registry.registry()
    sources = audit.book(history / "source/inventory.json", audit.INVENTORY)["shards"]
    primary = [
        rec["group"]
        for name, pin in (("qm", PANEL), ("ion_qm", ION_PANEL))
        for rec in audit.book(panels / name / "panel.json", pin)["records"]
    ]
    blocked = registry.project(primary)
    selection = audit.book(panels / "external/selection.json", SELECTION)["records"]
    external = {r["uid"]: reg.entry(r["group"])[0] for r in selection}
    if len(blocked) != 118 or len(external) != 192:
        raise ValueError("Changed QM groups")
    previous = set()
    seen = set()
    assignments = {}
    counts = Counter()
    held = Counter()
    shards = {}
    for i, spec in enumerate(sources):
        order = hashlib.sha256()
        eligible = hashlib.sha256()
        table = hashlib.sha256()
        accepted = Counter()
        parts = Counter()
        for j, (uid, old, role, fields) in enumerate(
            audit.locked_rows(history, spec["index_sha256"], i)
        ):
            if uid in seen:
                raise ValueError(f"Duplicate historical UUID {uid}")
            seen.add(uid)
            key, bits = reg.entry(old)
            if not bits & BITS[role] or bool(bits & registry.RESERVED) != (key in blocked):
                raise ValueError(f"Wrong registry entry for {uid}")
            part = ROLES.get(bits, "quarantine")
            if assignments.setdefault(key, part) != part:
                raise ValueError(f"Mixed assignment for {uid}")
            if uid in external:
                if i != 7 or external.pop(uid) != key or part not in ("held", "quarantine"):
                    raise ValueError("Unexpected external panel")
                held[part] += 1
            if part == "train":
                order.update((uid + "\n").encode())
                if uid != EXCLUDED.get(i):
                    eligible.update((uid + "\n").encode())
                    accepted["molecules"] += 1
                    accepted["atoms"] += fields[1]
                    if i:
                        accepted["edges"] += fields[2]
                else:
                    accepted["excluded"] += 1
            parts[part] += 1
            if i or j >= 70000:
                tag = ("known_held" if key in previous else "new_held") if part == "held" else part
                table.update(("\t".join([uid, key, tag, *map(str, fields)]) + "\n").encode())
            elif not i:
                previous.add(key)
        if sum(parts.values()) != spec["nominations"] or accepted["excluded"] != int(i in EXCLUDED):
            raise ValueError("Changed historical count or exclusion")
        if i == 0:
            if table.hexdigest() != NATIVE_CENSUS:
                raise ValueError("Inconsistent first-shard projection")
            previous = set(assignments)
        counts.update(parts)
        shards[str(i)] = dict(
            counts=parts,
            train=order.hexdigest(),
            eligible=eligible.hexdigest(),
            accepted=accepted,
            table=table.hexdigest(),
        )
        print(i, parts, flush=True)
    if external or len(seen) != 3082151 or len(assignments) != 592439 or sum(held.values()) != 192:
        raise ValueError("Incomplete historical census")
    return dict(shards=shards, counts=counts, groups=Counter(assignments.values()), external=held)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    save_json(project(args.history, args.panels), args.output)
