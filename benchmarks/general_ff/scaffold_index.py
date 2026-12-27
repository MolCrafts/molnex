"""Join eight label-free MBIS audits. Keep a compact, signed replay index."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import scaffold_audit as audit
import scaffold_registry as registry
from chemistry import group_key, mapped_mol, numbers

BITS = {"fit": registry.FIT, "held": registry.HELD, "reserved": registry.RESERVED}
PREVIOUS = "87a90148d2a6ae03b75e17ec7fb34774a8a9f33a5e6d569e69093f71c9b75f01"
SUPPLEMENT = {
    "125": "63309d803d5b550652b475c386168e2bd2673bb42939e8ee3670a33bbac676a3",
    "132": "cd2294daa1247f1e4ecf741f3589344c832e5490bd8f9fd2d3db9fe88f0bbc26",
    "135": "db4f4519c75200d5746378a138859c3fb8b6d39a97b3f9513a3231bc8ef8c7b4",
}


def associate(links, historical, native):
    if links.setdefault(historical, native) != native:
        raise ValueError(f"Historical scaffold split during replay {historical.hex()}")


def consume(folder, index, entry, links, masks, owners):
    meta = json.loads((folder / f"shard-{index}.json").read_bytes())
    if (
        meta["shard"] != index
        or meta["rows"] != entry["nominations"]
        or meta["source"] != entry["index_sha256"]
        or meta["rejected"]
        or any(meta[k] != v for k, v in audit.implementation().items())
    ):
        raise ValueError(f"Missing, partial or mismatched MBIS audit {index}")
    path = audit.checked(folder / f"groups-{index}.tsv", meta["association_sha256"])
    counts = Counter()
    previous = None
    with path.open(encoding="ascii") as f:
        for i, line in enumerate(f, 1):
            native, old, role, number = line.split()
            n, k = registry.raw_key(native), registry.raw_key(old)
            bit = BITS[role]
            size = int(number)
            if size <= 0 or previous is not None and previous >= (n, k, role):
                raise ValueError(f"Invalid group order or count on shard {index}")
            previous = n, k, role
            associate(links, k, n)
            if owners.setdefault(k, bit) != bit:
                raise ValueError("The original census already splits a scaffold across roles")
            masks[n] = masks.get(n, 0) | bit
            counts[role] += size
    if (
        not previous
        or i != meta["groups"]
        or counts != meta["roles"]
        or sum(counts.values()) != meta["rows"]
    ):
        raise ValueError(f"Inconsistent MBIS totals on shard {index}")
    return meta


def preserve_roles(previous, links, owners, masks):
    """Keep every prior exclusion when corrected ring perception splits a group.

    The earlier signed MolPy table contributes only provenance. Molecular
    keys come from the current graph audit. A new merge inherits every
    member's roles, even if only one member was previously quarantined.
    """
    changed = set()
    for historical, role in owners.items():
        _, prior = previous.entry(historical.hex())
        if not prior & role:
            raise ValueError("Missing historical role in previous MolPy index")
        native = links[historical]
        if prior & ~masks[native]:
            changed.add(native)
            masks[native] |= prior
    return len(changed)


def summarize(folder, links, masks, owners):
    """Aggregate by union of roles, including every member of a mixed group."""
    multiplicity = Counter(links.values())
    by_mask = Counter(masks.values())
    total = Counter()
    usable = Counter()
    mixed = Counter()
    for path in (folder / f"groups-{i}.tsv" for i in range(8)):
        with path.open(encoding="ascii") as lines:
            for line in lines:
                n, _, role, count = line.split()
                mask = masks[bytes.fromhex(n)]
                total[role] += int(count)
                if mask == BITS[role]:
                    usable[role] += int(count)
                else:
                    mixed[role] += int(count)
    return dict(
        rows=sum(total.values()),
        roles=total,
        historical=len(links),
        historical_roles={k: list(owners.values()).count(v) for k, v in BITS.items()},
        native=len(masks),
        merged=sum(count > 1 for count in multiplicity.values()),
        multiplicity=Counter(multiplicity.values()),
        by_role={
            "+".join(k for k, v in BITS.items() if mask & v): n for mask, n in by_mask.items()
        },
        mixed=sum(v for k, v in by_mask.items() if k.bit_count() > 1),
        excluded=mixed,
        separate=usable,
    )


def add_records(links, rows):
    """Register the older SPICE and scan identifiers by their frozen rows."""
    count = 0
    for r in rows:
        mol = mapped_mol(r["smiles"])
        edges = sorted(sorted(pair) for pair in mol.topology().bonds().tolist())
        if numbers(mol) != r["z"] or edges != sorted(sorted(pair) for pair in r["bonds"]):
            raise ValueError(f"Changed molecular graph {r['uid']}")
        associate(links, registry.raw_key(r["group"]), registry.raw_key(group_key(mol)))
        count += 1
    return count


def supplement(links, a):
    from bonded_profiles import scaffold_check as check

    first = audit.book(a.initial / "records/roster.json", SUPPLEMENT["125"])
    old = audit.book(a.history / "records/population.json", SUPPLEMENT["132"])
    cohort = audit.book(a.population / "records/roster.json", SUPPLEMENT["135"])
    counts = {
        "125": add_records(links, first["records"]),
        "132": add_records(links, old["graphs"]),
        "135": add_records(links, cohort["calibration"] + cohort["confirmation"]),
    }
    for name, rows in check.panels(a.spice, a.scan, a.pilot, a.experiment):
        counts[name] = add_records(links, rows)
    return dict(inputs={**SUPPLEMENT, **check.SOURCE}, rows=counts)


def write_index(path, links, masks):
    with path.open("xb") as f:
        for k, n in sorted(links.items()):
            f.write(k + n + bytes([masks.get(n, 0)]))
    if path.stat().st_size != len(links) * registry.WIDTH:
        raise ValueError("Incorrect scaffold index length")
    return audit.digest(path)


def run(a):
    manifest = audit.book(a.source / "inventory.json", audit.INVENTORY)
    links, masks, owners = {}, {}, {}
    shards = [
        consume(a.folder, i, entry, links, masks, owners)
        for i, entry in enumerate(manifest["shards"])
    ]
    if len(shards) != 8 or sum(s["rows"] for s in shards) != 3082151:
        raise ValueError("Incomplete index set")
    previous = registry.Registry(a.previous, PREVIOUS)
    inherited = preserve_roles(previous, links, owners, masks)
    mbis = summarize(a.folder, links, masks, owners)
    print(mbis, flush=True)
    extra = supplement(links, a)
    path = a.out / "resources" / registry.NAME
    pin = write_index(path, links, masks)
    if pin != registry.INDEX:
        raise ValueError("Frozen scaffold mappings changed")
    report = dict(
        program=audit.digest(Path(__file__)),
        mbis=mbis,
        previous=PREVIOUS,
        inherited_groups=inherited,
        shards=shards,
        supplement=extra,
        index=pin,
        associations=len(links),
        inventory=audit.INVENTORY,
        census=audit.CENSUS,
        original=audit.FIRST,
        extension=audit.REST,
    )
    with (a.out / "records/scaffold-audit.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(len(links), pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "folder",
        "initial",
        "history",
        "population",
        "spice",
        "scan",
        "pilot",
        "experiment",
        "out",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--previous",
        type=Path,
        default=registry.resource(registry.NAME).parent.parent / registry.NAME,
        help="Signed MolPy scaffold index before the bridged-ring correction",
    )
    run(parser.parse_args())
