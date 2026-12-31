"""Reconstruct native PubChem groups from the signed SPICE source without targets.

The old exclusion list contains hashes with no molecule attached. Reading the full
graph census is necessary. Rehashing just the published subset misses groups.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import molpy as mp

import chemistry
import scaffold_registry as registry
from field_response.common import digest, read, require, save
from nonbonded.identity import hashtext, key
from reference import ELEMENTS

SOURCE = "33a2cb88ca286f2a492bc0111db9b34bdff4baf044f6ea62893b6abe525f54c7"
NAME = "spice-index.bin"
INDEX = "9bb447fd8bf8d078c729ebc335d903c3179fecd2ca48bc3170f4c63ab19b652c"
FIT, DEV, HISTORY, CONFIRM = 1, 2, 4, 8
ROLE = {
    "old_fit": FIT,
    "old_dev": DEV,
    "extra_fit": FIT,
    "extra_dev": DEV,
    "historical": HISTORY,
    "neutral_confirmation": CONFIRM,
}
NAMES = {FIT: "fit", DEV: "dev", HISTORY: "historical", CONFIRM: "confirmation"}
WIDTH = 33


def exclusion(text, frames, has_scf):
    """Screen the actual connectivity, including bonds closing across SMILES pieces."""
    graph = mp.io.smiles.read_smiles(text).to_atomistic()
    elements = set(chemistry.numbers(graph))
    if frames < 10 or graph.n_atoms < 5 or 6 not in elements:
        return "size_or_carbon"
    if not elements.issubset(ELEMENTS):
        return "outside_elements"
    if graph.topology().n_components != 1:
        return "fragments"
    if not has_scf:
        return "no_scf"
    return None


def scan(data):
    """Visit each PubChem graph once, breaking duplicate ties by the published UID rank."""
    seen, counts, rejects = {}, Counter(), {}
    subsets = Counter()
    for i, uid in enumerate(data):
        if not i % 20000:
            print("source", i, len(seen), flush=True)
        row = data[uid]
        subset = row["subset"].asstr()[0]
        subsets[subset] += 1
        if not subset.startswith("SPICE PubChem "):
            counts["others"] += 1
            continue
        text = row["smiles"].asstr()[0]
        z = row["atomic_numbers"][:].astype(int).tolist()
        n = len(row["conformations"])
        try:
            reason = exclusion(text, n, "scf_dipole" in row)
            if reason:
                counts["filter"] += 1
                rejects[uid] = reason
                continue
            mol = chemistry.mapped_mol(text)
        except (ValueError, RuntimeError) as exc:
            counts["graph"] += 1
            rejects[uid] = "graph " + str(exc)[:180]
            continue
        require(chemistry.numbers(mol) == z, "Different map order " + uid)
        group = chemistry.group_key(mol)
        identity = key(mol)
        rank = hashtext("general-ff-32|" + uid)
        if identity in seen:
            prior = seen[identity]
            require(prior["group"] == group, "One graph with different scaffolds")
            counts["repeat"] += 1
            if prior["rank"] < rank:
                rejects[uid] = "repeated_graph"
                continue
            rejects[prior["uid"]] = "repeated_graph"
        seen[identity] = dict(
            uid=uid,
            smiles=text,
            z=z,
            frames=n,
            group=group,
            rank=rank,
            net=chemistry.net_charge(mol),
            bonds=mol.topology().bonds().tolist(),
        )
    require(
        sum(counts.values()) + len(seen) == len(data) == 113986
        and len(seen) == 27553
        and counts["repeat"] == 175
        and [uid for uid, why in rejects.items() if why.startswith("graph ")] == ["135090282"],
        "Different SPICE molecular census",
    )
    return seen, counts, subsets, rejects


def check_record(original, observed):
    require(
        all(observed[k] == original[k] for k in ("uid", "rank", "smiles", "z", "net", "frames"))
        and observed["group"] == registry.native(original["group"])
        and sorted(sorted(pair) for pair in observed["bonds"])
        == sorted(sorted(pair) for pair in original["bonds"]),
        "Changed historical graph " + original["uid"],
    )


def history(seen, root=None):
    """Return native rows in the exact #32 order recovered from signed #132."""
    from scaffold_index import SUPPLEMENT

    if root is None:
        root = Path(
            os.environ.get(
                "MOLNEX_SPICE_HISTORY", registry.runtime() / "general-ff-132-20261216T0010Z"
            )
        )
    meta = read(root / "records/population.json", SUPPLEMENT["132"])
    require(
        registry.original(meta)
        and meta["source"] == SOURCE
        and meta["partition"] == registry.SPICE_PROGRAM,
        "Wrong SPICE history",
    )
    by_uid = {t["uid"]: r for r, t in seen.items()}
    keys = {}
    for signed in meta["graphs"]:
        require(signed["split"] == "historical", "Unexpected history role")
        tag = by_uid[signed["uid"]]
        row = seen[tag]
        check_record(signed, row)
        keys[tag] = dict(row, split="historical", historical_group=signed["group"])
    ranks = [r["rank"] for r in keys.values()]
    require(
        len(keys) == len(set(ranks)) == len(meta["graphs"]) == 5397
        and sorted(ranks) == ranks
        and sum(t["frames"] for t in keys.values()) == 269621,
        "Different #32 holdout",
    )
    return keys


def registered(seen, initial, previous, population):
    from scaffold_index import SUPPLEMENT

    early = read(initial / "records/roster.json", SUPPLEMENT["125"])
    panel = read(population / "records/roster.json", SUPPLEMENT["135"])
    require(
        registry.original(early)
        and registry.original(panel)
        and early["source"] == panel["source"] == SOURCE
        and panel["group"] == SUPPLEMENT["125"]
        and early["program"] == registry.SPICE_PROGRAM,
        "Different registered source",
    )
    annotations = panel["calibration"] + panel["confirmation"]
    require(
        [dict(t, pool="old_" + t["split"]) for t in early["records"]]
        == annotations[: len(early["records"])],
        "Changed original records",
    )
    by_uid = {r["uid"]: r for r in seen.values()}
    old = history(seen, previous)
    roles = dict.fromkeys((r["group"] for r in seen.values()), 0)
    for t in old.values():
        roles[t["group"]] |= HISTORY
    active = {t["uid"] for t in old.values()}
    for t in annotations:
        row = by_uid[t["uid"]]
        require(t["uid"] not in active, "Duplicate signed SPICE entry")
        active.add(t["uid"])
        check_record(t, row)
        roles[row["group"]] |= ROLE[t["pool"]]
    require(len(active) == 19449, "Missing registry assignments")
    stats = Counter(
        "+".join(label for bit, label in NAMES.items() if mask & bit) or "unassigned"
        for mask in roles.values()
    )
    mixed = {group for group, mask in roles.items() if mask.bit_count() > 1}
    excluded = Counter(t["pool"] for t in annotations if by_uid[t["uid"]]["group"] in mixed)
    excluded["historical"] = sum(t["group"] in mixed for t in old.values())
    return roles, dict(
        registered=len(active),
        groups=len(roles),
        original_groups=len(early["blocked"]),
        history=len(old),
        history_frames=sum(t["frames"] for t in old.values()),
        roles=stats,
        mixed=len(mixed),
        excluded=excluded,
    )


def encode(roles):
    return b"".join(registry.raw_key(k) + bytes([v]) for k, v in sorted(roles.items()))


@lru_cache(maxsize=1)
def _read(path, stamp):
    raw = path.read_bytes()
    require(
        raw and len(raw) % WIDTH == 0 and hashlib.sha256(raw).hexdigest() == stamp,
        "Wrong SPICE index",
    )
    roles = {raw[i : i + 32].hex(): raw[i + 32] for i in range(0, len(raw), WIDTH)}
    require(
        all(mask < 16 for mask in roles.values()) and encode(roles) == raw, "Invalid SPICE index"
    )
    return MappingProxyType(roles)


def index():
    path = Path(os.environ.get("MOLNEX_SPICE_INDEX", registry.resource(NAME)))
    return _read(path.resolve(), INDEX)


def partition(group, roles=None):
    """Retain registered roles. Quarantine merged groups. Split only unused graphs."""
    roles = index() if roles is None else roles
    mask = roles[group]
    if mask:
        return NAMES.get(mask, "mixed")
    return "dev" if int(hashtext("molpy-spice-dev-v1|" + group), 16) % 5 == 0 else "fit"


def build(a):
    import h5py

    import scaffold_audit as audit
    from scaffold_index import SUPPLEMENT

    require(digest(a.source) == SOURCE, "Wrong SPICE source")
    with h5py.File(a.source, "r") as source:
        seen, counts, _, rejected = scan(source)
    roles, stats = registered(seen, a.initial, a.history, a.population)
    path = a.out / "resources" / NAME
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(encode(roles))
    token = digest(path)
    require(token == INDEX, "SPICE registry changed")
    require(_read(path.resolve(), token) == roles, "SPICE index mismatch")
    print(token, stats, flush=True)
    print(
        save(
            a.out / "records/spice-audit.json",
            dict(
                program=digest(__file__),
                implementation=audit.implementation(),
                source=SOURCE,
                records=SUPPLEMENT,
                registry=registry.INDEX,
                index=token,
                population=len(seen),
                counts=counts,
                graph_errors={k: v for k, v in rejected.items() if v.startswith("graph ")},
                **stats,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "initial", "history", "population", "out"):
        parser.add_argument(arg, type=Path)
    build(parser.parse_args())
