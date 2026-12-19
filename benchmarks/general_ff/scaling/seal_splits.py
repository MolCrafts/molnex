"""Freeze one cross-shard MolPy assignment before any MBIS labels are read."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import native_split as native
import scaffold_audit as audit
import scaffold_registry as registry
from census_all import existing, inventory
from extend_density import NATIVE_CENSUS
from native_split import sign
from packed import sha
from project_roles import SELECTION
from train import NATIVE_CHECK, save_json, training_inputs


def check_role(group, part, blocked):
    mask = registry.registry().roles.get(registry.raw_key(group))
    if mask is None or bool(mask & registry.RESERVED) != (group in blocked):
        raise ValueError("Invalid primary panel assignment")
    if mask not in (registry.FIT, registry.HELD, registry.RESERVED):
        assigned = "quarantine"
    else:
        assigned = {registry.FIT: "train", registry.HELD: "held", registry.RESERVED: "reserved"}[
            mask
        ]
    if assigned != part:
        raise ValueError("MolPy scaffold would cross partitions")


def seal(root, indices):
    training_inputs(root)
    out = root / "split-all.json"
    if out.exists():
        raise FileExistsError(out)
    frozen = native.expected()
    known, blocked, first = existing(root, native=True)
    selection = audit.book(root / "external/selection.json", SELECTION)["records"]
    external = {row["uid"]: registry.native(row["group"]) for row in selection}
    ext_groups = set(external.values())
    if (
        len(external) != 192
        or len(ext_groups) != 192
        or len(blocked) != 118
        or ext_groups & blocked
    ):
        raise ValueError("Invalid or duplicate QM panel")
    selected = []
    excluded = []
    groups = {}
    seen = set()
    candidates = {k: [] for k in ("neutral", "positive", "negative")}
    diagnostic = set()
    by_shard = {}
    totals = Counter()
    roles = Counter()
    orders = {}
    for i, spec in enumerate(inventory(root)):
        key = str(i)
        index = indices / (spec["hdf5"] + ".csv")
        _, folder, _ = native.catalogue(root, i, index)
        digest = hashlib.sha256()
        shards = Counter()
        parts = Counter()
        for row, part in native.joined(root, i, index, folder):
            uid, _, group, q, _, _ = row
            if uid in seen:
                raise ValueError(f"Duplicate UUID {uid}")
            seen.add(uid)
            if group not in groups:
                check_role(group, part, blocked)
                groups[group] = part
            elif groups[group] != part:
                raise ValueError(f"Conflicting assignments for {group}")
            if uid in external:
                if i != 7 or external.pop(uid) != group or part not in ("held", "quarantine"):
                    raise ValueError(f"Invalid external role for {uid}")
                if part == "held" and group in known:
                    raise ValueError("External validation overlaps the parent data")
                (selected if part == "held" else excluded).append(uid)
            category = sign(q)
            shards[part + "/" + category] += 1
            parts[part] += 1
            if part == "train":
                digest.update((uid + "\n").encode())
            elif (
                i
                and part == "held"
                and group not in known
                and group not in ext_groups
                and group not in diagnostic
            ):
                diagnostic.add(group)
                candidates[category].append((i, *row))
        if not i and seen != first:
            raise ValueError("Incomplete parent inventory")
        orders[key] = digest.hexdigest()
        check = frozen["shards"][key]
        if (
            orders[key] != check["train"]
            or parts != check["counts"]
            or sum(parts.values()) != spec["nominations"]
        ):
            raise ValueError(f"Wrong assignments or training order for shard {i}")
        totals.update(shards)
        roles.update(parts)
        by_shard[key] = shards
        print(i, parts, flush=True)
    counts = Counter(groups.values())
    fit = {k for k, v in groups.items() if v == "train"}
    evaluation = {k for k, v in groups.items() if v == "held"}
    classified = {"held": len(selected), "quarantine": len(excluded)}
    if (
        external
        or fit & evaluation
        or (blocked | ext_groups) & fit
        or len(seen) != native.TOTAL
        or counts != frozen["groups"]
        or roles != frozen["counts"]
        or roles["train"] != native.NOMINATED
        or classified != frozen["external"]
        or len(selected) != native.EXTERNAL
        or len(blocked & groups.keys()) != 118
    ):
        raise ValueError("Overlapping scaffolds, incomplete inventory or wrong QM memberships")
    n = min(10000, *map(len, candidates.values()))
    if n == 0:
        raise ValueError("No new diagnostics")
    examples = [list(row) for items in candidates.values() for row in items[:n]]
    diag = root / "diagnostic.json"
    save_json(
        dict(columns=["shard", "uid", "smiles", "group", "net", "n", "e"], records=examples), diag
    )
    result = dict(
        unique_uuids=len(seen),
        expected=native.EXPECTED,
        registry=registry.INDEX,
        prefix=NATIVE_CHECK,
        extension=NATIVE_CENSUS,
        census=sha(root / "census/manifest.json"),
        qm_selection=SELECTION,
        qm_eligible=selected,
        qm_quarantined=excluded,
        qm_primary=len(blocked),
        qm_primary_mixed=sum(groups[k] == "quarantine" for k in blocked),
        qm_external_parent_overlap=len(ext_groups & known),
        qm_overlap=len((blocked | ext_groups) & fit),
        scaffolds_intersection=len(fit & evaluation),
        groups=counts,
        roles=roles,
        shards=by_shard,
        totals=totals,
        training_order=orders,
        train_count=roles["train"],
        candidate_counts={k: len(v) for k, v in candidates.items()},
        selected_per_category=n,
        diagnostic=sha(diag),
        code=sha(Path(__file__)),
        reader=sha(Path(native.__file__)),
    )
    save_json(result, out)
    print(sha(out), counts, roles, classified, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", type=Path)
    args = p.parse_args()
    seal(args.root, args.indices)
