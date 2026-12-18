"""Stream verified blocks into preallocated storage and restore fp64 before use."""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from packed import EDGE_KEYS, offsets, sha
from reference import VERSION
from train import read_json
from train_expanded import EXTRA, HELD_COUNT, Expanded

SPLIT_ALL = "a64421f03d525dadea9d735cbbd035ea1de4c42f3be32d0b47e00422700003af"
PANEL_ALL = "2b2574765fc025a50fc4ade879981eec9fcb06d0b7e1025140eb989e658e880d"
B5X = "8b1488f0c6e427ec9216b37b746808acb73829989154f6338dd2c6ee4267f1f2"
DISCRETE = ("node", "edge")
UNUSED = ("const", "dipole")
NOMINATED = 2438721
COUNT = 2438720
# Exceptions are pinned to independent, full-partition audits, before training.
ISSUES = {
    4: "6c45b016af254470dc67221a936d549f669032acf238817d777e5162a190d9ff",
}


def verified(root, name, digest):
    path = root / name
    if sha(path) != digest:
        raise ValueError(f"Changed input {name}")
    return path


def eligible(root, split):
    """Apply only explicitly reviewed failures. The sealed assignments are never rewritten."""
    files = {}
    affected = {}
    targets = {row[1] for row in read_json(root / "diagnostic.json")["records"]}
    targets.update(r["uid"] for r in read_json(root / "external/selection.json")["records"])
    for i in range(8):
        idx = str(i)
        path = root / "charge-audit" / (idx + ".json")
        audit = read_json(path)
        files[idx] = sha(path)
        if audit["code"] != "b0660b1523b1928db6886d10c70403d793e68653c3429d41c7461b0cc3f25b02":
            raise ValueError("Unknown historical charge auditor")
        counts = split["shards"][idx]
        train = sum(v for k, v in counts.items() if k.startswith("train/"))
        if (
            audit["shard"] != i
            or audit["split"] != SPLIT_ALL
            or audit["limit"] != 0.05
            or audit["train"] != train
            or audit["total"] != sum(counts.values())
            or not 0 <= audit["accepted_max"] <= 0.05
            or bool(audit["issues"]) != (i in ISSUES)
            or (i in ISSUES and files[idx] != ISSUES[i])
        ):
            raise ValueError(f"Unreviewed charge audit {i}")
        removed = 0
        for issue in audit["issues"]:
            if issue["uid"] in targets or not abs(issue["charge"] - issue["formal"]) > 0.05:
                raise ValueError("Unreviewed or ineligible holdout")
            if issue["train"]:
                if i == 0:
                    raise ValueError("Rebuild the original controls before proceeding")
                q = issue["formal"]
                key = "train/" + ("neutral" if q == 0 else "positive" if q > 0 else "negative")
                counts[key] -= 1
                split["totals"][key] -= 1
                split["train_count"] -= 1
                removed += 1
        if audit["retained"] != train - removed:
            raise ValueError(f"Incorrect eligibility counts for {i}")
        if removed:
            affected[idx] = files[idx]
            split["training_order"][idx] = audit["order"]
        elif i and audit["order"] != split["training_order"][idx]:
            raise ValueError(f"Reordered nominations {i}")
    if split["train_count"] != COUNT:
        raise ValueError("Incorrect final sample size")
    split.update(audits=files, filtered=affected)
    return split


def inputs(root):
    """Read the published 2,438,720-molecule experiment for historical analyses."""
    split = read_json(verified(root, "split-all.json", SPLIT_ALL))
    verified(root, "external/selection.json", split["qm_selection"])
    panel = read_json(verified(root, "external/panel.json", PANEL_ALL))
    verified(root, "external/points.npz", panel["points_sha256"])
    verified(root, "diagnostic.json", split["diagnostic"])
    verified(root, "runs/b5x/model.pt", B5X)
    if (
        split["scaffolds_intersection"]
        or split["qm_overlap"]
        or split["train_count"] != NOMINATED
        or panel["selection"] != split["qm_selection"]
        or len({r["group"] for r in panel["records"]}) != 192
    ):
        raise ValueError("Invalid split")
    return eligible(root, split)


def external_records(root, split):
    """Expose only independently held out QM molecules to new evaluations."""
    import scaffold_registry as registry
    from native_split import EXTERNAL

    verified(root, "external/selection.json", split["qm_selection"])
    panel = read_json(verified(root, "external/panel.json", PANEL_ALL))
    verified(root, "external/points.npz", panel["points_sha256"])
    clean = set(split["qm_eligible"])
    mixed = set(split["qm_quarantined"])
    if (
        len(clean) != EXTERNAL
        or len(mixed) != 192 - EXTERNAL
        or clean & mixed
        or panel["selection"] != split["qm_selection"]
        or {r["uid"] for r in panel["records"]} != clean | mixed
        or len(panel["records"]) != 192
    ):
        raise ValueError("Wrong external membership")
    records = []
    scaffolds = set()
    for row in panel["records"]:
        group = registry.eligible(row["group"], registry.HELD)
        if (group is not None) != (row["uid"] in clean):
            raise ValueError("Unverified independent QM scaffold")
        if group is not None:
            scaffolds.add(group)
            records.append(row)
    if len(scaffolds) != EXTERNAL:
        raise ValueError("Duplicate independent QM scaffold")
    return records


def native_inputs(root):
    """Check the full audit before removing its single reviewed training exception."""
    import audit_charges as audit
    import native_split as native
    from census_all import inventory
    from train import training_inputs

    training_inputs(root)
    split = audit.split_book(root)
    verified(root, "diagnostic.json", split["diagnostic"])
    external_records(root, split)
    if (
        split["scaffolds_intersection"]
        or split["qm_overlap"]
        or split["train_count"] != native.NOMINATED
        or split["unique_uuids"] != native.TOTAL
    ):
        raise ValueError("Incorrect nominations or a shared scaffold")
    files = {}
    filtered = {}
    for i, spec in enumerate(inventory(root)):
        key = str(i)
        path = root / "charge-audit" / (key + ".json")
        info = audit.validate(read_json(path), i, split, spec)
        files[key] = sha(path)
        for issue in info["issues"]:
            if not issue["train"] or issue["uid"] in split["qm_eligible"]:
                raise ValueError("Invalid training exception")
            field = "train/" + native.sign(issue["formal"])
            split["totals"][field] -= 1
            split["shards"][key][field] -= 1
            split["train_count"] -= 1
            filtered[key] = files[key]
        split["training_order"][key] = info["order"]
    if split["train_count"] != native.COUNT:
        raise ValueError("Invalid number of accepted labels")
    split.update(audits=files, filtered=filtered)
    return split


def partition(root, i, split, digest):
    from prepare_all import BLOCK, code

    key = str(i)
    folder = root / "partitions" / key
    book = read_json(verified(folder, "manifest.json", digest))
    counts = {k: split["shards"][key]["train/" + k] for k in ("neutral", "positive", "negative")}
    audit = read_json(verified(root, f"charge-audit/{i}.json", split["audits"][key]))
    expected = [f"train-{j:04d}.pt" for j in range((book["count"] + BLOCK - 1) // BLOCK)]
    if (
        book["shard"] != i
        or book["version"] != VERSION
        or book["counts"] != counts
        or book["count"] != sum(counts.values())
        or book["count"] != audit["retained"]
        or book["atoms"] != audit["atoms"]
        or book["edges"] != audit["edges"]
        or book["registry"] != split["registry"]
        or book["audit"] != split["audits"][key]
        or book["order"] != split["training_order"][key]
        or book["code"] != code()
        or list(book["blocks"]) != expected
    ):
        raise ValueError(f"MolPy partition mismatch {i}")
    return folder, book, split["training_order"][key]


def restore(batch):
    for k in DISCRETE:
        batch[k] = batch[k].double()
    return batch


class AllData(Expanded):
    """Keep old indices and a single terminal sentinel per field. No GPU concatenation."""

    def __init__(self, root, device, manifest):
        from audit_charges import NATIVE_SPLIT_ALL
        from native_split import COUNT as registered_count

        split = native_inputs(root)
        if (
            manifest["split"] != NATIVE_SPLIT_ALL
            or manifest["panel"] != PANEL_ALL
            or manifest["audits"] != split["audits"]
            or manifest["parent"] != EXTRA
            or manifest["count"] != registered_count
            or manifest["filtered"] != split["filtered"]
        ):
            raise ValueError("Missing MolPy scale data registration")
        parts = [partition(root, i, split, manifest["parts"][str(i)]) for i in range(1, 8)]
        super().__init__(root, "cpu")
        parent = hashlib.sha256()
        for i in self.train:
            parent.update((self.text["uid"][i] + "\n").encode())
        if parent.hexdigest() != split["training_order"]["0"]:
            raise ValueError("Incorrect order in shard zero")
        self.append(parts, device)
        if (
            len(self.train) != registered_count
            or len(self.held) != HELD_COUNT
            or np.intersect1d(self.train, self.held).size
            or len(set(self.text["uid"])) != self.sentinel
        ):
            raise ValueError("Training split mismatch")

    def append(self, parts, device):
        self.device = torch.device(device)
        counts = {k: sum(b[k] for _, b, _ in parts) for k in ("atoms", "edges", "count")}
        cursor = {}

        def kind(key):
            return "atoms" if key in self.keys else "edges" if key in EDGE_KEYS else "count"

        for k in self.data:
            old = self.data[k]
            rows = len(old) + counts[kind(k)]
            if k in UNUSED:
                self.data[k] = old[-1:].to(self.device).expand(rows, *old.shape[1:])
                continue
            dtype = torch.float16 if k in DISCRETE else old.dtype
            target = torch.empty((rows, *old.shape[1:]), dtype=dtype, device=self.device)
            target[-1].copy_(old[-1])
            cursor[k] = len(old) - 1
            for j in range(0, len(old) - 1, 262144):
                values = old[j : min(j + 262144, len(old) - 1)]
                if k in DISCRETE:
                    reduced = values.half()
                    if not torch.equal(reduced.double(), values):
                        raise ValueError(f"Lossy parent feature {k}")
                    values = reduced
                target[j : j + len(values)].copy_(values)
            self.data[k] = target
        sizes = [self.sizes]
        expected = torch.tensor([self.prior.get(str(z), {}).get("slots", 0) for z in range(54)])
        for folder, book, order in parts:
            digest = hashlib.sha256()
            totals = dict.fromkeys(counts, 0)
            for name, fingerprint in book["blocks"].items():
                path = verified(folder, name, fingerprint)
                block = torch.load(path, map_location="cpu", weights_only=True)
                uids = block.pop("uid")
                digest.update(("\n".join(uids) + "\n").encode())
                if set(block) != set(cursor) or not torch.equal(
                    block["shell_count"], expected[block["z"]]
                ):
                    raise ValueError(f"Invalid schema or shell counts {path}")
                self.text["uid"].extend(uids)
                size = np.column_stack([block["n"].numpy(), block["e"].numpy()])
                sizes.append(size)
                atoms, edges = map(int, size.sum(0))
                lengths = dict(count=len(uids), atoms=atoms, edges=edges)
                for k, amount in lengths.items():
                    totals[k] += amount
                for k, obj in block.items():
                    target = self.data[k]
                    num = lengths[kind(k)]
                    if obj.dtype != target.dtype or obj.shape != (num, *target.shape[1:]):
                        raise ValueError(f"Incompatible field {k} in {path}")
                    start = cursor[k]
                    target[start : start + num].copy_(obj)
                    cursor[k] += num
            if any(book[k] != v for k, v in totals.items()) or digest.hexdigest() != order:
                raise ValueError(f"Wrong row count or UUID order {folder}")
            print("joined", book["shard"], totals, flush=True)
        if any(self.data[k].shape[0] != v + 1 for k, v in cursor.items()):
            raise ValueError("Missing data")
        self.sizes = np.concatenate(sizes)
        self.train = np.concatenate([self.train, np.arange(self.sentinel, len(self.sizes))])
        self.sentinel = len(self.sizes)
        self.start = {k: offsets(self.data[k]) for k in ("n", "e")}
        if len(self.text["uid"]) != self.sentinel:
            raise ValueError("Missing UUIDs")

    def batch(self, ids, cap):
        return restore(super().batch(ids, cap))

    def sample(self, i):
        return restore(super().sample(i))
