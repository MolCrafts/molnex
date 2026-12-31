"""Data and preflight contract for B8-M response training on the fixed 14 split.

The A100 payload never needs graphs, test tensors, a chemistry toolkit or R1 weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from response_core import CAP, EPOCHS, HIDDEN, R1_ARM, SITES, Data
from response_fit import key, record_plan
from response_gate import MANIFEST, R1, R1_SOURCE, SIZES
from tensor_source import digest, load

SPEC = "236b3eefef686a56b58c190eabc1e1e898f4fc41e1c68687a0390c59b2a2e1fe"
GRAPHS = "a528febff09f51a28ec08193f2252c889c01e98476d8862e03172aca83b03cd3"
TABLE = "8528b443e8edaa83649b9d63231f03b8376028ea4b79d74a1887ccec05d21dee"


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def sources():
    return {k: digest(Path(__file__).with_name(k)) for k in R1_SOURCE}


def validate_cache(raw, book):
    counts = {k: SIZES[k] for k in ("train", "validation")}
    total = sum(counts.values())
    m = raw["mask"]
    require(
        raw["parent"] == R1
        and len(raw["uid"]) == len(set(raw["uid"])) == len(raw["part"]) == total
        and all(raw["part"].count(k) == n for k, n in counts.items())
        and m.shape == (total, 32)
        and m.dtype == torch.bool,
        "Misordered or unregistered data split",
    )
    dims = dict(mask=(), element=(), avg=(32,), context=(HIDDEN[R1_ARM],), xyz=(3,), node=(24,))
    require(set(raw) == set(dims) | {"part", "uid", "parent", "target"}, "Unexpected data field")
    for k, d in dims.items():
        a = raw[k]
        dtype = {"mask": torch.bool, "element": torch.int64}.get(k, torch.double)
        require(
            a.shape == (total, 32, *d) and a.dtype == dtype and torch.isfinite(a).all(),
            "Malformed " + k,
        )
        if k not in ("mask", "element"):
            require(torch.count_nonzero(a[~m]) == 0, "Unmasked data")
    lengths = m.sum(1)
    require(
        int(lengths.min()) == 5
        and int(lengths.max()) == 23
        and torch.equal(m, torch.arange(32)[None, :] < lengths[:, None]),
        "Unexpected atom padding",
    )
    avg = raw["avg"]
    element = raw["element"]
    cols = torch.tensor([0, 2, 3, 4, 8, 9])
    e = element[m]
    require(
        int(e.min()) == 0
        and int(e.max()) == 5
        and torch.equal(raw["node"][m][:, :12].argmax(1), cols[e])
        and torch.equal(avg, avg.transpose(1, 2))
        and (avg.sum(-1) - m.double()).abs().max() < 1e-12
        and (avg @ avg - avg).abs().max() < 1e-12
        and not torch.count_nonzero(avg.masked_select(element[:, :, None] != element[:, None, :])),
        "Invalid site orbits",
    )
    tr = torch.tensor([p == "train" for p in raw["part"]])
    hist = torch.bincount(element[tr][m[tr]]).tolist()
    require(
        hist == [book["train"][str(z)] for z in SITES]
        and sum(hist) == 64014
        and int(m[~tr].sum()) == 7568,
        "Training site census",
    )
    target = raw["target"]
    require(
        target.shape == (total, 3, 3)
        and target.dtype == torch.double
        and torch.isfinite(target).all()
        and torch.allclose(target, target.transpose(1, 2), atol=1e-12, rtol=0.0),
        "Bad molecular tensor",
    )
    mineig = float(torch.linalg.eigvalsh(target).min())
    require(mineig > 0, "Target not positive definite")
    return dict(
        training_atoms=hist,
        counts=counts,
        target_eigenvalue_min=mineig,
        sizes=np.bincount(lengths[tr].numpy()).tolist(),
        rows=key(raw["uid"]),
    )


def dataset(root, device, stamp):
    data = root / "cache/features.pt"
    book = load(root / "evidence/features.json", stamp)
    require(
        book["inputs"] == MANIFEST
        and book["spec"] == digest(root / "evidence/spec.md") == SPEC
        and book["graphs"] == GRAPHS
        and book["table"] == TABLE
        and book["program"] == sources()["encode.py"]
        and book["graph_count"] == 4726
        and book["features"] == digest(data)
        and book["audit"]["individual"] < 1e-10
        and book["audit"]["batches"] == 50
        and book["plan"]["base"] == R1
        and book["plan"]["elements"] == list(SITES)
        and book["plan"]["settings"]
        == dict(penetration=True, polarization=True, permanent_rank=2, short_range="off")
        and book["sets"]["test"]["fit_overlap"] == book["sets"]["test"]["pretrained"] == 0,
        "Changed graph or tensor source",
    )
    raw = torch.load(data, map_location="cpu", weights_only=True)
    audit = validate_cache(raw, book)
    d = Data(raw, device, {"train", "validation"})
    order = [record_plan(d, i)[1] for i in range(EPOCHS)]
    require(len(set(order)) == EPOCHS, "Repeated epoch")
    audit.update(spec=SPEC, features=stamp, order_hash=key(order), manifest=MANIFEST, base=R1)
    return d, audit


def readiness(root, receipt, stamp):
    audit = load(root / "evidence/readiness.json", receipt)
    require(
        audit["spec"] == SPEC
        and audit["features"] == stamp
        and audit["code"] == sources()
        and audit["capacity"] == CAP
        and audit["arm"] == R1_ARM
        and audit["decision"] == "GO_CALIBRATION"
        and audit["compiler"] == dict(graphs=1, breaks=0)
        and 0 < audit["synthetic"]["fraction"] < 0.05
        and max(audit["synthetic"]["last"]) < 1e-5
        and 0 < audit["real"]["fraction"] < 0.98
        and audit["initial"]["count"] == 491
        and set(audit["parity"]) == {"5", "9", "13", "15", "19", "23"},
        "Missing CPU checks",
    )
    return audit
