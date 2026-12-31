"""Immutable data and preflight contract for optional static site responses."""

from __future__ import annotations

import platform
from pathlib import Path

import numpy as np
import torch

from response_core import (
    ARMS,
    CAP,
    CAPS,
    CLIP,
    EPOCHS,
    HIDDEN,
    HIGH,
    LOW,
    PRIOR,
    R1_ARM,
    RATES,
    SEED,
    SITES,
    THOLE,
    TOL,
    WIDTH,
    Data,
)
from response_fit import PER_EPOCH, PROBE_EPOCHS, STEPS, key, record_plan
from tensor_source import REGISTER, digest, load

MANIFEST = "d3864c6203621fb72c651a0aadf3b4dc932e7f3a39bb72b68a5d5d0267b3c18d"
PARENT = "dfb7eb9dba28ca47025874c2dea3e5cb7c5c18752d48ddbaafa2f462bd1e2659"
TENSOR_AUDIT = "cfd8ff6a48235097f34810653e785fee8970ec3449c8890d5a3522fd3fcfed09"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
SOURCE = (
    "response_core.py",
    "response_fit.py",
    "response_gate.py",
    "response_checks.py",
    "response_run.py",
    "tensor_source.py",
    "site_data.py",
)
R1_SOURCE = (*SOURCE, "r1_gate.py", "r1_train.py", "encode.py")
EVIDENCE = (
    "config.json",
    "checks.json",
    "performance.json",
    "resume_point.json",
    "smoke/metrics.json",
    "smoke/complete.json",
    "smoke/last.pt",
)
SIZES = {"train": 4235, "validation": 491, "test": 2460}


def verified(root, arm=None):
    manifest = load(root / "cache/manifest.json", MANIFEST)
    audit = load(root / "analysis/tensor_audit.json", TENSOR_AUDIT)
    graphs = load(root / "analysis/graphs.json", manifest["graphs"])
    base = Path(__file__).parent
    if (
        manifest["parent"] != PARENT
        or graphs["parent"] != PARENT
        or graphs["code"] != digest(base / "site_data.py")
        or audit["code"] != digest(base / "tensor_source.py")
        or graphs["source"] != manifest["table"]
        or manifest["table"] != audit["table"]
        or audit["sources"] != REGISTER
        or audit["ccsd_matches"] != 7263
        or max(audit["max_difference_au_A"]) >= 1e-8
    ):
        raise ValueError("Mismatched physical data")
    for name, expected in [
        ("analysis/tensors.json", manifest["table"]),
        ("source/sources.json", REGISTER),
        ("cache/main.pt", manifest["main"]["sha"]),
        ("cache/extra.pt", manifest["extra"]["sha"]),
        ("parent.pt", PARENT),
    ]:
        if digest(root / name) != expected:
            raise ValueError("Stale training data " + name)
    seen = set()
    for name, size in SIZES.items():
        rows = [r for r in graphs["records"] if r["part"] == name]
        groups = {r["group"] for r in rows}
        if (
            len(rows) != size
            or seen & groups
            or any(r["method"] != "CCSD" for r in rows)
            or len(groups) != manifest["sets"][name]["scaffolds"]
            or (name == "test" and any(r["pretrained"] for r in rows))
        ):
            raise ValueError("Overlapping or incorrect held-out split")
        seen.update(groups)
    if arm is not None and arm not in ARMS:
        raise ValueError(arm)
    return manifest, graphs


def dataset(root, device):
    manifest, graphs = verified(root)
    raw = torch.load(root / "cache/main.pt", map_location="cpu", weights_only=True)
    rows = [r for r in graphs["records"] if r["part"] in SIZES]
    count = raw["mask"].long().sum(1)
    if (
        raw["parent"] != PARENT
        or raw["uid"] != [r["uid"] for r in rows]
        or raw["part"] != [r["part"] for r in rows]
        or count.tolist() != [r["atoms"] for r in rows]
        or raw["node"].shape != (7186, 32, 24)
        or raw["context"].shape != (7186, 32, 256)
        or not torch.equal(raw["mask"], torch.arange(32)[None, :] < count[:, None])
    ):
        raise ValueError("Misaligned or misordered cache")
    d = Data(raw, device, {"train", "validation"})
    m = d.data["mask"]
    e = d.data["element"][m]
    positions = d.data["node"][m]
    cols = torch.tensor([0, 2, 3, 4, 8, 9], device=device)
    target = d.data["target"]
    if (
        any(not torch.isfinite(t).all() for t in d.data.values())
        or (d.data["avg"].sum(-1) - m.double()).abs().max() > 1e-12
        or not torch.equal(positions[:, :12].argmax(1), cols[e])
        or (target - target.transpose(1, 2)).abs().max() > 1e-12
        or torch.linalg.eigvalsh(target).min() <= 0
    ):
        raise ValueError("Broken features, geometry or tensor")
    ids = d.ids("train")
    hist = torch.bincount(d.data["element"][ids][m[ids]]).tolist()
    if hist != [manifest["training_atoms"][str(z)] for z in SITES]:
        raise ValueError("Site census changed")
    keys = [record_plan(d, t)[1] for t in range(EPOCHS)]
    if len(set(keys)) != EPOCHS:
        raise ValueError("Non-shuffled training")
    return d, dict(
        partitions=manifest["sets"],
        training_atoms=hist,
        order_hash=key(keys),
        graphs=manifest["graphs"],
        manifest=MANIFEST,
        table=manifest["table"],
        register=REGISTER,
        excluded=len(graphs["excluded"]),
        tensor_audit=TENSOR_AUDIT,
        sizes=np.bincount(d.sizes[ids]).tolist(),
        target_eigenvalue_min=float(torch.linalg.eigvalsh(target).min()),
    )


def configure(d, audit, arm):
    if d.device.type != "cuda" or torch.cuda.device_count() != 1:
        raise ValueError("The registered experiment uses one GPU")
    props = torch.cuda.get_device_properties(0)
    if (
        "A100 80GB PCIe" not in props.name
        or arm not in (*ARMS, R1_ARM)
        or torch.get_num_threads() != 4
    ):
        raise ValueError("Wrong accelerator, arm or host settings")
    # Avoid dependence on the last bit of device-specific diagnostics when signing.
    census = {k: v for k, v in audit.items() if k != "target_eigenvalue_min"}
    return dict(
        experiment="qm7b-r1-response-v1" if arm == R1_ARM else "qm7b-response-v1",
        arm=arm,
        hardware=props.name,
        memory=props.total_memory,
        capability=list(torch.cuda.get_device_capability()),
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        dtype="float64",
        tf32=torch.backends.cuda.matmul.allow_tf32,
        parent=R1 if arm == R1_ARM else PARENT,
        data=census,
        code={
            name: digest(Path(__file__).with_name(name))
            for name in (R1_SOURCE if arm == R1_ARM else SOURCE)
        },
        epochs=EPOCHS,
        steps=STEPS,
        steps_per_epoch=PER_EPOCH,
        seed=SEED,
        capacity=CAP,
        candidates=list(CAPS),
        thole=THOLE,
        sites=list(SITES),
        initial=list(PRIOR),
        bounds=[LOW, HIGH],
        width=WIDTH,
        features=HIDDEN.get(arm, 0),
        opt="Adam",
        clip=CLIP,
        warmup=16,
        rates=list(RATES),
        lr_floor=0.1,
        tolerance=TOL,
        loss="50*(||dP||_F^2/3 + (tr(dP)/3)^2)/n^2",
        target="LR-CCSD/d-aug-cc-pVDZ A^3",
        smoke_epochs=2 * PROBE_EPOCHS,
    )


def evidence(cfg, folder):
    if (
        key(load(folder / "config.json")) != key(cfg)
        or cfg["arm"] not in (*ARMS, R1_ARM)
        or cfg["tf32"]
        or cfg["parent"] != (R1 if cfg["arm"] == R1_ARM else PARENT)
        or cfg["features"] != HIDDEN.get(cfg["arm"], 0)
    ):
        raise ValueError("Changed configuration")
    physics = load(folder / "checks.json")
    expected_sizes = {"5", "9", "13", "15", "19", "23"}
    if (
        physics["compile"] != {"graphs": 1, "breaks": 0}
        or set(physics["parity"]) != expected_sizes
        or physics["initial"]["count"] != 491
        or physics["audit"]["target_eigenvalue_min"] <= 0
    ):
        raise ValueError("Missing parity or graph audit")
    for item in physics["parity"].values():
        if (
            not all(0 <= x < TOL for x in item["errors"].values())
            or item["errors"]["residual"] >= 1e-9
            or not all(x > 0 for x in item["grad_norms"].values())
            or min(item["min_eig"], item["scaled_min_eig"]) <= 0
        ):
            raise ValueError("Failed parity")
    for name, limit in (("synthetic", 0.05), ("real", 0.98)):
        t = physics[name]
        if (
            len(set(t["ids"])) != 8
            or t["iterations"] != 256
            or t["worst_solver_status"]
            or not 0 < t["fraction"] < limit
            or not t["movement"] > 0
            or (name == "synthetic" and max(t["last"]) >= 1e-5)
        ):
            raise ValueError("Failed tiny-set learning")
    rates = load(folder / "performance.json")
    cases = {(c, level) for c in CAPS for level in ("small", "medium", "large", "epoch")}
    if len(rates) != len(cases) or {(r["cap"], r["bucket"]) for r in rates} != cases:
        raise ValueError("Incomplete accelerator grid")
    for row in rates:
        if (
            not 0 < row["peak"] < 0.85 * cfg["memory"]
            or not row["molecules_s"] > 0
            or row["solver_status"]
            or not row["max_grad"] > 0
            or row["assembly_ms"] <= 0
            or row["steps"] < 12
            or not 0 < row["fill"] <= 1
        ):
            raise ValueError("Calibration invalid")
    point = load(folder / "resume_point.json")
    final = load(folder / "smoke/complete.json")
    hist = load(folder / "smoke/metrics.json")
    recovered = final["recovered"]
    if (
        final["key"] != key(cfg)
        or point["key"] != key(cfg)
        or final["metrics"] != digest(folder / "smoke/metrics.json")
        or point["checkpoint"] != recovered["checkpoint"]
        or recovered["from_step"] != PER_EPOCH * PROBE_EPOCHS
        or final["step"] != PER_EPOCH * PROBE_EPOCHS * 2
        or len(hist) != 1 + PROBE_EPOCHS * 2
        or not hist[-1]["val"]["loss"] < hist[0]["val"]["loss"]
        or not final["last_train"] < final["first_train"]
    ):
        raise ValueError("Failed smoke or resume")
    return {name: digest(folder / name) for name in EVIDENCE}


def require_go(cfg, folder):
    stamp = load(folder / "signoff.json")
    review = load(folder / "review.json")
    if (
        stamp["decision"] != "GO"
        or stamp["key"] != key(cfg)
        or stamp["arm"] != cfg["arm"]
        or stamp["evidence"] != evidence(cfg, folder)
        or stamp["parent"] != cfg["parent"]
        or review["verdict"] != "GO"
        or review["signoff"] != digest(folder / "signoff.json")
        or review["key"] != key(cfg)
        or not review["rationale"].strip()
    ):
        raise ValueError("Unsigned or stale response preflight")
