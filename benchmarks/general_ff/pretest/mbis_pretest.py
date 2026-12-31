"""CPU-only B8-M pretest on ten registered MolPy training graphs.

Run with the matching MolPy runtime first on PYTHONPATH:
python -B benchmarks/general_ff/pretest/mbis_pretest.py --runtime /path/to/corpora/runtime \
    --output /path/to/mbis.json

Exercise the production model, objective, batch packing and AdamW checkpoint
methods. Never launch a training job, evaluate a holdout or issue a GPU signoff.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import multiprocessing
import os
import sys
import time
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

# The historical training modules use top-level imports from these directories.
SOURCE = Path(__file__).resolve().parents[1]
if __name__ in ("__main__", "__mp_main__"):
    sys.path[:0] = [str(SOURCE), str(SOURCE / "scaling"), str(SOURCE / "routed")]

import molpy as mp
import native_split
import numpy as np
import torch
from large_data import AllData

import chemistry
import scaffold_audit as audit
import scaffold_registry as registry
from density_batches import epoch
from extend_density import density_block
from medium import fit, verify
from medium.objective import METRICS
from packed import caps, offsets, sha
from production.freeze import order_hash
from production.geometry import mask_geometry, uid_hash
from production.optimize import window_plan
from production.verify_contract import STRUCTURE, signature
from reference import ELEMENTS
from train import SEED
from verify_permanent import rotate_check

R1 = "general-ff-22-20261213T0845Z"
STUDY = "general-ff-157-20261216T1840Z"
VERSION = "molpy-20261217-r2"
ROWS = (0, 1, 13, 16, 20, 27, 37, 40, 58, 59)
UIDS = "211cf08157e994eb3e6f5b9723621b8ddaa92fdf97952e81bf23ac43d18f671c"
TENSORS = "9c9c5ecd13956bed6bcb4127855ae0e9f7a598c1bb8648dc0ad92fe1e1e6e6e7"
CAP = 192  # Six whole molecules followed by four in the seeded permutation.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(runtime, index):
    """Finish all identity and training-role checks before opening any HDF5 group."""
    rows = []
    groups = set()
    prefix = native_split.prefix(runtime / R1 / "split.tsv")
    with index.open() as f:
        for i, (entry, item) in enumerate(zip(csv.DictReader(f), prefix, strict=False)):
            if i not in ROWS:
                continue
            uid, group, role, charge, atoms, _ = item
            smiles = entry["mapped_isomeric_smiles"]
            mol = chemistry.mapped_mol(smiles)
            require(
                entry["uuid"] == uid
                and entry["h5_file"] == "mbis_0.h5"
                and role == registry.partition(group, set(), set()) == "train"
                and group not in groups
                and group == chemistry.group_key(mol)
                and charge == chemistry.net_charge(mol)
                and atoms == mol.n_atoms,
                f"Unexpected MBIS training identity at row {i}",
            )
            groups.add(group)
            rows.append((uid, smiles, group, charge, atoms, mol.n_bonds))
            if i == ROWS[-1]:
                break
    require(len(rows) == 10 and uid_hash([r[0] for r in rows]) == UIDS, "Changed fit roster")
    return rows


class TenGraphs(AllData):
    """Adapt one training block to the unmodified resident batch and sample methods."""

    def __init__(self, tensors):
        self.device = torch.device("cpu")
        self.sizes = np.column_stack([tensors[k].numpy() for k in ("n", "e")])
        self.sentinel = len(self.sizes)
        self.train = np.arange(self.sentinel)
        self.held = np.empty(0, dtype=np.int64)
        self.gram = None
        self.keys = tuple(
            k for k in tensors if k not in ("pairs", "edge", "net", "n", "e", "probes")
        )
        self.data = {}
        for k, x in tensors.items():
            if k in ("node", "edge"):
                require(torch.equal(x, x.half().double()), "Lossy discrete feature")
                x = x.half()
            fill = int(k in ("degree", "count", "width", "shell_count"))
            self.data[k] = torch.cat((x, torch.full_like(x[:1], fill)))
        # The common batch loader gathers and discards these older point-charge fields.
        for k, dims in (("const", ()), ("dipole", (3,))):
            self.data[k] = torch.zeros((self.sentinel + 1, *dims), dtype=torch.double)
        self.start = {k: offsets(self.data[k]) for k in ("n", "e")}


def inputs(runtime):
    os.environ["MOLNEX_SCAFFOLD_INDEX"] = str(
        runtime / STUDY / "resources" / VERSION / registry.NAME
    )
    source = runtime / R1 / "source"
    spec = audit.book(source / "inventory.json", audit.INVENTORY)["shards"][0]
    index = runtime / "census/official-indexes/MBIS/mbis_0.h5.csv"
    rows = records(runtime, audit.checked(index, spec["index_sha256"]))
    h5 = source / "mbis-0" / spec["hdf5"]
    require(h5.stat().st_size == spec["hdf5_bytes"], "Unexpected MBIS source size")
    # Hash only the ten converted records. Do not scan the other HDF5 groups.
    tensors, errors = density_block(h5, rows)
    require(uid_hash(tensors.pop("uid")) == UIDS, "Changed block order")
    digest = hashlib.sha256()
    for key in sorted(tensors):
        a = tensors[key].numpy()
        digest.update(f"{key}:{a.dtype.str}:{a.shape}".encode())
        digest.update(a.tobytes())
    require(digest.hexdigest() == TENSORS, "Changed MolPy training tensors")
    data = TenGraphs(tensors)
    flagged, bounds = mask_geometry(data.sizes, tensors["x"], tensors["pairs"])
    elements = sorted(tensors["z"].unique().tolist())
    charge = tensors["net"]
    require(
        not flagged.any()
        and elements == list(ELEMENTS)
        and set(charge.sign().tolist()) == {-1, 0, 1},
        "Invalid bond lengths, element coverage or charge classes",
    )
    return data, dict(
        shard=0,
        zero_based_rows=ROWS,
        molecules=data.sentinel,
        distinct_training_scaffolds=len({r[2] for r in rows}),
        atoms=len(tensors["z"]),
        bonds=len(tensors["pairs"]),
        elements=elements,
        charges=charge.tolist(),
        bond_bounds_angstrom=[float(bounds.min()), float(bounds.max())],
        label_charge_max_error_e=float(errors[0]),
        uid_sha256=UIDS,
        tensors_sha256=TENSORS,
        registry_sha256=registry.INDEX,
    )


def create(runtime, folder):
    torch.set_num_threads(1)
    data, source = inputs(runtime)
    slots, lengths, _, _ = epoch(data, 0, CAP)
    require(lengths.tolist() == [6, 4], "Expected exactly two training batches")
    cfg = dict(
        purpose="cpu-pretest",
        seed=SEED,
        batch=dict(atom_cap=CAP),
        order=[order_hash(slots, lengths)],
        steps_by_epoch=[2],
        source=source,
        parents=fit.FROZEN,
    )
    run = fit.Run(data, fit.priors(runtime / R1), cfg, folder, samples=None)
    arch = json.loads((SOURCE / "production/architecture.json").read_bytes())
    layout = {
        name: [list(t.shape), str(t.dtype), t.requires_grad]
        for name, t in run.model.state_dict(keep_vars=True).items()
    }
    require(
        signature(arch) == STRUCTURE
        and layout == arch["state"]
        and run.saved == arch["static"]
        and sum(p.numel() for p in run.model.parameters()) == arch["parameters"]
        and sum(p.numel() for p in run.model.trainable()) == arch["trainable"],
        "Changed architecture or frozen parents",
    )
    return run


@torch.no_grad()
def measure(run):
    data = run.data
    stats, _ = fit.evaluate(run.model, data, run.weights, data.train, capacity=512)
    return dict(
        loss=stats["mean_batch_objective"],
        metrics=dict(zip(METRICS, stats["val"], strict=True)),
        max_charge_error_e=stats["drift"],
        min_valence=stats["min_valence"],
    )


def parity(run):
    data, model = run.data, run.model
    batch = data.batch(data.indices(data.train, 16), caps(data.sizes.sum(0)))
    samples = [(data.sample(i), data.data["probes"][i]) for i in data.train]
    errors = verify.compare_samples(deepcopy(model), model, batch, samples, run.weights)
    groups = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            require(p.grad is not None and 0 < p.grad.norm().item() < float("inf"), name)
            if ".element." in name:
                groups.extend(p.grad.flatten(1).norm(dim=1).tolist())
        else:
            require(p.grad is None, f"Gradient on frozen parameter {name}")
    require(len(groups) == 16 * len(ELEMENTS) and min(groups) > 0, "Missing element gradient")
    run.opt.zero_grad(set_to_none=True)
    errors["geometry_label_leakage"] = verify.isolate(model, batch)
    with torch.no_grad():
        errors["rotation_permutation"] = max(
            max(rotate_check(verify.Physical(model), g).values()) for g, _ in samples
        )
    return dict(
        max_abs_errors=errors,
        trainable_tensors=len(model.trainable()),
        element_matrix_gradients=len(groups),
        min_element_gradient_norm=min(groups),
    )


def update(run):
    """Step only the fixed CPU batch, without entering the CUDA epoch driver."""
    i = run.step
    slots, lengths, _, cap = window_plan(run.data, run.cfg["order"], 0, CAP, run.seen, i)
    n = int(lengths[i])
    batch = run.data.batch(torch.from_numpy(slots[i]), cap)
    loss, terms, norm = fit.update(run.model, batch, run.weights, run.opt)
    require(torch.isfinite(terms).all() and torch.isfinite(loss) and norm > 0, "Invalid step")
    if not i:
        # Use the first training batch for the checkpoint log. There is no monitor set.
        run.history.append(dict(step=0, score=float(loss), val=terms[:n].mean(0).tolist()))
    run.sched.step()
    run.grad[i] = norm
    run.partial += terms[:n].sum(0)
    run.seen += n
    run.step += 1
    require(fit.frozen_signature(run.model) == run.saved, "Frozen parents changed")
    return dict(step=run.step, molecules=n, pre_update_loss=float(loss), grad_norm=float(norm))


def save_first(runtime, folder):
    run = create(runtime, folder)
    run.start = time.perf_counter()
    update(run)
    run.checkpoint()


def identical(left, right):
    require(len(left.opt.state) == len(left.model.trainable()), "Incomplete AdamW slots")
    for key in ("seen", "step", "partial", "grad", "history"):
        torch.testing.assert_close(getattr(left, key), getattr(right, key), rtol=0, atol=0)
    for key in ("model", "opt", "sched"):
        a, b = getattr(left, key), getattr(right, key)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)


def corpus_inventory(root, verification, first, geometry):
    """Read authenticated metadata and check file presence without loading any cache."""
    from medium import cache

    stage = root / "resident"
    receipt = audit.book(stage / "verified.json", verification)
    manifest = audit.book(stage / "manifest.json", receipt["manifest"])
    seal = manifest["training"]
    training = audit.book(root / "training.json", seal)
    count, monitor, _ = cache.split_shape(seal)
    if geometry is None:
        geometry = audit.book(stage / "geometry.json", manifest["geometry"])
        require(
            receipt["geometry"] == manifest["geometry"]
            and receipt["geometry_train_count"] == geometry["train_count"],
            "Changed geometry receipt",
        )
    require(
        seal == receipt["training"] == geometry["training"]
        and count == training["count"] == geometry["train_count"] + len(geometry["excluded"])
        and monitor == geometry["held_count"],
        "Conflicting population counts",
    )
    # The historical training.json links to the original producer of shards 1–7.
    producer = (root / "training.json").resolve().parent
    blocks = [
        (root / name, pin) for name, pin in zip(("cache", "density", "extra"), first, strict=True)
    ]
    blocks.extend((producer / "partitions" / i, pin) for i, pin in training["parts"].items())
    files = [
        directory / name
        for directory, pin in blocks
        for name in audit.book(directory / "manifest.json", pin)["blocks"]
    ]
    fields = manifest["fields"]
    return dict(
        training_sha256=seal,
        resident_sha256=receipt["manifest"],
        registered_extension_sha256=training.get("extension"),
        train_before_geometry=count,
        excluded_geometry=len(geometry["excluded"]),
        train_after_geometry=geometry["train_count"],
        monitor=monitor,
        active_atoms_bonds=geometry["atoms_bonds"],
        cached_blocks_expected=len(files),
        cached_blocks_present=sum(p.is_file() for p in files),
        resident_fields_expected=len(fields),
        resident_fields_present=sum((stage / f"{key}.bin").is_file() for key in fields),
        resident_bytes=sum(v["bytes"] for v in fields.values()),
        resident_producer_matches=sha(cache.__file__) == manifest["creator"],
        first_eight_epoch_steps_before_geometry_cap_16384=receipt["epochs"]["16384"],
    )


def production_readiness(runtime):
    """Check historical evidence and current launch prerequisites without running a job."""
    import train_scale

    from medium import train_medium
    from packed import NATIVE_CACHE
    from permanent import NATIVE_DENSITY
    from production import control, verify_contract
    from train_expanded import EXTRA

    old = runtime / R1
    new = runtime / STUDY / "records" / VERSION / "training"
    base, plan = control.read_plan(old)
    contract = verify_contract.verify(old)
    historical = corpus_inventory(
        old, base["verification"], (base["data"], base["density"], base["extra"]), plan
    )
    current = corpus_inventory(
        new,
        "44352575284664af741a61ad55df71366e43ac3ac9bbc15e29694cd973c28450",
        (NATIVE_CACHE, NATIVE_DENSITY, EXTRA),
        None,
    )
    # Never call the full loader on matching data. Exercise only its initial seal refusal.
    rejected = None
    seal = (old / "training.sha256").read_text().split()
    require(seal == [base["training"], "training.json"], "Wrong historical seal")
    if seal[0] != train_scale.TRAINING:
        try:
            train_scale.settings(old, torch.device("cpu"))
        except ValueError as exc:
            if str(exc) != "Unregistered training seal":
                raise
            rejected = str(exc)
        else:
            raise ValueError("Unexpected acceptance of a different training seal")
    cfg = json.loads((old / "calibration/b8mr1/config.json").read_bytes())
    changed = [
        k for k, h in cfg["code"].items() if not (SOURCE / k).is_file() or sha(SOURCE / k) != h
    ]
    device_count = torch.cuda.device_count()
    device = torch.cuda.get_device_properties(0) if device_count == 1 else None
    hardware_match = (
        device is not None
        and device.name == base["accelerator"]
        and device.total_memory >= 78 * 2**30
        and (device.major, device.minor) == (8, 0)
    )
    compatible = current["training_sha256"] == train_scale.TRAINING == train_medium.TRAINING
    runtime_match = current["registered_extension_sha256"] == sha(mp._core.__file__)
    blockers = {
        "training_seal_conflict": not compatible,
        "historical_sources_changed": bool(changed),
        "different_molpy_extension": not runtime_match,
        "missing_cached_blocks": current["cached_blocks_present"]
        != current["cached_blocks_expected"],
        "missing_resident_fields": current["resident_fields_present"]
        != current["resident_fields_expected"],
        "hardware_mismatch": not hardware_match,
    }
    return dict(
        status="blocked" if any(blockers.values()) else "needs calibration",
        blockers=[k for k, v in blockers.items() if v],
        historical_plan_sha256=control.PLAN,
        historical_contract_verified=True,
        historical_epochs=contract["epochs"],
        historical_steps=contract["steps"],
        signed_files=contract["files"],
        changed_source_files=changed,
        historical_settings_rejection=rejected,
        scale_required_seal=train_scale.TRAINING,
        medium_required_seal=train_medium.TRAINING,
        new_seal_accepted_by_both=compatible,
        historical=historical,
        molpy=current,
        registered_extension_matches_runtime=runtime_match,
        checkpoint_present=(old / "runs/b8mr1/last.pt").is_file(),
        smoke_checkpoint_present=(old / "calibration/b8mr1/smoke/last.pt").is_file(),
        terminal_model_present=(old / "runs/b8mr1/model.pt").is_file(),
        hardware=dict(
            required=f"1 x {base['accelerator']}, SM 8.0, >=78 GiB",
            cuda_build=torch.version.cuda,
            visible_cuda_devices=device_count,
            matches=hardware_match,
        ),
    )


def pretest(runtime, folder):
    started = time.perf_counter()
    worker = multiprocessing.get_context("spawn").Process(target=save_first, args=(runtime, folder))
    worker.start()
    try:
        worker.join()
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
    require(worker.exitcode == 0, "Independent checkpoint writer failed")

    direct = create(runtime, folder)
    checks = parity(direct)
    before = measure(direct)
    first = update(direct)
    resumed = fit.Run(direct.data, fit.priors(runtime / R1), direct.cfg, folder, samples=None)
    # The production logger calls this "epoch validation". We only measured training data.
    with redirect_stdout(io.StringIO()):
        resumed.restore()
    identical(direct, resumed)
    second = update(direct)
    require(update(resumed) == second, "Different second step")
    identical(direct, resumed)
    for a, b in zip(direct.model.trainable(), resumed.model.trainable(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    after = measure(direct)
    require(after == measure(resumed) and direct.seen == 10, "Incomplete or changed replay")
    return dict(
        schema="general-ff.mbis-pretest.v1",
        scope="CPU FP64 B8-M joint initialization from frozen B5-all and B7-S",
        excluded=[
            "holdout labels",
            "CUDA, fused AdamW and GPU sizing",
            "full training",
            "R1 signoff",
        ],
        device="cpu",
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        molpy=mp.__version__,
        extension_sha256=sha(mp._core.__file__),
        source=direct.cfg["source"],
        parameters=sum(p.numel() for p in direct.model.parameters()),
        trainable=sum(p.numel() for p in direct.model.trainable()),
        frozen_sha256=direct.saved,
        parents=fit.FROZEN,
        comparisons=checks,
        training_batch_steps=[first, second],
        same_ten_before=before,
        same_ten_after=after,
        restart=dict(
            checkpoint_step=1,
            final_step=2,
            independent_process=True,
            equal_model_optimizer_schedule_accumulators=True,
            equal_final_gradients=True,
            optimizer_slots=len(direct.opt.state),
            temporary_checkpoint_bytes=resumed.last.stat().st_size,
        ),
        elapsed_seconds=time.perf_counter() - started,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent, prefix=".mbis-") as temporary:
        folder = Path(temporary)
        os.environ["TMPDIR"] = str(folder)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(folder / "torch")
        runtime = args.runtime.resolve(strict=True)
        readiness = production_readiness(runtime)
        report = pretest(runtime, folder)
        report["production_readiness"] = readiness
        path = folder / "result.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.link(path, args.output)
    print(f"B8-M CPU pretest passed. Production {readiness['status']}. Evidence in {args.output}")


if __name__ == "__main__":
    main()
