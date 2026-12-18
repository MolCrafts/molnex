"""Time a single R140 training batch on the first 64 SPICE fit records.

Run from the checkout with python benchmarks/general_ff/engineering/training_bench.py
--kit /path/to/general-ff-delivery. Supply --data-root if the pinned
R140 census and SPICE file are outside the delivery's sibling directories.
All preprocessing and label access occur outside the timed loops. Compare
the legacy FP32 records separately from the public FP64 statistics. Train
private copies to verify restart and inspect five updates on the same batch.
Checkpoints are temporary. No model selection or validation data enter the run.
"""

from __future__ import annotations

import gc
import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.dont_write_bytecode = True
import harness

COUNT = 64
GRAM_BLOCK_SIZE = 4
# Concatenated coordinates, DFT energies and gradients in fit roster order,
# read in source units and converted to little-endian FP64 before hashing.
LABELS = "b0a1816d81d6164380ed55e5cc62cd28772d714402f57b2ad7e1acd5ed514dea"


def labels(source, rows):
    import h5py
    import molpy as mp
    import numpy as np

    from bonded_profiles import targets
    from conformers import pack
    from molzoo.general_ff.validation import require

    token = hashlib.sha256()
    data = []
    with h5py.File(source, "r") as db:
        for row in rows:
            g = db[row["uid"]]
            require(
                row["split"] == "fit"
                and g["smiles"].asstr()[0] == row["smiles"]
                and g["subset"].asstr()[0].startswith("SPICE PubChem "),
                "Unexpected fit record",
            )
            np.testing.assert_array_equal(g["atomic_numbers"][:], row["z"])
            m, n = row["frames"], len(row["z"])
            x = pack.field(g, "conformations", (m, n, 3), "bohr")
            e = pack.field(g, "dft_total_energy", (m,), "hartree")
            grad = pack.field(g, "dft_total_gradient", (m, n, 3), "hartree/bohr")
            for arr in (x, e, grad):
                token.update(arr.astype("<f8", copy=False).tobytes())
            data.append(
                (
                    mp.op.center_points(x)[0] * pack.BOHR,
                    targets.KCAL * (e - e.mean()),
                    (-targets.KCAL / pack.BOHR) * grad,
                )
            )
    require(token.hexdigest() == LABELS, "SPICE fit labels changed")
    return data


def prepare(models, rows, data):
    import numpy as np

    from bonded_profiles import statistics
    from molzoo.general_ff import chemistry, encoder, graph, training

    mols = [chemistry.prepare(row["smiles"])[1] for row in rows]
    elements = sorted({z for row in rows for z in row["z"]})
    features = [chemistry.features(mol) for mol in mols]
    states = encoder.encode(models.encoder(elements), mols, features=features)
    samples, graphs = [], []
    errors = {"upper": 0.0, "energy": 0.0}
    for mol, state, feat, row, xyz in zip(mols, states, features, rows, data, strict=True):
        np.testing.assert_array_equal(mol.atomic_numbers(), row["z"])
        g = graph.build(mol, state, models.pair_tables[0], node=feat["node"])
        graphs.append(g)
        s = training.sample(g, *xyz)
        upper, u, keep, _ = statistics.generate(g, *xyz, np.empty(xyz[0].size * (g.width + 1)))
        np.testing.assert_array_equal(keep, s.keep)
        h = upper[np.triu_indices(len(upper))]
        for name, old, new in (("upper", h, s.upper), ("energy", u, s.energy)):
            old = old.astype(np.float32)
            np.testing.assert_allclose(old, new, rtol=1e-6, atol=1e-6)
            errors[name] = max(errors[name], float(np.abs(old - new).max()))
        samples.append(s)
    return training.Records(samples), errors, graphs


def measure(before, after, args):
    import numpy as np

    timings = np.empty((2, args.repeats))
    methods = before, after
    for _ in range(args.warmup):
        for fn in methods:
            fn()
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for k in range(args.repeats):
            for j in (k % 2, 1 - k % 2):
                start = perf_counter_ns()
                methods[j]()
                timings[j, k] = (perf_counter_ns() - start) * 1e-6
    finally:
        if enabled:
            gc.enable()

    def summary(t):
        lo, mid, hi = np.percentile(t, [25, 50, 75]).tolist()
        return dict(
            p25_ms=lo, median_ms=mid, p75_ms=hi, graphs_s=COUNT * 1e3 / mid, samples_ms=t.tolist()
        )

    a, b = map(summary, timings)
    return dict(before=a, after=b, speedup=a["median_ms"] / b["median_ms"])


def step(loss, batch):
    loss.zero_grad(set_to_none=True)
    result = loss(batch.inputs, *batch.stats)
    result[0].backward()
    return result


def check(old, new, before, after):
    import torch

    sel, gram, energy = before.stats
    idx, groups, u = after.stats
    for a, b in zip((*before.inputs, sel, energy), (*after.inputs, idx, u), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    start = 0
    for block in groups:
        end = start + len(block)
        n = block.shape[-1]
        expected = gram[start:end]
        torch.testing.assert_close(expected[:, :n, :n], block, atol=0, rtol=0)
        if expected[:, n:].any() or expected[:, :, n:].any():
            raise ValueError("Trimmed a nonzero coefficient")
        start = end
    if start != len(gram):
        raise ValueError("Dropped a training sample")
    reference, values = step(old, before), step(new, after)
    errors = {}
    for name, a, b in zip(("loss", "force", "relative", "reg"), reference, values, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        errors[name] = float((a.detach() - b.detach()).abs().max())
    a, b = (
        torch.cat([p.grad.flatten() for p in loss.parameters()]).double() for loss in (old, new)
    )
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    errors["gradient"] = float((a - b).abs().max())
    return dict(
        max_abs=errors,
        gradient_relative_l2=float((a - b).norm() / a.norm()),
        loss=float(values[0].detach()),
        gradient_size=a.numel(),
        batch_exact=True,
    )


def direct_errors(loss, batch, db, graphs, data):
    """Check the reduced quadratic forms against forces on every retained pose."""
    import numpy as np
    import torch

    from molzoo.general_ff import physics, training
    from molzoo.general_ff.validation import require

    with torch.no_grad():
        c, _ = training.predictions(loss.model, batch.inputs, batch.stats[0])
        _, force, energy, _ = loss(batch.inputs, *batch.stats)
    direct = []
    for j, i in enumerate(batch.ids):
        g = graphs[i]
        mask = db.samples[i].keep
        x, e, f = (a[mask] for a in data[i])
        parts, predicted = physics.evaluate(g, x, c[j, : g.width].double().numpy())
        delta = parts.sum(axis=1) - e
        direct.append((np.square(predicted - f).mean(), np.square(delta - delta.mean()).mean()))
    errors = np.abs(np.column_stack((force.numpy(), energy.numpy())) - direct)
    require(np.isfinite(errors).all(), "Nonfinite direct evaluation")
    if force.dtype == torch.float64:
        np.testing.assert_allclose(errors, 0, atol=1e-8, rtol=0)
    return dict(force_mse=float(errors[:, 0].max()), energy_mse=float(errors[:, 1].max()))


def restart(compiler, request, samples):
    """Check the AdamW state and model after an actual update and restart."""
    import torch

    from molzoo.general_ff import fit
    from molzoo.general_ff.supervision import fingerprint
    from molzoo.general_ff.validation import require

    model = compiler.initial_readout()
    stamp = fingerprint(model)
    first = next(iter(request["templates"].items()))
    probe = {"templates": dict([first])}
    original = compiler.build(probe)
    trainer = fit.Trainer(samples, model)
    metrics = trainer.step()
    with TemporaryDirectory(prefix="molnex-fit-") as work:
        path = Path(work) / "first.pt"
        trainer.save(path)
        resumed = fit.Trainer.resume(path, samples)
        second = trainer.step()
        require(second == resumed.step(), "Changed resumed step")
        for name, obj in (("full", trainer), ("resumed", resumed)):
            obj.save(Path(work) / f"{name}.pt")
        left, right = (
            torch.load(Path(work) / f"{name}.pt", weights_only=True, map_location="cpu")
            for name in ("full", "resumed")
        )
        for key in ("model", "optimizer"):
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
        candidate = compiler.build_candidate(probe, fit.load_readout(Path(work) / "resumed.pt"))
    require(fingerprint(model) == stamp != fingerprint(trainer.model), "Unexpected model update")
    require(candidate["experimental"] and compiler.build(probe) == original, "Frozen table changed")
    return dict(
        first=metrics,
        second=second,
        resumed_metrics_exact=True,
        resumed_model_exact=True,
        resumed_optimizer_exact=True,
        frozen_table_exact=True,
    )


def optimizer_trace(compiler, samples, batch):
    """Record actual in-sample behavior at two fixed learning rates, without ranking fits."""
    import torch

    from molzoo.general_ff import fit, training
    from molzoo.general_ff.supervision import fingerprint
    from molzoo.general_ff.validation import require

    initial = compiler.initial_readout()
    stamp = fingerprint(initial)
    traces = {}
    for name, config in (
        ("default", fit.Config()),
        ("small_step", fit.Config(learning_rate=1e-4)),
    ):
        trainer = fit.Trainer(samples, initial, config=config)
        metrics = [trainer.step() for _ in range(5)]
        evaluate = training.Loss(trainer.model, config.weight, config.penalty, config.scale)
        with torch.no_grad():
            final, force, relative, _ = evaluate(batch.inputs, *batch.stats)
        traces[name] = dict(
            learning_rate=config.learning_rate,
            completed_updates=list(range(6)),
            loss=[m["loss"] for m in metrics] + [float(final)],
            force_rmse=[m["force_rmse"] for m in metrics]
            + [float(force.clamp_min(0).sqrt().mean())],
            energy_rmse=[m["energy_rmse"] for m in metrics] + [float(relative.sqrt().mean())],
        )
    require(fingerprint(compiler.initial_readout()) == stamp, "Changed frozen weights")
    return traces


def public_api(args, rows, data, graphs, db, after, loss):
    import numpy as np
    import torch

    from molzoo.general_ff import Labels, Parameterizer, training
    from molzoo.general_ff.validation import require

    compiler = Parameterizer(args.kit)
    names = [f"fit{i:04d}" for i in range(len(rows))]
    request = {"templates": {k: row["smiles"] for k, row in zip(names, rows, strict=True)}}
    inputs = {k: Labels(row["z"], *d) for k, row, d in zip(names, rows, data, strict=True)}
    samples = compiler.training_samples(request, inputs)
    precise = training.Records(samples.values())
    require(precise.rows == db.rows and list(samples) == names, "Changed public sample order")
    for old, new in zip(db.samples, precise.samples, strict=True):
        np.testing.assert_array_equal(old.keep, new.keep)
        require(new.upper.dtype == new.energy.dtype == np.float64, "Rounded label statistics")
    ids = training.blocks(precise, COUNT)[0]
    require(tuple(ids) == after.ids, "Changed training blocks")

    def pack():
        return training.Batch(precise, ids, gram_block_size=GRAM_BLOCK_SIZE)

    batch = pack()
    for x, y in zip((*batch.inputs, batch.stats[0]), (*after.inputs, after.stats[0]), strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    timing = dict(
        before="grouped FP32 statistics",
        after="public FP64 statistics",
        network="float32",
        pack=measure(lambda: training.Batch(db, ids, gram_block_size=GRAM_BLOCK_SIZE), pack, args),
        forward_backward=measure(lambda: step(loss, after), lambda: step(loss, batch), args),
    )
    return dict(
        tensor_bytes=batch.size,
        timing=timing,
        direct_max_abs=dict(
            fp32=direct_errors(loss, after, db, graphs, data),
            fp64=direct_errors(loss, batch, precise, graphs, data),
        ),
        restart=restart(compiler, request, samples),
        training_only=optimizer_trace(compiler, samples, batch),
    )


def run(args):
    os.environ.update(harness.THREADS, BLIS_NUM_THREADS="1")
    harness.setup(args)
    kit = args.kit
    old = Path(__file__).resolve().parents[1]
    data = args.data_root or kit.parent
    root = data / "general-ff-140-20261216T1353Z"
    source = data / "spice2" / "SPICE-2.0.1.hdf5"
    # Only the checkout contains the research training sources. Its legacy
    # modules use unqualified imports, isolated to this benchmark process.
    parts = (
        "medium",
        "matched",
        "periodic",
        "penetration",
        "response",
        "transfer",
        "amoeba",
        "interactions",
        "routed",
        "scaling",
        "",
    )
    sys.path[2:2] = [str(old / p) for p in parts]
    import h5py
    import molpy
    import torch

    from bonded_profiles import batches, statistics, targets
    from bonded_profiles import readout as reference
    from conformers import pack
    from molzoo.general_ff import assets, encoder, packing, physics, readout, training
    from molzoo.general_ff.validation import digest, require

    for module, folder in (
        (batches, old),
        (statistics, old),
        (targets, old),
        (reference, old),
        (pack, old),
        (molpy, args.runtime),
        (training, args.src),
    ):
        require(
            Path(module.__file__).resolve().is_relative_to(folder),
            f"Unexpected benchmark module {module.__file__}",
        )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(140)
    rows = targets.roster(root, "fit")[:COUNT]
    models = assets.Models(kit)
    data = labels(source, rows)
    db, stat_errors, graphs = prepare(models, rows, data)
    ids = training.blocks(db, COUNT)[0]
    before, after = batches.Batch(db, ids), training.Batch(db, ids, gram_block_size=GRAM_BLOCK_SIZE)
    nets = reference.Readout(), readout.Readout()
    for net in nets:
        net.load_state_dict(models.head("spice")[0].primary.state_dict())
        net.train()
    cfg = dict(weight=1.55, penalty=0.04, scale=5.0)
    old_loss, new_loss = batches.Loss(nets[0], **cfg), training.Loss(nets[1], **cfg)
    parity = check(old_loss, new_loss, before, after)
    timing = dict(
        pack=measure(
            lambda: batches.Batch(db, ids),
            lambda: training.Batch(db, ids, gram_block_size=GRAM_BLOCK_SIZE),
            args,
        ),
        forward_backward=measure(
            lambda: step(old_loss, before),
            lambda: step(new_loss, after),
            args,
        ),
    )
    pages = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    return dict(
        public=public_api(args, rows, data, graphs, db, after, new_loss),
        platform=dict(
            **harness.environment(args),
            h5py=h5py.__version__,
            transparent_hugepage=pages.read_text().strip() if pages.is_file() else None,
            numpy_madvise_hugepage=os.environ.get("NUMPY_MADVISE_HUGEPAGE", "default"),
        ),
        sha256=dict(
            benchmark=digest(__file__),
            census=targets.CENSUS,
            fit_sample=LABELS,
            primary=digest(models.folder / "primary.pt"),
            encoder_index=assets.INDEX,
            reference={m.__name__: digest(m.__file__) for m in (statistics, reference, batches)},
            candidate={
                m.__name__: digest(m.__file__)
                for m in (training, readout, packing, encoder, physics)
            },
        ),
        sample=dict(
            dataset="SPICE 2.0.1 PubChem",
            split="fit",
            start=0,
            molecules=COUNT,
            atoms=before.atoms,
            frames=sum(r[8] for r in db.rows),
            excluded=sum(len(s.keep) - int(s.keep.sum()) for s in db.samples),
            coefficient_count=sum(r[7] for r in db.rows),
            padded_width=before.stats[0].shape[1],
            gram_block_size=GRAM_BLOCK_SIZE,
            gram_widths=[b.shape[1] for b in after.stats[1]],
            tensor_bytes=dict(before=before.size, after=after.size),
        ),
        numerical=dict(statistics_max_abs=stat_errors, **parity),
        timing=dict(
            scope="training, RAM records, packed forward/backward, no optimizer update",
            before="bonded_profiles",
            after="molzoo.general_ff",
            dtype="float32",
            loss_config=cfg,
            warmup=args.warmup,
            repeats=args.repeats,
            order="alternating",
            **timing,
        ),
    )


def main():
    parser = harness.parser(__doc__)
    parser.add_argument("--data-root", type=Path, help="Directory containing R140 and spice2")
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("Positive repeat count and nonnegative warmup required")
    if args.out and args.out.resolve().is_relative_to(args.kit.resolve()):
        parser.error("Write the report outside the research kit")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    harness.finish(run(args), args)


if __name__ == "__main__":
    main()
