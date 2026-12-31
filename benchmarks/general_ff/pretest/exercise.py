"""Numerical and restart checks for a bounded two-domain CPU exercise."""

from __future__ import annotations

import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from molzoo.general_ff import (
    assets,
    compiler,
    fit,
    physics,
    readout,
    render,
    supervision,
    training,
)
from molzoo.general_ff.validation import digest, require
from native_tables import frames

STEPS = 16
CUT = 7
TRAIN_SIZE = 64
SEEDS = (140, 144)
RATES = (0.0001, 0.0018)
STOCK = "404aa95a56f27f2a9a862a7ba17cf555828dc0b35d2525eb11f24b0d2bc742ca"


@torch.no_grad()
def evaluate_fit(run):
    """Mean of four equally sized batches, in fixed order, at a single state."""
    rows = []
    for batch in run._batches:
        cost, force, energy, _ = run._loss(batch.inputs, *batch.stats)
        rows.append(
            [float(cost), float(force.clamp_min(0).sqrt().mean()), float(energy.sqrt().mean())]
        )
    result = np.asarray(rows)
    require(np.isfinite(result).all(), "Invalid fit diagnostics")
    return dict(zip(("loss", "force_rmse", "energy_rmse"), result.mean(0).tolist(), strict=True))


def _grad_probe(records, ids, model):
    """Differentiate the complete training objective in a model-space direction."""
    probe = deepcopy(model).double().requires_grad_(True)
    batch = training.Batch(records, ids, dtype=torch.float64, gram_block_size=4)
    loss = training.Loss(probe)

    def cost():
        return loss(batch.inputs, *batch.stats)[0]

    cost().backward()
    grad = torch.cat([p.grad.flatten() for p in probe.parameters()])
    norm = float(grad.norm())
    require(torch.isfinite(grad).all() and norm > 0, "No readout gradient")
    # The normalized gradient is a high-signal direction. Do not change the source.
    h = 1e-6
    with torch.no_grad():
        for p in probe.parameters():
            p.add_(p.grad, alpha=h / norm)
        plus = float(cost())
        for p in probe.parameters():
            p.add_(p.grad, alpha=-2 * h / norm)
        minus = float(cost())
    numerical = (plus - minus) / (2 * h)
    err = abs(numerical - norm) / norm
    require(err < 1e-4, f"Objective gradient changed {err}")
    return dict(parameters=grad.numel(), analytic=norm, numerical=numerical, relative=err)


@torch.no_grad()
def direct(records, rows, model):
    """Validate cᵀHc and ||Uc||² against forces and energies on retained frames."""
    peak = np.zeros(3)
    count = 0
    rng = np.random.default_rng(140)
    for ids in training.blocks(records, 16):
        batch = training.Batch(records, ids, gram_block_size=4)
        _, force, energy, _ = training.Loss(model)(batch.inputs, *batch.stats)
        c, _ = training.predictions(model, batch.inputs, batch.stats[0])
        require(force.dtype == energy.dtype == torch.float64, "Expected FP64 statistics")
        for j, idx in enumerate(ids):
            row = rows[idx]
            keep = records.samples[idx].keep
            count += int(keep.sum())
            x, e, f = (
                np.asarray(v)[keep]
                for v in (
                    row.labels.positions,
                    row.labels.energies,
                    row.labels.forces,
                )
            )
            coeff = c[j, : row.graph.width].double().numpy()
            parts, pred = physics.evaluate(row.graph, x, coeff)
            # One two-sided coordinate derivative per graph. Force is minus dE/dx.
            direction = rng.normal(size=x[0].shape)
            direction /= np.linalg.norm(direction)
            h = 1e-5
            displaced = np.stack((x[0] + h * direction, x[0] - h * direction))
            plus, minus = physics.evaluate(row.graph, displaced, coeff)[0].sum(1)
            diff = [
                abs((parts.sum(1) - e).var() - float(energy[j])),
                abs(np.mean(np.square(pred - f)) - float(force[j])),
                abs((plus - minus) / (2 * h) + np.sum(pred[0] * direction)),
            ]
            peak = np.maximum(peak, diff)
    require((peak < [1e-8, 1e-8, 2e-6]).all(), f"Direct/Gram or force check failed {peak}")
    return dict(
        graphs=len(rows),
        frames=count,
        energy_mse=peak[0],
        force_mse=peak[1],
        directional_force=peak[2],
    )


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _trial(db, model, rate, seed, work):
    config = fit.Config(learning_rate=rate, seed=seed, batch_size=16)
    run = fit.Trainer(db, model, config=config)
    require(len(run._batches) == 4, "Need four batches")
    start = evaluate_fit(run)
    points = [start["loss"]]
    path = work / "restart.pt"
    trace, elapsed = [], []
    for i in range(1, STEPS + 1):
        t0 = perf_counter()
        stat = run.step()
        elapsed.append((perf_counter() - t0) * 1000)
        trace.append(stat)
        if i == CUT:
            run.save(path)
        if i in (1, 4, 8, 12):
            points.append(evaluate_fit(run)["loss"])
    end = evaluate_fit(run)
    points.append(end["loss"])
    replay = fit.Trainer.resume(path, db)
    require(replay.steps == CUT, "Restart step")
    restored = [replay.step() for _ in range(STEPS - CUT)]
    same = (
        restored == trace[CUT:]
        and _same(run.model.state_dict(), replay.model.state_dict())
        and _same(run._optimizer.state_dict(), replay._optimizer.state_dict())
        and _same(
            [p.grad for p in run.model.parameters()], [p.grad for p in replay.model.parameters()]
        )
    )
    require(same, "Restart drift")
    gradients = np.array([r["grad_norm"] for r in trace])
    delta = (
        sum(
            float((p.detach() - q.detach()).double().square().sum())
            for p, q in zip(run.model.parameters(), model.parameters(), strict=True)
        )
        ** 0.5
    )
    require(delta > 0 and np.isfinite(delta) and np.isfinite(gradients).all(), "Invalid update")
    info = dict(
        width=model.width,
        seed=seed,
        lr=rate,
        steps=run.steps,
        batch=config.batch_size,
        epochs=trace[-1]["epoch"],
        before=start,
        after=end,
        fit_loss_steps=[0, 1, 4, 8, 12, 16],
        fit_loss=points,
        clipped=int((gradients > config.clip).sum()),
        clip=config.clip,
        peak_norm=float(gradients.max()),
        min_norm=float(gradients.min()),
        update_l2=delta,
        restored_from=CUT,
        exact=same,
        checkpoint_bytes=path.stat().st_size,
        batches_bytes=sum(b.size for b in run._batches),
        max_batch_bytes=max(b.size for b in run._batches),
        median_step_ms=float(np.median(elapsed)),
        samples_sha256=run._digest,
    )
    path.unlink()
    return run.model.eval().requires_grad_(False), info


def _cos(x, y):
    return float(torch.dot(x, y) / (x.norm() * y.norm()))


def _sensitivity(records, ids, frozen, *, dtype=torch.float32):
    """A single gradient vector at the input weights. No optimizer is created."""
    probe = deepcopy(frozen).to(dtype=dtype).requires_grad_(True)
    batch = training.Batch(records, ids, dtype=dtype, gram_block_size=4)
    loss = training.Loss(probe)(batch.inputs, *batch.stats)[0]
    grad = torch.autograd.grad(loss, tuple(probe.parameters()))
    vector = torch.cat([g.detach().flatten().double() for g in grad])
    require(bool(torch.isfinite(vector).all()) and float(vector.norm()) > 0, "Invalid gradient")
    return vector, float(loss.detach()), batch.size


def batch_diagnostic(db, rows, model):
    """Post-hoc fit-only diagnostic, no change to the prespecified training runs."""
    ids = {k: [j for j, r in enumerate(rows) if r.item.domain == k] for k in ("spice", "scan")}
    require(
        all(len(v) == 32 for v in ids.values()) and all(r.item.split == "fit" for r in rows),
        "Expected 32 fit graphs from each domain",
    )
    original = training.blocks(db, 16)
    pairs = zip(*(training.blocks(db, 8, v) for v in ids.values()), strict=True)
    balanced = [sorted(a + b, key=lambda j: db.rows[j][7]) for a, b in pairs]
    full = [i for batch in original for i in batch]
    pooled, value, size = _sensitivity(db, full, model)
    double, ref, _ = _sensitivity(db, full, model, dtype=torch.float64)
    by_domain = [_sensitivity(db, training.blocks(db, 32, v)[0], model)[0] for v in ids.values()]
    layouts = {}
    clip = fit.Config().clip
    for key, groups in (("width", original), ("balanced", balanced)):
        require(sorted(i for b in groups for i in b) == list(range(len(rows))), "Batch omission")
        parts = [_sensitivity(db, g, model) for g in groups]
        gradients = torch.stack([v for v, _, _ in parts])
        norms = gradients.norm(dim=1)
        clipped = gradients * (clip / (norms + 1e-6)).clamp_max(1)[:, None]
        layouts[key] = dict(
            spice_counts=[sum(i in ids["spice"] for i in g) for g in groups],
            norms=norms.tolist(),
            clipped=int((norms > clip).sum()),
            cos_to_full=[_cos(v, pooled) for v in gradients],
            cosine_mean_to_full=_cos(gradients.mean(0), pooled),
            cosine_clipped_mean_to_full=_cos(clipped.mean(0), pooled),
            max_batch_bytes=max(n for _, _, n in parts),
            batches_bytes=sum(n for _, _, n in parts),
        )
    return dict(
        post_hoc=True,
        optimizer_steps=0,
        fp64_statistics=True,
        full_norm=float(pooled.norm()),
        full_bytes=size,
        clip=clip,
        domain_norms={k: float(g.norm()) for k, g in zip(ids, by_domain, strict=True)},
        domain_cosine=_cos(*by_domain),
        fp32_fp64_loss_abs=abs(value - ref),
        fp32_fp64_gradient_relative_l2=float((double - pooled).norm() / double.norm()),
        layouts=layouts,
    )


def train(rows, controls):
    require(
        len(rows) == TRAIN_SIZE and all(r.item.split == "fit" for r in rows),
        "Only the predeclared fit panel can be used for updates",
    )
    db = training.Records([r.labels.reduce(r.source.molecule, r.graph) for r in rows])
    result: dict = dict(
        direct=direct(db, rows, controls["spice"].primary),
        batch_diagnostic=batch_diagnostic(db, rows, controls["spice"].primary),
        gradient={},
        trials={},
        batches=[
            {d: sum(rows[i].item.domain == d for i in ids) for d in ("spice", "scan")}
            for ids in training.blocks(db, 16)
        ],
    )
    candidates = {}
    with TemporaryDirectory(prefix="small-fit-") as work:
        for name in ("spice", "spice48"):
            model = controls[name].primary
            result["gradient"][name] = _grad_probe(db, training.blocks(db, 16)[0], model)
            for rate in RATES:
                for seed in SEEDS:
                    key = f"w{model.width}_lr{round(rate * 1e4)}_seed{seed}"
                    fitted, info = _trial(db, model, rate, seed, Path(work))
                    candidates[key] = readout.Heads(fitted)
                    result["trials"][key] = info
    return candidates, result


def _engine(exe, files, n):
    with TemporaryDirectory(prefix="pretest-single-") as work:
        for name, text in files.items():
            Path(work, name).write_text(text)
        run = subprocess.run(
            [str(exe), "-log", "none", "-in", "system.in"],
            cwd=work,
            text=True,
            capture_output=True,
            timeout=60,
        )
        log = run.stdout + run.stderr
        require(run.returncode == 0 and "ERROR" not in log and "WARNING" not in log, log[-1500:])
        rows = [line.split() for line in log.splitlines() if line.split()[:1] == ["0"]]
        energy = np.asarray([line[1:8] for line in rows if len(line) == 11], dtype=float)
        force = frames.single_dump(Path(work, "forces.dat"), ("id", *frames.FORCE), n, step=0)
        require(
            energy.shape == (1, 7) and np.array_equal(force[:, 0], np.arange(1, n + 1)),
            "Wrong engine dimensions",
        )
        return energy[0], force[:, 1:]


def native(release, exe, rows, models):
    """One preselected series per domain, first frame, no trajectory or fitted table kept."""
    require(digest(exe) == STOCK, "Expected the pinned stock LAMMPS executable")
    session = compiler.Parameterizer(release)
    probes = {d: next(r for r in rows if r.item.domain == d) for d in ("spice", "scan")}
    request = dict(templates={d: r.source.smiles for d, r in probes.items()})
    cases = {}
    for name, group in models.items():
        if group.late is not None:
            continue
        table = session.build_candidate(request, group.primary)
        require(
            table.get("experimental") is True
            and table["source"] == supervision.fingerprint(group.primary)
            and table["prior"] == assets.INDEX
            and table["contact"] == assets.CONTACT,
            "Experimental provenance",
        )
        bound = render.PreparedTable(table)
        for d, r in probes.items():
            x = np.asarray(r.labels.positions)[:1]
            atoms = [
                [j + 1, int(z), *v.tolist()]
                for j, (z, v) in enumerate(zip(r.graph.z, x[0], strict=True))
            ]
            files = bound.render(dict(instances=[dict(template=d, atoms=atoms)]), forces=True)
            e, f = _engine(exe, files, len(atoms))
            c = readout.predict(group, [r.graph])[0]
            parts, forces = physics.evaluate(r.graph, x, c)
            de = float(np.max(abs(e - np.r_[parts.sum(), parts[0]])))
            df = float(np.max(abs(f - forces[0])))
            require(de < 1e-8 and df < 2e-7, f"{name} {d} single point {de} {df}")
            cases[f"{d}/{name}"] = [de, df]
    return dict(
        lmp_sha256=STOCK,
        singles=len(cases),
        uids={d: r.item.uid for d, r in probes.items()},
        max_abs=np.max(list(cases.values()), axis=0).tolist(),
        cases=cases,
    )
