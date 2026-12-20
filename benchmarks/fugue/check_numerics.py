"""Fugue numerics gate on real training batches (checklist items 06 and 08).

Runs on one GPU (GH200; nothing on the CPU) and writes one JSON report:

* FP64 reference (GPU): central-difference forces, a directional derivative of
  the training loss against its autograd gradient (second order: the loss reads
  forces), rigid-motion invariance of energy and loss, and a padded batch
  against each molecule alone.
* FP32 against the FP64 reference: relative energies, forces, loss
  and parameter gradients at identical parameters.
* Compiled against eager: the training body (loss and
  gradients) and the inference forward, plus a dynamo explain of both
  (one graph, zero breaks).

``--mode`` picks the network: ``single`` the coul-only network of track I,
``coul`` / ``pol`` a term set of the two-set network of track II
(``train_pol.py``). The two-set modes add the dimer checks on ``--dimers``:
the interaction energy vanishes when the monomers are pulled apart, FP32
against FP64 on ``ΔE`` and the interaction loss, and the compiled interaction
loss and gradients against eager.

Usage::

    python benchmarks/fugue/check_numerics.py --out runs/fugue/numerics.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import FugueData  # noqa: E402
from train_pol import POLAR_PRIOR, SAPT, SPEC, DimerStores  # noqa: E402

from molix.compile import Compiler  # noqa: E402
from molix.core.losses.conformer import ConformerObjective  # noqa: E402
from molix.core.losses.interaction import InteractionObjective  # noqa: E402
from molix.data.conformer_store import ConformerStore, StoreCapacity  # noqa: E402
from molzoo.fugue import Fugue, FugueSpec  # noqa: E402


class Gate:
    """Accumulates named checks with their measured value and threshold."""

    def __init__(self) -> None:
        self.checks: dict[str, dict] = {}

    def record(self, name: str, value: float, limit: float) -> None:
        ok = math.isfinite(value) and value <= limit
        self.checks[name] = {"value": value, "limit": limit, "ok": ok}
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value:.3e} (limit {limit:.1e})", flush=True)

    @property
    def ok(self) -> bool:
        return all(c["ok"] for c in self.checks.values())


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """``‖a − b‖ / ‖b‖`` in float64."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def centred(energy: torch.Tensor, B: int) -> torch.Tensor:
    e = energy.double().view(B, -1)
    return e - e.mean(1, keepdim=True)


class Setup:
    """A model, objective and a fixed batch of one split on one device and dtype."""

    def __init__(self, data, arrays, molecules, K, device, dtype, mode, state=None) -> None:
        self.store = ConformerStore(
            arrays, data.capacity(), conformers=K, device=device, dtype=dtype
        )
        scales = data.scales()
        torch.manual_seed(20261219)
        spec, terms = (FugueSpec(), 0) if mode == "single" else (SPEC, ("coul", "pol").index(mode))
        self.model = Fugue(spec, dtype=dtype, terms=terms).to(device)
        if state is not None:
            self.model.load_state_dict(state)
        prior = (
            POLAR_PRIOR if mode == "pol" else (("sigma", "sigma_ref"), ("epsilon", "epsilon_ref"))
        )
        self.objective = ConformerObjective(
            energy_scale=[scales[s][0] for s in self.store.sources],
            force_scale=[scales[s][1] for s in self.store.sources],
            kT=2.5,
            prior=prior,
        ).to(device)
        self.molecules = torch.as_tensor(molecules, device=device)
        self.B, self.K = len(molecules), K
        local = torch.arange(K, device=device)[None].expand(self.B, K)
        count = self.store.conformer_count[self.molecules][:, None]
        self.live = local < count
        self.local = torch.where(self.live, local, local % count)

    def batch(self):
        return self.store.batch(self.molecules, self.local, self.live)

    def loss(self, batch=None, fn=None):
        batch = self.batch() if batch is None else batch
        self.model.derivative.mark_leaves(batch)
        out = (fn or self.model)(batch)
        return self.objective(out)[0], out


class DimerSetup:
    """The model's interaction energies on a fixed batch of dimer geometries."""

    def __init__(self, dimers, model, molecules, K, device, dtype, mode) -> None:
        files = [f"dev{x}" for x in ("", "-mono0", "-mono1")]
        capacity = StoreCapacity.covering(*(dimers.split(f) for f in files))
        self.stores = DimerStores(dimers, "dev", capacity, conformers=K, device=device, dtype=dtype)
        self.model = model
        train = dimers.split("train")["energy"]
        self.objective = InteractionObjective(
            energy_scale=float(math.sqrt((train**2).mean())),
            components=SAPT if mode == "pol" else {},
        )
        self.molecules = torch.as_tensor(molecules, device=device)
        local = torch.arange(K, device=device)[None].expand(len(molecules), K)
        count = self.stores.pair.conformer_count[self.molecules][:, None]
        self.live = local < count
        self.local = torch.where(self.live, local, local % count)

    def batches(self):
        return self.stores.batches(self.molecules, self.local, self.live)

    def loss(self, batches=None, fn=None):
        fn = fn or self.model.energy
        outs = [fn(b) for b in (batches or self.batches())]
        return self.objective(*outs)[0], outs

    def interaction(self, batches=None) -> torch.Tensor:
        with torch.no_grad():
            outs = [self.model.energy(b) for b in (batches or self.batches())]
        return (
            outs[0]["graphs", "energy"] - outs[1]["graphs", "energy"] - outs[2]["graphs", "energy"]
        )


def grad(loss: torch.Tensor, params: list[torch.Tensor]) -> list[torch.Tensor]:
    """``∂loss/∂params``, zero for a parameter the term set does not use."""
    gs = torch.autograd.grad(loss, params, allow_unused=True)
    return [g if g is not None else torch.zeros_like(q) for g, q in zip(gs, params, strict=True)]


def perturb(model: Fugue, scale: float, seed: int) -> None:
    """Move every parameter off its (partly zero) initial value."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g, dtype=torch.float64).to(p))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default="fugue-open@1")
    p.add_argument("--molecules", type=int, nargs="+", default=[0, 1, 2, 3, 200, 201])
    p.add_argument("--conformers", type=int, default=4)
    p.add_argument("--perturb", type=float, default=0.02)
    p.add_argument("--mode", default="single", choices=("single", "coul", "pol"))
    p.add_argument("--dimers", default="fugue-dimer@1")
    p.add_argument("--dimer-molecules", type=int, nargs="+", default=[0, 1, 2, 3])
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("check_numerics runs on a GPU only")
    dev = torch.device("cuda")

    data = FugueData(Path(os.environ["MOLHUB_HOME"]), args.data)
    arrays = data.split("dev")
    gate = Gate()
    report: dict = {"molecules": args.molecules, "conformers": args.conformers, "mode": args.mode}
    dimers = (
        None if args.mode == "single" else FugueData(Path(os.environ["MOLHUB_HOME"]), args.dimers)
    )
    t0 = time.time()

    # ---- FP64 reference ---------------------------------------------------------
    ref = Setup(data, arrays, args.molecules, args.conformers, dev, torch.float64, args.mode)
    perturb(ref.model, args.perturb, 1)
    state = {k: v.clone() for k, v in ref.model.state_dict().items()}

    batch = ref.batch()
    out = ref.model(batch.clone())
    forces = out["atoms", "forces"].detach()
    live_rows = batch["atoms", "mask"].nonzero()[:, 0]
    g = torch.Generator().manual_seed(2)
    picks = live_rows[torch.randperm(len(live_rows), generator=g)[:12].to(dev)]
    # Central differences of the energy of the moved atom's own graph (a batch sum
    # adds every graph's absolute energy to the rounding error). A component's error
    # is its smallest over the steps: truncation falls as h², rounding as 1/h, and a
    # wrong derivative stays at any step. Off-equilibrium conformers (SPICE) carry
    # large third derivatives, so one fixed step is not enough.
    steps = (1e-4, 1e-5, 1e-6)
    by_step, worst = dict.fromkeys(steps, 0.0), 0.0
    graph_of = batch["atoms", "batch"]
    for row in picks.tolist():
        owner = graph_of[row]
        for axis in range(3):
            scale = max(1.0, float(forces[row, axis].abs()))
            errors = []
            for h in steps:
                plus, minus = batch.clone(), batch.clone()
                plus["atoms", "pos"][row, axis] += h
                minus["atoms", "pos"][row, axis] -= h
                with torch.no_grad():
                    ep = ref.model.energy(plus)["graphs", "energy"][owner]
                    em = ref.model.energy(minus)["graphs", "energy"][owner]
                fd = -(ep - em) / (2 * h)
                errors.append(float((forces[row, axis] - fd).abs()) / scale)
                by_step[h] = max(by_step[h], errors[-1])
            worst = max(worst, min(errors))
    report["fd_forces_rel_by_step"] = {f"{h:g}": e for h, e in by_step.items()}
    print("fd_forces_rel worst per step:", report["fd_forces_rel_by_step"], flush=True)
    gate.record("fp64/fd_forces_rel", worst, 1e-6)

    params = [q for q in ref.model.parameters() if q.requires_grad]
    loss, _ = ref.loss()
    grads = grad(loss, params)
    v = [torch.randn(q.shape, generator=g, dtype=q.dtype).to(dev) for q in params]
    analytic = sum(float((gr * vi).sum()) for gr, vi in zip(grads, v))
    hp = 1e-6
    with torch.no_grad():
        for q, vi in zip(params, v):
            q.add_(hp * vi)
    lp = float(ref.loss()[0])
    with torch.no_grad():
        for q, vi in zip(params, v):
            q.sub_(2 * hp * vi)
    lm = float(ref.loss()[0])
    ref.model.load_state_dict(state)
    fd = (lp - lm) / (2 * hp)
    gate.record(
        "fp64/fd_loss_directional_rel", abs(fd - analytic) / max(abs(analytic), 1e-12), 1e-5
    )

    angle = 1.1
    R = torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=torch.float64,
        device=dev,
    )
    moved = batch.clone()
    moved["atoms", "pos"] = moved["atoms", "pos"] @ R.T + torch.tensor(
        [4.0, -2.0, 7.0], dtype=torch.float64, device=dev
    )
    moved["atoms", "forces_ref"] = moved["atoms", "forces_ref"] @ R.T
    with torch.no_grad():
        e0 = ref.model.energy(batch.clone())["graphs", "energy"]
        e1 = ref.model.energy(moved.clone())["graphs", "energy"]
    gate.record("fp64/rigid_motion_energy_abs", float((e0 - e1).abs().max()), 1e-8)
    l0 = float(ref.loss(batch.clone())[0])
    l1 = float(ref.loss(moved.clone())[0])
    gate.record("fp64/rigid_motion_loss_rel", abs(l0 - l1) / abs(l0), 1e-10)

    worst = 0.0
    with torch.no_grad():
        for b, m in enumerate(args.molecules):
            alone = ref.store.batch(
                torch.tensor([m], device=dev), ref.local[b : b + 1], ref.live[b : b + 1]
            )
            ea = ref.model.energy(alone)["graphs", "energy"]
            worst = max(worst, float((ea - e0.view(ref.B, -1)[b]).abs().max()))
    gate.record("fp64/padded_vs_alone_energy_abs", worst, 1e-9)

    if dimers is not None:
        dref = DimerSetup(
            dimers,
            ref.model,
            args.dimer_molecules,
            args.conformers,
            dev,
            torch.float64,
            args.mode,
        )
        pair, first, second = dref.batches()
        delta = dref.interaction((pair, first, second))
        # Pull the second monomer 100 Å away: its atoms are the slot's rows after the first's.
        n_first = first["topology", "atoms", "mask"].view(len(args.dimer_molecules), -1).sum(1)
        n_pair = pair["topology", "atoms", "mask"].view(len(args.dimer_molecules), -1).sum(1)
        A = pair["topology", "atoms"].batch_size[0] // len(args.dimer_molecules)
        slot_row = torch.arange(A, device=dev)[None]
        second_rows = (slot_row >= n_first[:, None]) & (slot_row < n_pair[:, None])
        far = pair.clone()
        rows = second_rows[:, None, :].expand(-1, args.conformers, -1).reshape(-1)
        far["atoms", "pos"][rows] += torch.tensor(
            [100.0, 0.0, 0.0], dtype=torch.float64, device=dev
        )
        apart = dref.interaction((far, first, second))
        report["dimer_interaction_kcal"] = delta.view(-1).tolist()
        gate.record("fp64/dimer_apart_interaction_abs", float(apart.abs().max()), 1e-3)
        gate.record("fp64/dimer_interaction_nonzero", 1.0 / float(delta.abs().max()), 1e3)
    report["fp64_seconds"] = time.time() - t0

    # ---- FP32 vs FP64 -------------------------------------------------------------
    report["accelerator"] = torch.cuda.get_device_name()
    acc = Setup(
        data,
        arrays,
        args.molecules,
        args.conformers,
        dev,
        torch.float32,
        args.mode,
        state={k: v.float() if v.is_floating_point() else v for k, v in state.items()},
    )
    loss32, out32 = acc.loss()
    grads32 = grad(loss32, list(acc.model.parameters()))
    loss64, out64 = ref.loss()
    grads64 = grad(loss64, params)
    gate.record(
        "fp32/relative_energy_rel",
        rel(centred(out32["graphs", "energy"], acc.B), centred(out64["graphs", "energy"], ref.B)),
        1e-4,
    )
    gate.record("fp32/forces_rel", rel(out32["atoms", "forces"], out64["atoms", "forces"]), 1e-4)
    gate.record("fp32/loss_rel", abs(float(loss32) - float(loss64)) / abs(float(loss64)), 1e-4)
    gate.record(
        "fp32/grad_rel",
        rel(torch.cat([x.flatten() for x in grads32]), torch.cat([x.flatten() for x in grads64])),
        1e-3,
    )

    # ---- compiled vs eager, one graph each --------------------------------
    def body(batch):
        out = acc.model(batch)
        return acc.objective(out)

    batch = acc.batch()
    acc.model.derivative.mark_leaves(batch)
    explained = Compiler.explain(body, batch)
    report["train_break_sites"] = list(explained.break_sites)
    gate.record("compile/train_graph_breaks", float(explained.graph_break_count), 0.0)
    gate.record("compile/train_graphs_minus_one", float(explained.graph_count - 1), 0.0)
    with torch.no_grad():
        explained = Compiler.explain(acc.model, acc.batch())
    report["infer_break_sites"] = list(explained.break_sites)
    gate.record("compile/infer_graph_breaks", float(explained.graph_break_count), 0.0)
    gate.record("compile/infer_graphs_minus_one", float(explained.graph_count - 1), 0.0)
    torch._dynamo.reset()

    compiler = Compiler(fullgraph=True, dynamic=False)
    compiled = compiler(body)
    eager_loss, _ = acc.objective(acc.model(_marked(acc)))
    eager_grads = grad(eager_loss, list(acc.model.parameters()))
    t = time.time()
    comp_loss, _ = compiled(_marked(acc))
    comp_grads = grad(comp_loss, list(acc.model.parameters()))
    torch.cuda.synchronize()
    report["compile_seconds_train"] = time.time() - t
    gate.record(
        "compiled/loss_rel",
        abs(float(comp_loss) - float(eager_loss)) / abs(float(eager_loss)),
        1e-5,
    )
    gate.record(
        "compiled/grad_rel",
        rel(
            torch.cat([x.flatten() for x in comp_grads]),
            torch.cat([x.flatten() for x in eager_grads]),
        ),
        1e-4,
    )
    infer = compiler(acc.model)
    with torch.no_grad():
        ee = acc.model(acc.batch())
        ec = infer(acc.batch())
    gate.record(
        "compiled/infer_forces_rel", rel(ec["atoms", "forces"], ee["atoms", "forces"]), 1e-5
    )

    if dimers is not None:
        dacc = DimerSetup(
            dimers,
            acc.model,
            args.dimer_molecules,
            args.conformers,
            dev,
            torch.float32,
            args.mode,
        )
        gate.record("fp32/dimer_interaction_rel", rel(dacc.interaction(), dref.interaction()), 1e-4)
        dl32, _ = dacc.loss()
        dl64, _ = dref.loss()
        gate.record("fp32/dimer_loss_rel", abs(float(dl32) - float(dl64)) / abs(float(dl64)), 1e-4)
        eager_dl, _ = dacc.loss()
        eager_dg = grad(eager_dl, list(acc.model.parameters()))
        comp_energy = compiler(acc.model.energy)
        comp_dl, _ = dacc.loss(fn=comp_energy)
        comp_dg = grad(comp_dl, list(acc.model.parameters()))

        def flat(gs):
            return torch.cat([g.flatten() for g in gs])

        gate.record(
            "compiled/dimer_loss_rel",
            abs(float(comp_dl) - float(eager_dl)) / abs(float(eager_dl)),
            1e-5,
        )
        gate.record("compiled/dimer_grad_rel", rel(flat(comp_dg), flat(eager_dg)), 1e-4)

    report["checks"] = gate.checks
    report["ok"] = gate.ok
    report["seconds"] = time.time() - t0
    report["torch"] = torch.__version__
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("ALL PASS" if gate.ok else "GATE FAILED", flush=True)
    sys.exit(0 if gate.ok else 1)


def _marked(setup: Setup):
    batch = setup.batch()
    setup.model.derivative.mark_leaves(batch)
    return batch


if __name__ == "__main__":
    main()
