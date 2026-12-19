"""Fugue numerics gate on real training batches (checklist items 06 and 08).

Runs on one machine and writes one JSON report:

* FP64 reference (CPU): central-difference forces, a directional derivative of
  the training loss against its autograd gradient (second order: the loss reads
  forces), rigid-motion invariance of energy and loss, and a padded batch
  against each molecule alone.
* Accelerator FP32 against the FP64 reference: relative energies, forces, loss
  and parameter gradients at identical parameters.
* Compiled against eager on the accelerator: the training body (loss and
  gradients) and the inference forward, plus a dynamo explain of both
  (one graph, zero breaks).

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

from molix.compile import Compiler  # noqa: E402
from molix.core.losses.conformer import ConformerObjective  # noqa: E402
from molix.data.conformer_store import ConformerStore  # noqa: E402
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
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def centred(energy: torch.Tensor, B: int) -> torch.Tensor:
    e = energy.double().view(B, -1)
    return e - e.mean(1, keepdim=True)


class Setup:
    """A model, objective and a fixed batch of one split on one device and dtype."""

    def __init__(self, data, arrays, molecules, K, device, dtype, state=None) -> None:
        self.store = ConformerStore(
            arrays, data.capacity(), conformers=K, device=device, dtype=dtype
        )
        energy_scale, force_scale = data.scales()
        torch.manual_seed(20261219)
        self.model = Fugue(FugueSpec(), dtype=dtype).to(device)
        if state is not None:
            self.model.load_state_dict(state)
        self.objective = ConformerObjective(
            energy_scale=energy_scale, force_scale=force_scale, kT=2.5
        )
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
    args = p.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    data = FugueData(Path(os.environ["MOLHUB_HOME"]), args.data)
    arrays = data.split("dev")
    gate = Gate()
    report: dict = {"molecules": args.molecules, "conformers": args.conformers}
    t0 = time.time()

    # ---- FP64 reference on CPU -------------------------------------------------
    ref = Setup(data, arrays, args.molecules, args.conformers, "cpu", torch.float64)
    perturb(ref.model, args.perturb, 1)
    state = {k: v.clone() for k, v in ref.model.state_dict().items()}

    batch = ref.batch()
    out = ref.model(batch.clone())
    forces = out["atoms", "forces"].detach()
    live_rows = batch["atoms", "mask"].nonzero()[:, 0]
    g = torch.Generator().manual_seed(2)
    picks = live_rows[torch.randperm(len(live_rows), generator=g)[:12]]
    h, worst = 1e-5, 0.0
    for row in picks.tolist():
        for axis in range(3):
            plus, minus = batch.clone(), batch.clone()
            plus["atoms", "pos"][row, axis] += h
            minus["atoms", "pos"][row, axis] -= h
            with torch.no_grad():
                ep = ref.model.energy(plus)["graphs", "energy"].sum()
                em = ref.model.energy(minus)["graphs", "energy"].sum()
            fd = -(ep - em) / (2 * h)
            scale = max(1.0, float(forces[row, axis].abs()))
            worst = max(worst, float((forces[row, axis] - fd).abs()) / scale)
    gate.record("fp64/fd_forces_rel", worst, 1e-6)

    params = [q for q in ref.model.parameters() if q.requires_grad]
    loss, _ = ref.loss()
    grads = torch.autograd.grad(loss, params)
    v = [torch.randn(q.shape, generator=g, dtype=q.dtype) for q in params]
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
    )
    moved = batch.clone()
    moved["atoms", "pos"] = moved["atoms", "pos"] @ R.T + torch.tensor([4.0, -2.0, 7.0]).double()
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
            alone = ref.store.batch(torch.tensor([m]), ref.local[b : b + 1], ref.live[b : b + 1])
            ea = ref.model.energy(alone)["graphs", "energy"]
            worst = max(worst, float((ea - e0.view(ref.B, -1)[b]).abs().max()))
    gate.record("fp64/padded_vs_alone_energy_abs", worst, 1e-9)
    report["fp64_seconds"] = time.time() - t0

    # ---- accelerator FP32 vs FP64 ---------------------------------------------
    if not torch.cuda.is_available():
        report["accelerator"] = None
        print("no CUDA device: accelerator checks skipped", flush=True)
    else:
        dev = torch.device("cuda")
        report["accelerator"] = torch.cuda.get_device_name()
        acc = Setup(
            data,
            arrays,
            args.molecules,
            args.conformers,
            dev,
            torch.float32,
            state={k: v.float() if v.is_floating_point() else v for k, v in state.items()},
        )
        loss32, out32 = acc.loss()
        grads32 = torch.autograd.grad(loss32, [q for q in acc.model.parameters()])
        loss64, out64 = ref.loss()
        grads64 = torch.autograd.grad(loss64, params)
        gate.record(
            "fp32/relative_energy_rel",
            rel(
                centred(out32["graphs", "energy"], acc.B), centred(out64["graphs", "energy"], ref.B)
            ),
            1e-4,
        )
        gate.record(
            "fp32/forces_rel", rel(out32["atoms", "forces"], out64["atoms", "forces"]), 1e-4
        )
        gate.record("fp32/loss_rel", abs(float(loss32) - float(loss64)) / abs(float(loss64)), 1e-4)
        gate.record(
            "fp32/grad_rel",
            rel(
                torch.cat([x.flatten() for x in grads32]), torch.cat([x.flatten() for x in grads64])
            ),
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
        eager_grads = torch.autograd.grad(eager_loss, list(acc.model.parameters()))
        t = time.time()
        comp_loss, _ = compiled(_marked(acc))
        comp_grads = torch.autograd.grad(comp_loss, list(acc.model.parameters()))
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
