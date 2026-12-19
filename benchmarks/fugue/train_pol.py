"""Fugue track II on GH200: one network, coul-only and ByteFF-Pol term sets, monomers and dimers.

    python benchmarks/fugue/train_pol.py --run-dir runs/fugue/<name> \\
        --data fugue-themol@2 --dimers fugue-dimer@1 --init runs/fugue/themol-v0.2/best.pt

The network (spec ``src/molzoo/specs/fugue.md`` §4.5) serves two term sets:
``coul`` (LJ + point charges, the ByteFF-26 form) and ``pol`` (exp-6
repulsion, damped dispersion, induced dipoles, charge transfer: the ByteFF-Pol
form). Two :class:`~molzoo.fugue.Fugue` models share every module; each step
trains one of them, alternating, on

* a monomer batch of ``--data`` (relative energies and forces,
  :class:`~molix.core.losses.conformer.ConformerObjective`, with the prior on
  that set's non-bonded windows), and
* a dimer batch of ``--dimers``: the dimer and its two monomers at the same
  geometries, the interaction energy against CCSD(T)/CBS
  (:class:`~molix.core.losses.interaction.InteractionObjective`); the ``pol``
  set also fits SAPT0 terms with the interaction part of their energy terms:
  electrostatics + exchange ↔ Coulomb + repulsion, dispersion ↔ dispersion,
  induction ↔ polarization + charge transfer. Electrostatics and exchange are
  fitted as one sum because SAPT electrostatics carries charge penetration,
  which point charges cannot represent: fitted alone it pulls the shared charge
  head away from the charges both term sets use.

``--init`` warm-starts from a coul-only (track I) checkpoint: every module it
holds is loaded, the polarizable heads and the term-set embedding start at
their references. Logging, checkpoints and resume follow ``train.py``; errors
are in meV and meV/Å. The dev score sums, over both sets, the monomer score of
``train.py`` and the squared weighted interaction RMSE over its scale.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import os
import time
from pathlib import Path

import torch
from train import (
    ERROR_KEYS,
    MEV_PER_KCAL_MOL,
    Evaluator,
    FugueData,
    MoleculeSampler,
    _log,
    _subset,
    schedule,
)

from molix.compile import Compiler
from molix.core.losses.conformer import ConformerObjective
from molix.core.losses.interaction import InteractionObjective
from molix.data.conformer_store import ConformerStore, StoreCapacity
from molzoo.fugue import Fugue, FugueSpec, FugueTerms

MODES = ("coul", "pol")
SPEC = FugueSpec(
    modes=(FugueTerms(), FugueTerms(vdw="exp6", polarization=True, charge_transfer=True))
)
POLAR_PRIOR = (
    ("volume_ratio", "volume_ratio_ref"),
    ("eps_rep", "eps_rep_ref"),
    ("lam_rep", "lam_rep_ref"),
    ("eps_ct", "eps_ct_ref"),
    ("lam_ct", "lam_ct_ref"),
)
SAPT = {
    "sapt_frz": ("coulomb", "repulsion"),
    "sapt_disp": ("dispersion",),
    "sapt_ind": ("polarization", "charge_transfer"),
}
#: Modules a coul-only checkpoint does not hold.
NEW_MODULES = ("polar_head.", "repulsion.", "dispersion.", "polarization.", "mode_embedding")


class DimerStores:
    """The three aligned stores of a dimer split: the pair, monomer 0, monomer 1."""

    #: Derived label → the stored SAPT0 terms it sums.
    DERIVED = {"sapt_frz": ("sapt_es", "sapt_ex")}

    def __init__(self, data: FugueData, split: str, capacity: StoreCapacity, **kwargs) -> None:
        arrays = data.split(split)
        derived = {k: sum(arrays[t] for t in terms) for k, terms in self.DERIVED.items()}
        self.pair = ConformerStore({**arrays, **derived}, capacity, labels=tuple(SAPT), **kwargs)
        self.first = ConformerStore(data.split(f"{split}-mono0"), capacity, **kwargs)
        self.second = ConformerStore(data.split(f"{split}-mono1"), capacity, **kwargs)

    def batches(self, molecules: torch.Tensor, local: torch.Tensor, live: torch.Tensor):
        return tuple(s.batch(molecules, local, live) for s in (self.pair, self.first, self.second))


class DimerEvaluator:
    """Every geometry of every dimer of a split: interaction (and SAPT-term) errors in meV.

    The geometries are cut into chunks of ``K`` consecutive conformers of one dimer
    and ``B`` chunks make a batch (a dimer may fill several slots), so the padding
    is at most one partial chunk per dimer, not the widest dimer's count.
    """

    def __init__(self, stores: DimerStores, energy, molecules: int, decay: float) -> None:
        self.stores, self.energy, self.B, self.decay = stores, energy, molecules, decay
        pair = stores.pair
        chunks = [
            (m, c0)
            for m, count in enumerate(pair.conformer_count.tolist())
            for c0 in range(0, count, pair.K)
        ]
        while len(chunks) % molecules:
            chunks.append((-1, 0))  # dead slot
        self.chunks = torch.tensor(chunks, device=pair.device).view(-1, molecules, 2)

    def run(self, components: dict[str, tuple[str, ...]]) -> dict[str, float]:
        pair = self.stores.pair
        K, B, dev = pair.K, self.B, pair.device
        total = int(pair.conformer_count.sum())
        keys = ["energy", *(f"energy_{t}" for terms in components.values() for t in terms)]
        pred = {k: torch.zeros(total, dtype=torch.float64, device=dev) for k in set(keys)}
        for window in self.chunks:
            real = window[:, 0] >= 0
            molecules = window[:, 0].clamp_min(0)
            local = window[:, 1:2] + torch.arange(K, device=dev)[None]
            count = pair.conformer_count[molecules][:, None]
            live = (local < count) & real[:, None]
            local = torch.where(local < count, local, local % count)
            with torch.no_grad():
                outs = [self.energy(b) for b in self.stores.batches(molecules, local, live)]
            index = (pair.conformer_offset[molecules][:, None] + local)[live]
            for k in pred:
                delta = outs[0]["graphs", k] - outs[1]["graphs", k] - outs[2]["graphs", k]
                pred[k][index] = delta.view(B, K)[live].double()
        ref = pair.energy
        weight = torch.exp(-ref.clamp_min(0.0) / self.decay)
        err = pred["energy"] - ref
        metrics = {
            "dimer/rmse": MEV_PER_KCAL_MOL * float(err.square().mean().sqrt()),
            "dimer/mae": MEV_PER_KCAL_MOL * float(err.abs().mean()),
            "dimer/weighted_rmse": MEV_PER_KCAL_MOL
            * float(((weight * err.square()).sum() / weight.sum()).sqrt()),
            "dimer/bound_rmse": MEV_PER_KCAL_MOL * float(err[ref <= 0].square().mean().sqrt()),
        }
        for name, terms in components.items():
            label = pair.labels[name].double()
            known = torch.isfinite(label)
            c_err = (sum(pred[f"energy_{t}"] for t in terms) - label)[known]
            metrics[f"dimer/{name}_rmse"] = MEV_PER_KCAL_MOL * float(c_err.square().mean().sqrt())
        return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data", default="fugue-themol@2")
    p.add_argument("--dimers", default="fugue-dimer@1")
    p.add_argument("--init", type=Path, default=None, help="coul-only checkpoint to start from")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--molecules", type=int, default=256)
    p.add_argument("--conformers", type=int, default=16)
    p.add_argument("--dimer-molecules", type=int, default=64)
    p.add_argument("--dimer-conformers", type=int, default=16)
    p.add_argument("--dimer-weight", type=float, default=1.0)
    p.add_argument("--component-weight", type=float, default=0.25)
    p.add_argument("--repulsive-decay", type=float, default=10.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--kT", type=float, default=2.5)
    p.add_argument("--prior-weight", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--wall-seconds", type=float, default=1e9)
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument("--subset", type=int, default=0, help="Smoke: this many molecules per source.")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    args = p.parse_args()

    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    home = Path(os.environ["MOLHUB_HOME"])
    data, dimers = FugueData(home, args.data), FugueData(home, args.dimers)
    capacity = data.capacity()
    energy_scale, force_scale = data.scales()
    dimer_files = [f"{s}{x}" for s in dimers.splits for x in ("", "-mono0", "-mono1")]
    dimer_capacity = StoreCapacity.covering(*(dimers.split(f) for f in dimer_files))
    dimer_train = dimers.split("train")
    dimer_scale = float(math.sqrt((dimer_train["energy"] ** 2).mean()))
    common = {"device": device, "dtype": dtype}
    train_arrays = data.split("train")
    if args.subset:
        keep = []
        for source in sorted(set(train_arrays["source"])):
            keep += [m for m, s in enumerate(train_arrays["source"]) if s == source][: args.subset]
        train_arrays = _subset(train_arrays, sorted(keep))
    train = ConformerStore(train_arrays, capacity, conformers=args.conformers, **common)
    dev = ConformerStore(data.split("dev"), capacity, conformers=args.conformers, **common)
    d_train = DimerStores(
        dimers, "train", dimer_capacity, conformers=args.dimer_conformers, **common
    )
    d_dev = DimerStores(dimers, "dev", dimer_capacity, conformers=args.dimer_conformers, **common)

    torch.manual_seed(args.seed)
    coul = Fugue(SPEC, dtype=dtype, terms=0)
    init_report = None
    last = args.run_dir / "last.pt"
    resuming = args.resume and last.exists()
    if args.init is not None and not resuming:
        state = torch.load(args.init, map_location="cpu", weights_only=False)["model"]
        missing, unexpected = coul.load_state_dict(state, strict=False)
        stray = [k for k in missing if not k.startswith(NEW_MODULES)]
        if unexpected or stray:
            raise RuntimeError(f"--init does not fit: unexpected {unexpected}, missing {stray}")
        init_report = {"path": str(args.init), "new": sorted({k.split(".")[0] for k in missing})}
    pol = Fugue(SPEC, dtype=dtype, terms=1, share=coul)
    models = {"coul": coul.to(device), "pol": pol.to(device)}
    monomer_objective = {
        "coul": ConformerObjective(
            energy_scale=energy_scale,
            force_scale=force_scale,
            kT=args.kT,
            prior_weight=args.prior_weight,
        ),
        "pol": ConformerObjective(
            energy_scale=energy_scale,
            force_scale=force_scale,
            kT=args.kT,
            prior_weight=args.prior_weight,
            prior=POLAR_PRIOR,
        ),
    }
    dimer_objective = {
        "coul": InteractionObjective(
            energy_scale=dimer_scale, repulsive_decay=args.repulsive_decay
        ),
        "pol": InteractionObjective(
            energy_scale=dimer_scale,
            repulsive_decay=args.repulsive_decay,
            components=SAPT,
            component_weight=args.component_weight,
        ),
    }
    components = {"coul": {}, "pol": SAPT}
    optimizer = torch.optim.AdamW(coul.parameters(), lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(args.warmup * args.steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: schedule(s, args.steps, warmup)
    )
    sampler = MoleculeSampler(train.n_molecules, args.molecules, args.seed)
    dimer_sampler = MoleculeSampler(d_train.pair.n_molecules, args.dimer_molecules, args.seed + 2)
    conformer_stream = torch.Generator(device=device).manual_seed(args.seed + 1)

    def make_body(mode: str):
        model, mono, inter = models[mode], monomer_objective[mode], dimer_objective[mode]

        def body(batch, pair, first, second):
            loss_m, metrics = mono(model(batch))
            loss_d, metrics_d = inter(model.energy(pair), model.energy(first), model.energy(second))
            return loss_m + args.dimer_weight * loss_d, {**metrics, **metrics_d}

        return body

    # molix's Compiler, not bare torch.compile (the force seam needs trace_autograd_ops).
    compiler = Compiler(fullgraph=True, dynamic=False)
    wrap = (lambda f: f) if args.no_compile else compiler
    step_fns = {mode: wrap(make_body(mode)) for mode in MODES}
    evaluators = {mode: Evaluator(dev, wrap(models[mode]), args.molecules) for mode in MODES}
    dimer_evaluators = {
        mode: DimerEvaluator(
            d_dev, wrap(models[mode].energy), args.dimer_molecules, args.repulsive_decay
        )
        for mode in MODES
    }

    step, best = 0, float("inf")
    if resuming:
        state = torch.load(last, map_location="cpu", weights_only=False)
        coul.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        sampler.load_state_dict(state["sampler"])
        dimer_sampler.load_state_dict(state["dimer_sampler"])
        conformer_stream.set_state(state["conformer_stream"].cpu())
        torch.set_rng_state(state["torch_rng"])
        step, best = state["step"], state["best"]
    else:
        n_params = {n: sum(p.numel() for p in m.parameters()) for n, m in coul.named_children()}
        digest = hashlib.sha256(
            b"".join(p.detach().double().cpu().numpy().tobytes() for p in coul.parameters())
        ).hexdigest()
        _log(
            args.run_dir,
            {
                "event": "init",
                "args": {k: str(v) for k, v in vars(args).items()},
                "spec": SPEC.model_dump(),
                "init": init_report,
                "capacity": dataclasses.asdict(capacity),
                "dimer_capacity": dataclasses.asdict(dimer_capacity),
                "units": "errors meV / meV/Å; scales kcal/mol",
                "train_molecules": train.n_molecules,
                "train_dimers": d_train.pair.n_molecules,
                "setup_seconds": time.time() - started,
                "energy_scale": energy_scale,
                "force_scale": force_scale,
                "dimer_scale": dimer_scale,
                "parameters": n_params,
                "total_parameters": sum(n_params.values()),
                "init_sha256": digest,
                "data": data.metadata["coordinate"],
                "data_outputs": data.metadata["output_sha256"],
                "dimers": dimers.metadata["coordinate"],
                "dimer_outputs": dimers.metadata["output_sha256"],
                "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                "torch": torch.__version__,
            },
        )

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "model": coul.state_dict(),
                "spec": SPEC.model_dump(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "sampler": sampler.state_dict(),
                "dimer_sampler": dimer_sampler.state_dict(),
                "conformer_stream": conformer_stream.get_state(),
                "torch_rng": torch.get_rng_state(),
                "step": step,
                "best": best,
                "args": vars(args),
            },
            tmp,
        )
        tmp.replace(path)

    window_t, window_steps = time.time(), 0
    totals: dict[str, dict[str, torch.Tensor]] = {mode: {} for mode in MODES}
    while step < args.steps:
        mode = MODES[step % 2]
        model = models[mode]
        molecules = sampler.draw().to(device, non_blocking=True)
        local, live = train.sample_conformers(molecules, conformer_stream)
        batch = train.batch(molecules, local, live)
        d_mol = dimer_sampler.draw().to(device, non_blocking=True)
        d_local, d_live = d_train.pair.sample_conformers(d_mol, conformer_stream)
        pair, first, second = d_train.batches(d_mol, d_local, d_live)
        model.derivative.mark_leaves(batch)
        loss, metrics = step_fns[mode](batch, pair, first, second)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(coul.parameters(), args.clip)
        optimizer.step()
        scheduler.step()
        step += 1
        window_steps += 1
        bucket = totals[mode]
        for k, v in {**metrics, "loss": loss.detach(), "grad_norm": grad_norm.detach()}.items():
            bucket[k] = bucket.get(k, 0.0) + v
        if step % args.log_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.time() - window_t
            record: dict[str, float] = {}
            for m, values in totals.items():
                n_m = max(1, window_steps // 2)
                for k, v in values.items():
                    scale = (
                        MEV_PER_KCAL_MOL
                        if k in ERROR_KEYS or k.endswith(("_rmse", "_mae"))
                        else 1.0
                    )
                    record[f"{m}/{k}"] = scale * float(v) / n_m
            record.update(
                {
                    "step": step,
                    "epoch": sampler.epoch,
                    "dimer_epoch": dimer_sampler.epoch,
                    "lr": scheduler.get_last_lr()[0],
                    "steps_per_s": window_steps / elapsed,
                    "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9
                    if device.type == "cuda"
                    else 0.0,
                }
            )
            if not all(math.isfinite(v) for v in record.values() if isinstance(v, float)):
                _log(args.run_dir, {"event": "nonfinite", **record})
                raise FloatingPointError(f"non-finite training record at step {step}")
            _log(args.run_dir, {"event": "train", **record})
            window_t, window_steps = time.time(), 0
            totals = {m: {} for m in MODES}
        if step % args.eval_every == 0 or step == args.steps:
            t = time.time()
            metrics_dev: dict[str, float] = {}
            score = 0.0
            for m in MODES:
                mono = evaluators[m].run()
                inter = dimer_evaluators[m].run(components[m])
                score += (
                    0.3 * (mono["all/e_rmse"] / (MEV_PER_KCAL_MOL * energy_scale)) ** 2
                    + 0.7 * (mono["all/f_rmse"] / (MEV_PER_KCAL_MOL * force_scale)) ** 2
                    + (inter["dimer/weighted_rmse"] / (MEV_PER_KCAL_MOL * dimer_scale)) ** 2
                )
                metrics_dev.update({f"{m}/{k}": v for k, v in {**mono, **inter}.items()})
            improved = score < best
            if improved:
                best = score
                torch.save(
                    {
                        "model": coul.state_dict(),
                        "step": step,
                        "dev": metrics_dev,
                        "spec": SPEC.model_dump(),
                    },
                    args.run_dir / "best.pt",
                )
            _log(
                args.run_dir,
                {
                    "event": "eval",
                    "split": "dev",
                    "step": step,
                    "score": score,
                    "best": best,
                    "improved": improved,
                    "seconds": time.time() - t,
                    **metrics_dev,
                },
            )
            window_t = time.time()
        if step % args.ckpt_every == 0 or step == args.steps:
            save(last)
        if args.stop_after and step == args.stop_after:
            save(last)
            _log(args.run_dir, {"event": "stop", "step": step})
            break
        if time.time() - started > args.wall_seconds:
            save(last)
            _log(args.run_dir, {"event": "wall", "step": step})
            break
    if step >= args.steps:
        _log(args.run_dir, {"event": "done", "step": step, "best": best})


if __name__ == "__main__":
    main()
