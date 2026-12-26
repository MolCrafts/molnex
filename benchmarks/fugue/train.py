"""Fugue training on GH200: from-scratch joint training, resumable, with dev evaluation.

    python benchmarks/fugue/train.py --run-dir runs/fugue/<name> --data fugue-open@1 [--resume]

Data: a MolHub Fugue derivation under ``$MOLHUB_HOME``
(``derived/molcrafts/<name>/<version>``: ``fugue-open@1`` for training,
``fugue-pretrial@1`` for the pre-trial); every split file is checked against
the SHA-256 its producer recorded. Only ``train`` is sampled; ``dev`` is
evaluated; the holdouts are never opened here (only their topology sizes enter
the shared batch capacity).

A step draws ``--molecules`` molecules (uniformly: one shuffled permutation of
the training molecules per epoch) and ``--conformers`` conformers of each,
runs the compiled forward + objective, one backward and one AdamW update.
Every ``--log-every`` steps a JSON line goes to ``<run-dir>/log.jsonl`` with
the loss terms (errors in meV and meV/Å), learning rate, gradient norm and compiled throughput
(molecules, conformers, atoms and steps per second, synchronised). Every
``--eval-every`` steps the dev split is evaluated at all its conformers and
the checkpoint with the lowest dev objective is kept as ``best.pt``.
``last.pt`` holds everything a resume needs (model, optimizer, scheduler,
sampler, every random stream, step); the run stops cleanly before
``--wall-seconds`` and a later ``--resume`` continues it.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from molix.compile import Compiler
from molix.core.losses.conformer import ConformerObjective
from molix.data.conformer_store import ConformerStore, StoreCapacity
from molix.units import units
from molzoo.fugue import Fugue, FugueSpec

#: Reporting unit: the data are kcal/mol and kcal/(mol·Å); every logged or reported
#: error is multiplied by this to read meV and meV/Å.
MEV_PER_KCAL_MOL = (1.0 * units.kilocalorie_per_mole).to("meV").value
#: Error columns of the objective's metrics, converted to meV / meV·Å⁻¹ when logged.
ERROR_KEYS = ("energy_mae", "energy_rmse", "force_mae", "force_rmse", "low_energy_force_rmse")


class AtomLabels:
    """Per-atom initial-guess parameters (AM1-BCC charges, GAFF2 σ / ε) keyed by molecule identity.

    Read from the ``--labels`` npz files of the third-party GAFF baseline
    (``identity``, ``atom_ptr``, ``charge`` e, ``sigma`` Å, ``epsilon``
    kcal/mol, in the dataset's atom order). A pretraining stage anchors to them;
    they are never a training label of the final model.
    """

    COLUMNS = {"charge": "am1bcc_charge", "sigma": "gaff2_sigma", "epsilon": "gaff2_epsilon"}

    def __init__(self, paths: list[Path]) -> None:
        self.rows: dict[str, dict[str, np.ndarray]] = {}
        for path in paths:
            # Each ``z[k]`` reads the whole member again, and a slice of it is a
            # view that keeps that copy alive: read every member once, copy rows.
            with np.load(path) as z:
                ptr, identities = z["atom_ptr"], z["identity"]
                columns = {k: z[k] for k in self.COLUMNS}
            for m, identity in enumerate(identities):
                a0, a1 = ptr[m], ptr[m + 1]
                self.rows[str(identity)] = {k: v[a0:a1].copy() for k, v in columns.items()}

    def attach(self, arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], float]:
        """*arrays* with the three per-atom columns, NaN where a molecule has no labels.

        A non-positive σ or ε (GAFF2's bare polar hydrogens) is no reference for
        a log-ratio prior and is NaN too. Returns the arrays and the fraction of
        their atoms with a finite charge.

        Raises:
            ValueError: A labelled molecule's atom count differs from the
                dataset's (the labels would be misaligned).
        """
        ptr = arrays["atom_ptr"]
        n = int(ptr[-1])
        out = {name: np.full(n, np.nan) for name in self.COLUMNS.values()}
        for m, identity in enumerate(arrays["identity"]):
            row = self.rows.get(str(identity))
            if row is None:
                continue
            a0, a1 = ptr[m], ptr[m + 1]
            if len(row["charge"]) != a1 - a0:
                raise ValueError(
                    f"{identity}: {len(row['charge'])} labelled atoms, {a1 - a0} in the data"
                )
            for key, name in self.COLUMNS.items():
                out[name][a0:a1] = row[key]
        for name in ("gaff2_sigma", "gaff2_epsilon"):
            out[name][~(out[name] > 0)] = np.nan
        coverage = float(np.isfinite(out["am1bcc_charge"]).mean()) if n else 0.0
        return {**arrays, **out}, coverage


class FugueData:
    """A MolHub Fugue derivation (``<name>@<version>``), verified against its own record.

    Attributes:
        splits: Every split the derivation wrote, ``train`` and ``dev`` first.
        holdouts: The splits that are neither ``train`` nor ``dev``.
    """

    def __init__(self, home: Path, coordinate: str) -> None:
        name, version = coordinate.split("@")
        self.root = home / "derived" / "molcrafts" / name / version
        self.metadata = json.loads((self.root / "metadata.json").read_text())
        self.splits = tuple(self.metadata["molecule_counts"])
        self.holdouts = tuple(s for s in self.splits if s not in ("train", "dev"))
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def split(self, name: str) -> dict[str, np.ndarray]:
        if name not in self._cache:
            path = self.root / f"{name}.npz"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            recorded = self.metadata["output_sha256"][path.name]
            if digest != recorded:
                raise RuntimeError(f"{path} hashes to {digest}, its record says {recorded}")
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            self._check_energy_spans(name, arrays)
            self._cache[name] = arrays
        return self._cache[name]

    #: kcal/mol. A molecule whose conformer energies span more than this mixes
    #: absolute references (fugue-themol@1: two iodine treatments, ~40,960 kcal/mol
    #: apart); the largest physical span in THEMol is about 115 kcal/mol.
    MAX_ENERGY_SPAN = 500.0

    def _check_energy_spans(self, name: str, arrays: dict[str, np.ndarray]) -> None:
        """Refuse a split in which a molecule's relative energies mix two energy zeros."""
        energy, ptr = arrays["energy"], arrays["conf_ptr"]
        low = np.minimum.reduceat(energy, ptr[:-1])
        high = np.maximum.reduceat(energy, ptr[:-1])
        bad = np.flatnonzero(high - low > self.MAX_ENERGY_SPAN)
        if len(bad):
            raise RuntimeError(
                f"{name}: {len(bad)} molecules span more than {self.MAX_ENERGY_SPAN} kcal/mol "
                f"(first: {[str(arrays['identity'][m]) for m in bad[:3]]}); their records do "
                "not share an energy zero"
            )

    def capacity(self) -> StoreCapacity:
        """Covers every split, so train, dev and holdout batches share one compiled shape.

        Only the topology counts of the holdouts are read (their atom, bond and
        pair capacities); no holdout label enters training or selection.
        """
        return StoreCapacity.covering(*(self.split(s) for s in self.splits))

    def scales(self) -> dict[str, tuple[float, float]]:
        """Per training source, ``(energy, force)`` scales from the training split only.

        The relative-energy RMS (each molecule centred on its mean) in kcal/mol
        and the force-component RMS in kcal/(mol·Å) of that source's molecules.
        """
        train = self.split("train")
        energy, source = train["energy"], train["source"]
        per_conf = np.diff(train["conf_ptr"])
        molecule = np.repeat(np.arange(len(per_conf)), per_conf)  # per conformer
        mean = np.bincount(molecule, weights=energy) / per_conf
        relative_sq = (energy - mean[molecule]) ** 2
        rows = np.repeat(np.arange(len(per_conf)), np.diff(train["position_ptr"]))  # per force row
        force_sq = (train["forces"] ** 2).sum(1)
        out = {}
        for name in sorted(set(source.tolist())):
            hit = source == name
            e = np.sqrt(relative_sq[hit[molecule]].mean())
            f = np.sqrt(force_sq[hit[rows]].mean() / 3.0)
            out[str(name)] = (float(e), float(f))
        return out

    def shared_scales(self) -> dict[str, tuple[float, float]]:
        """One ``(energy, force)`` scale for every training source: the RMS over all of train.

        With these, a meV of error weighs the same in every source; with
        :meth:`scales`, each source's errors are measured against its own spread
        (SPICE forces, RMS ~1000 meV/Å, then weigh ~1/128 of THEMol's per meV²).
        """
        train = self.split("train")
        energy = train["energy"]
        per_conf = np.diff(train["conf_ptr"])
        molecule = np.repeat(np.arange(len(per_conf)), per_conf)
        mean = np.bincount(molecule, weights=energy) / per_conf
        e = float(np.sqrt(((energy - mean[molecule]) ** 2).mean()))
        f = float(np.sqrt((train["forces"] ** 2).sum(1).mean() / 3.0))
        return {str(name): (e, f) for name in sorted(set(train["source"].tolist()))}

    @staticmethod
    def score(metrics: dict[str, float], scales: dict[str, tuple[float, float]]) -> float:
        """Mean over the training sources of ``0.3 (e/E_s)² + 0.7 (f/F_s)²`` on dev RMSEs."""
        return float(
            np.mean(
                [
                    0.3 * (metrics[f"{s}/e_rmse"] / (MEV_PER_KCAL_MOL * e)) ** 2
                    + 0.7 * (metrics[f"{s}/f_rmse"] / (MEV_PER_KCAL_MOL * f)) ** 2
                    for s, (e, f) in scales.items()
                ]
            )
        )


class MoleculeSampler:
    """Uniform over molecules: each epoch is one shuffled permutation of the training split."""

    def __init__(self, n_molecules: int, molecules: int, seed: int) -> None:
        self.n, self.B = n_molecules, molecules
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(self.n, generator=self.generator)
        self.cursor = 0
        self.epoch = 0

    def draw(self) -> torch.Tensor:
        take, need = [], self.B
        while need:
            if self.cursor == self.n:
                self.order = torch.randperm(self.n, generator=self.generator)
                self.cursor = 0
                self.epoch += 1
            k = min(need, self.n - self.cursor)
            take.append(self.order[self.cursor : self.cursor + k])
            self.cursor += k
            need -= k
        return torch.cat(take)

    def state_dict(self) -> dict:
        return {
            "generator": self.generator.get_state(),
            "order": self.order,
            "cursor": self.cursor,
            "epoch": self.epoch,
        }

    def load_state_dict(self, state: dict) -> None:
        self.generator.set_state(state["generator"])
        self.order, self.cursor, self.epoch = state["order"], state["cursor"], state["epoch"]


class MixSampler:
    """Fixed per-step quotas per source: each step draws ``quota_s`` molecules of source ``s``.

    The quotas are ``B · ratio_s`` rounded by largest remainder (each source with a
    positive ratio at least one, a zero ratio drawing none); every source walks its
    own shuffled permutation (:class:`MoleculeSampler`), so a small source repeats
    sooner than a large one.
    """

    def __init__(
        self, source: np.ndarray, ratios: dict[str, float], molecules: int, seed: int
    ) -> None:
        names = sorted(ratios)
        missing = [n for n in names if not (source == n).any()]
        if missing or set(source.tolist()) - set(names):
            raise ValueError(
                f"--mix must name every training source exactly: missing in data {missing}, "
                f"unnamed {sorted(set(source.tolist()) - set(names))}"
            )
        names = [n for n in names if ratios[n] > 0.0]  # a zero ratio leaves a source out
        total = sum(ratios[n] for n in names)
        exact = {n: molecules * ratios[n] / total for n in names}
        quota = {n: max(1, int(exact[n])) for n in names}
        for n in sorted(names, key=lambda n: exact[n] - int(exact[n]), reverse=True):
            if sum(quota.values()) >= molecules:
                break
            quota[n] += 1
        if sum(quota.values()) != molecules:
            raise ValueError(f"quotas {quota} do not sum to {molecules}")
        self.quota = quota
        self.members = {n: torch.as_tensor(np.flatnonzero(source == n)) for n in names}
        self.samplers = {
            n: MoleculeSampler(len(self.members[n]), quota[n], seed + i)
            for i, n in enumerate(names)
        }

    @property
    def epoch(self) -> dict[str, int]:
        return {n: s.epoch for n, s in self.samplers.items()}

    def draw(self) -> torch.Tensor:
        return torch.cat([self.members[n][s.draw()] for n, s in self.samplers.items()])

    def state_dict(self) -> dict:
        return {n: s.state_dict() for n, s in self.samplers.items()}

    def load_state_dict(self, state: dict) -> None:
        for n, s in self.samplers.items():
            s.load_state_dict(state[n])


class Evaluator:
    """Every conformer of every molecule of a split, in windows of K; per-molecule metrics."""

    def __init__(self, store: ConformerStore, forward, molecules: int) -> None:
        self.store = store
        self.forward = forward
        self.B = molecules

    def rows(self) -> list[dict]:
        """Per molecule: relative-energy MAE / RMSE (meV) and force MAE / RMSE (meV/Å), source."""
        store, K, B = self.store, self.store.K, self.B
        n = store.n_molecules
        dev = store.device
        energy_pred = torch.zeros(int(store.conformer_count.sum()), dtype=torch.float64, device=dev)
        f_sq = torch.zeros_like(energy_pred)
        f_abs = torch.zeros_like(energy_pred)
        mu_sq = torch.full_like(energy_pred, float("nan"))  # NaN: no label or an ion
        widest = int(store.conformer_count.max())
        for start in range(0, n, B):
            molecules = torch.arange(start, start + B, device=dev) % n
            real = torch.arange(start, start + B, device=dev) < n
            for c0 in range(0, widest, K):
                local = c0 + torch.arange(K, device=dev)[None].expand(B, K)
                count = store.conformer_count[molecules][:, None]
                live = (local < count) & real[:, None]
                local = torch.where(local < count, local, local % count)
                batch = store.batch(molecules, local, live)
                with torch.no_grad():
                    out = self.forward(batch)
                index = (store.conformer_offset[molecules][:, None] + local)[live]
                energy_pred[index] = out["graphs", "energy"].view(B, K)[live].double()
                mask = out["atoms", "mask"].view(B, K, -1).double()
                err = (
                    (out["atoms", "forces"] - out["atoms", "forces_ref"]).view(B, K, -1, 3).double()
                )
                n_atoms = mask.sum(-1).clamp_min(1.0)
                f_sq[index] = ((err.square().sum(-1) * mask).sum(-1) / (3 * n_atoms))[live]
                f_abs[index] = ((err.abs().sum(-1) * mask).sum(-1) / (3 * n_atoms))[live]
                q = out["topology", "atoms", "charge"].view(B, -1).double()
                q = q * out["topology", "atoms", "mask"].view(B, -1).double()
                pos = out["atoms", "pos"].view(B, K, -1, 3).double()
                mu = torch.einsum("ba,bkax->bkx", q, pos)
                mu_ref = out["graphs", "dipole_ref"].view(B, K, 3).double()
                mu_err = (mu - mu_ref).square().sum(-1)
                ion = (q.sum(1).abs() >= 1e-3)[:, None].expand(B, K)
                mu_sq[index] = torch.where(ion, float("nan"), mu_err)[live]
        self.energy_pred = energy_pred  # per conformer, kcal/mol; read by diagnostics
        mu_sq = mu_sq.cpu().numpy()
        offset = store.conformer_offset.tolist()
        count = store.conformer_count.tolist()
        ref = store.energy
        rows = []
        for m in range(n):
            sl = slice(offset[m], offset[m] + count[m])
            dp = energy_pred[sl] - energy_pred[sl].mean()
            dr = ref[sl] - ref[sl].mean()
            rows.append(
                {
                    "molecule": m,
                    "source": store.source_names[m],
                    "conformers": count[m],
                    "e_mae": MEV_PER_KCAL_MOL * float((dp - dr).abs().mean()),
                    "e_rmse": MEV_PER_KCAL_MOL * float((dp - dr).square().mean().sqrt()),
                    "f_mae": MEV_PER_KCAL_MOL * float(f_abs[sl].mean()),
                    "f_rmse": MEV_PER_KCAL_MOL * float(f_sq[sl].mean().sqrt()),
                    # e·Å; NaN for a molecule without dipole labels or with a net charge.
                    "mu_rmse": float(np.sqrt(mu_sq[sl].mean())),
                }
            )
        return rows

    @staticmethod
    def aggregate(rows: list[dict], group: str = "source") -> dict[str, float]:
        """Per-*group* means over molecules, their mean (``mean/``), the pooled mean (``all/``).

        ``<key>`` is the mean of the per-molecule RMSEs. ``<key>_pooled`` is
        ``sqrt(mean of per-molecule MSE)``, the definition the training metrics
        use (:class:`molix.core.losses.ConformerObjective`), so train and dev
        compare only through the ``_pooled`` columns.
        """
        metrics: dict[str, float] = {}
        groups = sorted({r[group] for r in rows})
        for g in groups:
            pick = [r for r in rows if r[group] == g]
            for key in ("e_mae", "e_rmse", "f_mae", "f_rmse"):
                metrics[f"{g}/{key}"] = float(np.mean([r[key] for r in pick]))
            for key in ("e_rmse", "f_rmse"):
                metrics[f"{g}/{key}_pooled"] = float(np.sqrt(np.mean([r[key] ** 2 for r in pick])))
            metrics[f"{g}/molecules"] = float(len(pick))
            mu = [r["mu_rmse"] for r in pick if "mu_rmse" in r and math.isfinite(r["mu_rmse"])]
            if mu:
                metrics[f"{g}/mu_rmse"] = float(np.mean(mu))
        for key in ("e_mae", "e_rmse", "f_mae", "f_rmse"):
            metrics[f"mean/{key}"] = float(np.mean([metrics[f"{g}/{key}"] for g in groups]))
            metrics[f"all/{key}"] = float(np.mean([r[key] for r in rows]))
        for key in ("e_rmse", "f_rmse"):
            metrics[f"all/{key}_pooled"] = float(np.sqrt(np.mean([r[key] ** 2 for r in rows])))
        return metrics

    def run(self) -> dict[str, float]:
        return self.aggregate(self.rows())


def schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data", default="fugue-open@1", help="MolHub derivation <name>@<version>")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--molecules", type=int, default=96)
    p.add_argument("--conformers", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--kT", type=float, default=2.5)
    p.add_argument("--prior-weight", type=float, default=1e-3)
    p.add_argument(
        "--dipole-weight", type=float, default=0.0, help="weight of the dipole term; 0 = off"
    )
    p.add_argument("--dipole-scale", type=float, default=0.1, help="e·Å that weighs one")
    p.add_argument(
        "--atom-labels",
        type=Path,
        nargs="*",
        default=[],
        help="Initial-guess npz files (AM1-BCC q, GAFF2 σ/ε) a pretraining stage anchors to.",
    )
    p.add_argument(
        "--charge-anchor-weight", type=float, default=0.0, help="weight of q→AM1-BCC; 0 = off"
    )
    p.add_argument("--charge-anchor-scale", type=float, default=0.1, help="e that weighs one")
    p.add_argument(
        "--lj-anchor",
        action="store_true",
        help="The σ/ε prior pulls to each atom's GAFF2 values instead of the element references.",
    )
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--wall-seconds", type=float, default=1e9)
    p.add_argument(
        "--stop-after", type=int, default=0, help="Save and stop after this step (resume tests)."
    )
    p.add_argument(
        "--subset", type=int, default=0, help="Overfit: train on this many molecules per source."
    )
    p.add_argument(
        "--mix",
        default="",
        help="Per-step source ratios, e.g. themol=0.6,spice-pubchem=0.3,...; default uniform "
        "over molecules.",
    )
    p.add_argument("--init", type=Path, default=None, help="Warm start: a checkpoint's model.")
    p.add_argument(
        "--scale",
        default="per-source",
        choices=("per-source", "shared", "geometric"),
        help="Loss and selection scales: each source's own spread, one RMS over all of train, "
        "or their geometric mean per source.",
    )
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    args = p.parse_args()

    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    data = FugueData(Path(os.environ["MOLHUB_HOME"]), args.data)
    capacity = data.capacity()
    own, shared = data.scales(), data.shared_scales()
    scales = {
        "per-source": own,
        "shared": shared,
        "geometric": {
            s: (math.sqrt(own[s][0] * shared[s][0]), math.sqrt(own[s][1] * shared[s][1]))
            for s in own
        },
    }[args.scale]
    train_arrays = data.split("train")
    if args.subset:
        keep = []
        for source in sorted(set(train_arrays["source"])):
            keep += [m for m, s in enumerate(train_arrays["source"]) if s == source][: args.subset]
        train_arrays = _subset(train_arrays, sorted(keep))
    atom_labels: tuple[str, ...] = ()
    if args.atom_labels:
        train_arrays, coverage = AtomLabels(args.atom_labels).attach(train_arrays)
        atom_labels = tuple(AtomLabels.COLUMNS.values())
        _log(args.run_dir, {"atom_label_coverage": coverage})
    elif args.charge_anchor_weight > 0 or args.lj_anchor:
        raise SystemExit("--charge-anchor-weight / --lj-anchor need --atom-labels")
    train = ConformerStore(
        train_arrays,
        capacity,
        conformers=args.conformers,
        device=device,
        dtype=dtype,
        atom_labels=atom_labels,
    )
    dev = ConformerStore(
        data.split("dev"), capacity, conformers=args.conformers, device=device, dtype=dtype
    )

    torch.manual_seed(args.seed)
    model = Fugue(FugueSpec(), dtype=dtype).to(device)
    objective = ConformerObjective(
        energy_scale=[scales[s][0] for s in train.sources],
        force_scale=[scales[s][1] for s in train.sources],
        kT=args.kT,
        prior_weight=args.prior_weight,
        prior=(("sigma", "gaff2_sigma"), ("epsilon", "gaff2_epsilon"))
        if args.lj_anchor
        else (("sigma", "sigma_ref"), ("epsilon", "epsilon_ref")),
        dipole_weight=args.dipole_weight,
        dipole_scale=args.dipole_scale,
        charge_anchor_weight=args.charge_anchor_weight,
        charge_anchor_scale=args.charge_anchor_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(args.warmup * args.steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: schedule(s, args.steps, warmup)
    )
    if args.mix:
        ratios = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
        sampler = MixSampler(np.asarray(train.source_names), ratios, args.molecules, args.seed)
    else:
        sampler = MoleculeSampler(train.n_molecules, args.molecules, args.seed)
    conformer_stream = torch.Generator(device=device).manual_seed(args.seed + 1)

    def body(batch):
        out = model(batch)
        loss, metrics = objective(out)
        return loss, metrics

    # molix's Compiler, not bare torch.compile: it turns on dynamo's
    # trace_autograd_ops, without which the force seam (autograd.grad) breaks.
    compiler = Compiler(fullgraph=True, dynamic=False)
    step_fn = body if args.no_compile else compiler(body)
    eval_fn = model if args.no_compile else compiler(model)
    evaluator = Evaluator(dev, eval_fn, args.molecules)

    step, best = 0, float("inf")
    last = args.run_dir / "last.pt"
    if args.resume and last.exists():
        # On the CPU: the sampler's and the process's RNG states must stay CPU
        # ByteTensors; load_state_dict moves model and optimiser state to the
        # parameters' device.
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        sampler.load_state_dict(state["sampler"])
        conformer_stream.set_state(state["conformer_stream"].cpu())
        torch.set_rng_state(state["torch_rng"])
        step, best = state["step"], state["best"]
    else:
        if args.init is not None:
            model.load_state_dict(
                torch.load(args.init, map_location=device, weights_only=True)["model"]
            )
        n_params = {
            name: sum(p.numel() for p in mod.parameters()) for name, mod in model.named_children()
        }
        digest = hashlib.sha256(
            b"".join(p.detach().double().cpu().numpy().tobytes() for p in model.parameters())
        ).hexdigest()
        _log(
            args.run_dir,
            {
                "event": "init",
                "args": {k: str(v) for k, v in vars(args).items()},
                "capacity": dataclasses.asdict(capacity),
                "units": "errors meV (relative energy per molecule), meV/Å; scales kcal/mol",
                "train_molecules": train.n_molecules,
                "setup_seconds": time.time() - started,
                "scales": scales,
                "quota": sampler.quota if args.mix else None,
                "init": str(args.init) if args.init else None,
                "parameters": n_params,
                "total_parameters": sum(n_params.values()),
                "init_sha256": digest,
                "data": data.metadata["coordinate"],
                "data_outputs": data.metadata["output_sha256"],
                "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                "torch": torch.__version__,
            },
        )

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "sampler": sampler.state_dict(),
                "conformer_stream": conformer_stream.get_state(),
                "torch_rng": torch.get_rng_state(),
                "step": step,
                "best": best,
                "args": vars(args),
            },
            tmp,
        )
        tmp.replace(path)

    window_t, window_steps, totals = time.time(), 0, {}
    while step < args.steps:
        molecules = sampler.draw().to(device, non_blocking=True)
        local, live = train.sample_conformers(molecules, conformer_stream)
        batch = train.batch(molecules, local, live)
        model.derivative.mark_leaves(batch)
        loss, metrics = step_fn(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        scheduler.step()
        step += 1
        window_steps += 1
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v
        totals["loss"] = totals.get("loss", 0.0) + loss.detach()
        totals["grad_norm"] = totals.get("grad_norm", 0.0) + grad_norm.detach()
        if step % args.log_every == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.time() - window_t
            live_conf = float(live.sum())
            live_atoms = float(batch["atoms", "mask"].sum())
            record = {k: float(v) / window_steps for k, v in totals.items()}
            for key in ERROR_KEYS:
                record[key] *= MEV_PER_KCAL_MOL
            record["epoch"] = sampler.epoch
            record.update(
                {
                    "step": step,
                    "lr": scheduler.get_last_lr()[0],
                    "steps_per_s": window_steps / elapsed,
                    "molecules_per_s": window_steps * args.molecules / elapsed,
                    "conformers_per_s": window_steps * live_conf / elapsed,
                    "atoms_per_s": window_steps * live_atoms / elapsed,
                    "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9
                    if device.type == "cuda"
                    else 0.0,
                }
            )
            if not all(math.isfinite(v) for v in record.values() if isinstance(v, float)):
                _log(args.run_dir, {"event": "nonfinite", **record})
                raise FloatingPointError(f"non-finite training record at step {step}")
            _log(args.run_dir, {"event": "train", **record})
            window_t, window_steps, totals = time.time(), 0, {}
        if step % args.eval_every == 0 or step == args.steps:
            t = time.time()
            metrics_dev = evaluator.run()
            score = FugueData.score(metrics_dev, scales)
            improved = score < best
            if improved:
                best = score
                torch.save(
                    {
                        "model": model.state_dict(),
                        "step": step,
                        "dev": metrics_dev,
                        "spec": FugueSpec().model_dump(),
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


def _subset(arrays: dict[str, np.ndarray], molecules: list[int]) -> dict[str, np.ndarray]:
    """The CSR arrays of *molecules* only."""
    out: dict[str, list] = {k: [] for k in arrays}
    ptr_of = {
        "atom_ptr": (
            "numbers",
            "formal_charge",
            "ring_connectivity",
            "min_ring_size",
            "equi_index",
        ),
        "bond_ptr": ("bonds", "bond_type", "in_ring"),
        "angle_ptr": ("angles",),
        "proper_ptr": ("propers", "proper_linear"),
        "improper_ptr": ("impropers",),
        "conf_ptr": ("energy", "dipole"),
        "position_ptr": ("positions", "forces"),
    }
    result: dict[str, np.ndarray] = {}
    for key in ("identity", "scaffold", "source"):
        result[key] = arrays[key][molecules]
    for ptr, columns in ptr_of.items():
        p = arrays[ptr]
        sizes = [p[m + 1] - p[m] for m in molecules]
        result[ptr] = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        for column in columns:
            result[column] = np.concatenate([arrays[column][p[m] : p[m + 1]] for m in molecules])
    del out
    return result


def _log(run_dir: Path, record: dict) -> None:
    record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with (run_dir / "log.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
