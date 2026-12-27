"""Small CPU fits of the bonded readout. The encoder and nonbonded terms stay fixed.

Construct Trainer(samples) for a seeded model or Trainer(samples, model) to
start with a private copy of a supplied Readout. The full set of prepacked
batches must fit in RAM. No trajectories or labels enter the checkpoint.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import training
from .precision import full_precision
from .readout import Readout
from .validation import encode, require

SCHEMA = "molzoo.general_ff.fit.v1"


@dataclass(frozen=True, slots=True)
class Config:
    """R140 objective and AdamW settings, with a fixed learning rate for small fits."""

    seed: int = 140
    batch_size: int = 64
    gram_block_size: int = 4
    learning_rate: float = 0.0018
    weight_decay: float = 0.0002
    clip: float = 8.0
    weight: float = 1.55
    penalty: float = 0.04
    scale: float = 5.0

    def __post_init__(self):
        require(type(self.seed) is int and 0 <= self.seed < 2**63, "Invalid seed")
        require(
            all(type(n) is int and n > 0 for n in (self.batch_size, self.gram_block_size)),
            "Invalid batch settings",
        )
        require(
            np.isfinite((self.learning_rate, self.weight_decay, self.clip)).all()
            and self.learning_rate > 0
            and self.weight_decay >= 0
            and self.clip > 0,
            "Invalid optimizer settings",
        )


def _fingerprint(db):
    digest = hashlib.sha256()
    for sample in db.samples:
        digest.update(encode(sample.atoms))
        for a in (*sample.inputs, sample.upper, sample.energy, sample.keep):
            digest.update(encode((a.dtype.str, a.shape)))
            digest.update(np.ascontiguousarray(a))
    return digest.hexdigest()


def _new(seed, width=64, dtype=torch.float32):
    # Keep the caller's CPU RNG stream independent from model initialization.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return Readout(width, dtype=dtype)


def _restore(path: str | Path):
    """Read a local, weights-only checkpoint and check its architecture and precision."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError) as exc:
        raise ValueError("Cannot decode local readout checkpoint") from exc
    require(
        type(state) is dict
        and state.get("schema") == SCHEMA
        and type(state.get("steps")) is int
        and state["steps"] >= 0,
        "Invalid checkpoint",
    )
    config = Config(**state["config"])
    tensors = state["model"]
    local = tensors["local.weight"]
    require(
        isinstance(local, torch.Tensor)
        and local.ndim == 2
        and local.shape[1] == 25
        and local.dtype in (torch.float32, torch.float64)
        and all(isinstance(t, torch.Tensor) and t.dtype == local.dtype for t in tensors.values()),
        "Invalid checkpoint tensors",
    )
    # Create an empty model on the meta device. A malformed width cannot cause
    # a large CPU allocation before the other tensor shapes have been checked.
    with torch.device("meta"):
        model = Readout(len(local), dtype=local.dtype)
    try:
        model.load_state_dict(tensors, strict=True, assign=True)
    except RuntimeError as exc:
        raise ValueError("Incompatible readout checkpoint") from exc
    require(all(torch.isfinite(t).all() for t in tensors.values()), "Nonfinite readout")
    return state, model, config


def load_readout(path: str | Path) -> Readout:
    """Load an experimental readout for inference without revisiting its training set."""
    _, model, _ = _restore(path)
    return model.eval().requires_grad_(False)


def _validate_optimizer(data, optimizer, steps):
    """Check every AdamW slot before PyTorch can silently initialize a missing one."""
    groups = optimizer.state_dict()["param_groups"]
    problem = "Invalid optimizer checkpoint"
    require(
        isinstance(data, dict)
        and data.get("param_groups") == groups
        and isinstance(data.get("state"), dict),
        problem,
    )
    slots = data["state"]
    keys = groups[0]["params"]
    require(set(slots) == (set(keys) if steps else set()), problem)
    if not steps:
        return
    for key, param in zip(keys, optimizer.param_groups[0]["params"], strict=True):
        row = slots[key]
        require(
            isinstance(row, dict)
            and set(row) == {"step", "exp_avg", "exp_avg_sq"}
            and isinstance(row["step"], torch.Tensor)
            and row["step"].ndim == 0
            and row["step"].item() == steps
            and all(
                isinstance(t, torch.Tensor) and t.shape == param.shape and t.dtype == param.dtype
                for t in (row["exp_avg"], row["exp_avg_sq"])
            )
            and torch.all(row["exp_avg_sq"] >= 0),
            problem,
        )


class Trainer:
    """One deterministic epoch order per seed and epoch, independent of global RNGs.

    Accept one Sample, a sequence of samples, Records, or the ordered mapping
    returned by Parameterizer.training_samples().
    """

    def __init__(self, samples, model: Readout | None = None, *, config: Config = Config()):
        require(isinstance(config, Config), "Invalid training configuration")
        if isinstance(samples, training.Sample):
            samples = [samples]
        elif isinstance(samples, Mapping):
            samples = samples.values()
        db = samples if isinstance(samples, training.Records) else training.Records(samples)
        require(db.samples, "Supply training samples")
        require(model is None or type(model) is Readout, "Expected a Readout")
        self.config = config
        self.model = _new(config.seed) if model is None else deepcopy(model).cpu()
        dtypes = {v.dtype for v in self.model.state_dict().values()}
        require(dtypes in ({torch.float32}, {torch.float64}), "Expected FP32 or FP64 readout")
        self.model.requires_grad_(True).train()
        self._loss = training.Loss(self.model, config.weight, config.penalty, config.scale)
        self._optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.90, 0.97),
            eps=1e-7,
        )
        self.steps = 0
        self._check()
        self._digest = _fingerprint(db)
        self._batches = [
            training.Batch(
                db,
                ids,
                dtype=self.model.local.weight.dtype,
                gram_block_size=config.gram_block_size,
            )
            for ids in training.blocks(db, config.batch_size)
        ]

    def _check(self):
        state = self._optimizer.state
        require(
            all(torch.isfinite(v).all() for v in self.model.state_dict().values())
            and all(torch.isfinite(v).all() for row in state.values() for v in row.values()),
            "Nonfinite model or optimizer state",
        )

    def step(self) -> dict:
        """Take one step and report pre-update metrics, including the unclipped gradient norm.

        RMSEs are means of the per-molecule RMSEs for Cartesian force components
        in kcal/(mol Å) and mean-centered energies in kcal/mol. Loss is the
        configured robust composite objective including the activation penalty.
        """
        with full_precision(self.model.local.weight.dtype):
            return self._update()

    def _update(self):
        epoch, index = divmod(self.steps, len(self._batches))
        order = np.random.default_rng(self.config.seed + epoch + 1).permutation(len(self._batches))
        batch = self._batches[order[index]]
        self._optimizer.zero_grad(set_to_none=True)
        loss, force, energy, reg = self._loss(batch.inputs, *batch.stats)
        require(
            all(torch.isfinite(t).all() for t in (loss, force, energy, reg))
            and force.min() > -0.01
            and energy.min() >= 0,
            "Nonfinite or invalid objective",
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.clip,
            error_if_nonfinite=True,
        )
        self._optimizer.step()
        self._check()
        self.steps += 1
        return dict(
            step=self.steps,
            epoch=epoch + 1,
            molecules=batch.molecules,
            loss=float(loss.detach()),
            regularizer=float(reg.detach()),
            grad_norm=float(norm),
            force_rmse=float(force.detach().clamp_min(0).sqrt().mean()),
            energy_rmse=float(energy.detach().sqrt().mean()),
            learning_rate=self.config.learning_rate,
        )

    def save(self, path: str | Path) -> None:
        """Atomically publish a new checkpoint while leaving existing paths untouched."""
        self._check()
        payload = dict(
            schema=SCHEMA,
            samples_sha256=self._digest,
            steps=self.steps,
            config=asdict(self.config),
            model=self.model.state_dict(),
            optimizer=self._optimizer.state_dict(),
        )
        path = Path(path)
        with TemporaryDirectory(dir=path.parent) as work:
            pending = Path(work) / "checkpoint.pt"
            torch.save(payload, pending)
            os.link(pending, path)

    @classmethod
    def resume(cls, path: str | Path, samples) -> Trainer:
        """Rebuild the same batches, requiring identical sample content and ordering."""
        state, model, config = _restore(path)
        result = cls(samples, model, config=config)
        require(state["samples_sha256"] == result._digest, "Training samples changed")
        optimizer = state["optimizer"]
        _validate_optimizer(optimizer, result._optimizer, state["steps"])
        result._optimizer.load_state_dict(optimizer)
        result.steps = state["steps"]
        result._check()
        return result
