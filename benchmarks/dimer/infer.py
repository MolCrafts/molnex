"""Compiled energy and forces for the two fixed-topology dimers.

:class:`DimerPotential` wraps one trained model. A call takes device
coordinates ``x (B, N, 3)`` [Å] of one system and returns ``E (B,)`` [eV] and
``F (B, N, 3)`` [eV/Å]. Each ``(system, batch size)`` is one static graph:
compiled once with :class:`molix.compile.Compiler` (no graph break) and, on
CUDA, replayed as a CUDA graph.

**Pair pruning.** The model sees every ordered intra-dimer pair, but a pair
beyond the cutoff contributes exactly zero (the envelope vanishes there). With
``prune > 0`` the graph keeps only ``capacity`` pair slots, filled by stable
compaction of the pairs inside the cutoff; empty slots carry a fixed
separation beyond the cutoff. ``capacity = B·mean + prune·std·sqrt(B)`` of the
in-cutoff pair count per frame of the *training* pool. The graph also returns
the true count: when it exceeds the capacity the call is repeated on the
unpruned graph, so the result is always exact; :attr:`fallbacks` counts those.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from data import SYSTEMS, Framer, load
from models import build

HERE = Path(__file__).parent


class Entry(torch.nn.Module):
    """``pos (B·N, 3) -> (E (B,), F (B·N, 3), pairs inside the cutoff)``.

    Args:
        model: Potential mapping a frame to ``graphs.energy`` / ``atoms.forces``.
        framer: Static all-pairs topology of one system.
        b: Batch size of this graph.
        r_max: Model cutoff [Å].
        cap: Pair slots kept; ``None`` keeps every pair.
    """

    def __init__(self, model, framer: Framer, b: int, r_max: float, cap: int | None = None):
        super().__init__()
        self.model = model
        self.r2 = r_max * r_max
        pair, batch, z, num = framer._static(b)
        for k, v in (("pair", pair), ("batch", batch), ("z", z), ("num", num)):
            self.register_buffer(k, v, persistent=False)
        self.register_buffer("frag", None if framer.frag is None else framer.frag.repeat(b), persistent=False)
        self.cap = pair.shape[0] if cap is None else cap
        self.register_buffer("arange", torch.arange(pair.shape[0], device=pair.device), persistent=False)
        self.register_buffer("far", torch.tensor([[2.0 * r_max, 0.0, 0.0]], device=pair.device), persistent=False)

    def forward(self, pos):
        pair = self.pair
        diff = pos[pair[:, 1]] - pos[pair[:, 0]]
        inside = pair.shape[0]
        if self.cap < pair.shape[0]:
            # Stable compaction: pair k inside the cutoff goes to slot rank(k).
            near = (diff.detach() ** 2).sum(-1) < self.r2
            rank = torch.cumsum(near, 0)
            inside = rank[-1]
            slot = torch.where(near, rank - 1, self.cap).clamp(max=self.cap)
            source = torch.full((self.cap + 1,), -1, dtype=torch.long, device=pos.device)
            source = source.scatter(0, slot, self.arange)[: self.cap]
            filled = source >= 0
            # An empty slot borrows the pair of its own index (spread over all
            # atoms, so no node's edge list grows long in the CSR kernels) and
            # a constant separation beyond the cutoff: an exact zero.
            source = torch.where(filled, source, self.arange[: self.cap])
            pair = pair[source]
            diff = torch.where(filled[:, None], diff[source], self.far)
        frame = TensorDict(
            atoms=TensorDict(Z=self.z, pos=pos, batch=self.batch, batch_size=[pos.shape[0]]),
            pairs=TensorDict(pair_index=pair, pair_diff=diff, pair_dist=diff.norm(dim=-1), batch_size=[pair.shape[0]]),
            graphs=TensorDict(num_atoms=self.num, batch_size=[self.num.shape[0]]),
            batch_size=[],
        )
        if self.frag is not None:
            frame["atoms", "frag"] = self.frag
        out = self.model(frame)
        return out["graphs", "energy"], out["atoms", "forces"], inside


def pair_stats(r_max: float) -> dict:
    """Mean / std of in-cutoff ordered pairs per frame, per system, on the training pool."""
    out = {}
    for s in SYSTEMS:
        x = torch.from_numpy(np.load(HERE / "pool" / f"train-{s}.npz")["x"][::8]).float()
        c = (torch.cdist(x, x) < r_max).sum((1, 2)).float() - x.shape[1]
        out[s] = (c.mean().item(), c.std().item())
    return out


class DimerPotential:
    """Energy and forces of the C1 / C5 dimers from one trained model.

    Args:
        model: The potential, already on its device, in eval mode.
        r_max: Its cutoff [Å].
        z: Atomic numbers per system, ``{1: (10,), 5: (12,)}``.
        compiled: Compile each graph (CUDA-graph replay on CUDA); eager otherwise.
        mode: Inductor mode on CUDA: ``"reduce-overhead"`` or ``"max-autotune"`` (both replay a CUDA graph;
            the second also tunes the kernels: about twice the throughput of the dense ``seam`` networks on an
            RTX 5090, for a longer compilation).
        typed: Species are chemical roles (``data.ROLES``), as the model was trained.
        prune: Capacity margin in standard deviations; ``0`` keeps every pair.
        stats: ``{system: (mean, std)}`` of in-cutoff pairs per frame; read
            from the training pool when omitted and ``prune > 0``.
    """

    def __init__(self, model, r_max: float, z: dict, *, compiled: bool = True, prune: float = 0.0, stats: dict | None = None, typed: bool = False, mode: str = "reduce-overhead"):
        self.model, self.r_max, self.compiled, self.prune = model, float(r_max), compiled, float(prune)
        self.mode = mode
        self.framer = {s: Framer(v, typed=typed) for s, v in z.items()}
        self.device = next(model.parameters()).device
        self.stats = stats if stats is not None or prune <= 0 else pair_stats(self.r_max)
        self._entries: dict = {}
        self.calls = 0
        self.fallbacks = 0

    @classmethod
    def load(cls, run: str, device="cuda", **kwargs) -> "DimerPotential":
        """From ``runs/<run>/ema.pt``."""
        ck = torch.load(HERE / "runs" / run / "ema.pt", map_location="cpu", weights_only=True)
        model = build(ck["model"], ck["cfg"], shift=ck["shift"], scale=ck["scale"])
        model.load_state_dict(ck["state"])
        model = model.to(device).eval().requires_grad_(False)
        z = {s: load("dev", s, device)["z"] for s in SYSTEMS}
        stats = None
        cached = HERE / "runs" / run / "pairs.json"
        if kwargs.get("prune", 0) > 0:
            if not cached.exists():
                cached.write_text(json.dumps(pair_stats(float(ck["cfg"].get("r_max", 5.0)))))
            stats = {int(k): tuple(v) for k, v in json.loads(cached.read_text()).items()}
        return cls(model, float(ck["cfg"].get("r_max", 5.0)), z, stats=stats, typed=ck["cfg"].get("roles", False), **kwargs)

    def capacity(self, s: int, b: int) -> int | None:
        """Pair slots of the pruned graph, or ``None`` when pruning saves nothing."""
        n = self.framer[s].n
        full = b * n * (n - 1)
        if self.prune <= 0:
            return None
        mean, std = self.stats[s]
        cap = int(b * mean + self.prune * std * b**0.5) + 1
        return cap if cap < full else None

    def _entry(self, s: int, b: int, cap: int | None):
        key = (s, b, cap)
        if key not in self._entries:
            fn = Entry(self.model, self.framer[s], b, self.r_max, cap)
            if self.compiled:
                from molix.compile import Compiler

                fn = Compiler(fullgraph=True, dynamic=False, mode=self.mode if self.device.type == "cuda" else None, donated_buffer=True)(fn)
            self._entries[key] = fn
        return self._entries[key]

    def __call__(self, s: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x (B, N, 3)`` of system ``s`` -> ``E (B,)``, ``F (B·N, 3)``.

        The outputs of a compiled graph are its replay buffers: valid until the
        next call with the same ``(system, B)``; clone to keep them.
        """
        b = x.shape[0]
        cap = self.capacity(s, b)
        with torch.no_grad():  # the derivative op differentiates inside; outputs come back detached
            # A live leaf made outside the compiled region is a graph input
            # (torch < 2.15 refuses to create one inside it).
            e, f, inside = self._entry(s, b, cap)(x.reshape(-1, 3).requires_grad_(True))
            self.calls += 1
            if cap is not None and int(inside) > cap:  # one scalar read back
                self.fallbacks += 1
                e, f, _ = self._entry(s, b, None)(x.reshape(-1, 3).requires_grad_(True))
        return e, f
