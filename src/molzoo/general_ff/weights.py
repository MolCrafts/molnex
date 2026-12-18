"""Load only active element shards and authenticated R137, 140 and 144 tensors."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from .assets import INDEX, PROFILES
from .encoder import PointEncoder
from .readout import Heads, Readout
from .validation import ELEMENTS, read, require

NODE = "core.encoder.node.weight"


def _verified(path: Path, token: str) -> io.BytesIO:
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == token, f"Changed {path}")
    return io.BytesIO(raw)


def load_shards(weights: Path, filenames) -> dict[str, dict[str, np.ndarray]]:
    """Verify each requested archive once, before NumPy decodes its tensors."""
    path = Path(weights)
    index = read(path / "index.json", INDEX)
    result = {}
    for key in dict.fromkeys(filenames):
        require(key in index["shards"], "Unknown weight shard")
        desc = index["shards"][key]
        with np.load(_verified(path / key, desc["hash"]), allow_pickle=False) as shard:
            arrays = dict(shard.items())
        require(
            sum(a.size for a in arrays.values()) == desc["slots"]
            and all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values()),
            "Invalid encoder tensor",
        )
        result[key] = arrays
    return result


def assemble_encoder(shards, elements: tuple[int, ...]) -> PointEncoder:
    """Put selected one-hot columns before the shared descriptor columns."""
    state = dict(shards["core.npz"])
    columns = [shards[f"z{z}.npz"][NODE] for z in elements]
    state[NODE] = np.concatenate((*columns, state[NODE]), axis=1)
    context = "context.npz" in shards
    if context:
        state.update(shards["context.npz"])
    tensors = {name: torch.from_numpy(arr) for name, arr in state.items()}
    return PointEncoder(elements, tensors, with_context=context)


def load_encoder(weights: Path, elements=ELEMENTS) -> PointEncoder:
    """Build the effective-point network without a teacher or unused multipole shards."""
    requested = tuple(elements)
    require(
        requested and all(type(z) is int and z in ELEMENTS for z in requested),
        "Unsupported element set",
    )
    selected = tuple(sorted(set(requested)))
    files = ("core.npz", "context.npz", *(f"z{z}.npz" for z in selected))
    return assemble_encoder(load_shards(weights, files), selected)


def _network(path: Path, stamp: str) -> Readout:
    record = torch.load(_verified(path, stamp), weights_only=True, map_location="cpu")
    state = record["network"]
    require(
        record["config"]["width"] == 64
        and all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in state.values()),
        "Invalid valence tensors",
    )
    # Loading a table must not disturb a training caller's global RNG stream.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        net = Readout()
    net.load_state_dict(state, strict=True, assign=True)
    return net.eval().requires_grad_(False)


def load_readouts(folder: Path, readout: str, *, cache: dict | None = None):
    """Share network objects within a compiler session, never across unrelated roots."""
    require(isinstance(readout, str) and readout in PROFILES, "Invalid readout")
    folder = Path(folder).resolve()
    name, stamp = PROFILES[readout]
    proof = read(folder / name, stamp)
    if cache is None:
        cache = {}

    def get(filename):
        key = (folder / filename, proof["models"][filename])
        if key not in cache:
            cache[key] = _network(*key)
        return cache[key]

    primary = get("primary.pt")
    if readout == "joint":
        heads = Heads(primary, get("late.pt"), proof["fractions"]["primary.pt"])
    else:
        heads = Heads(primary)
    return heads, proof["settings"], stamp
