"""Stage verified MolPy training tensors once for lossless bulk transfer."""

from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from large_data import COUNT, AllData, verified
from train_scale import TRAINING as NATIVE_TRAINING
from train_scale import settings

from density_batches import epoch, plan
from packed import offsets, sha
from production import geometry
from train import read_json, save_json

TRAINING = "f862f95b3f4e9d505c159fe7cb31fa2a924638d864e610c8fa58a925d756139c"
EXTRA = ("sizes", "held", "train")
UNUSED = ("rhs", "volume", "const", "dipole")
TOTALS = [75527775, 78262433]
NATIVE_TOTALS = [68079069, 70769225]
CHUNK = 64 * 2**20


def split_shape(training):
    """Keep each manifest bound to its own population, holdout and topology totals."""
    if training == TRAINING:
        return COUNT, 14450, TOTALS
    if training == NATIVE_TRAINING:
        from native_split import COUNT as native_count

        from train_expanded import HELD_COUNT

        return native_count, HELD_COUNT, NATIVE_TOTALS
    raise ValueError("Unregistered training manifest")


def put(folder, key, arr):
    digest = hashlib.sha256()
    path = folder / (key + ".bin")
    raw = memoryview(np.ascontiguousarray(arr)).cast("B")
    with path.open("wb") as f:
        for a in range(0, len(raw), CHUNK):
            piece = raw[a : a + CHUNK]
            digest.update(piece)
            if f.write(piece) != len(piece):
                raise OSError(path)
    return dict(shape=arr.shape, dtype=arr.dtype.str, sha256=digest.hexdigest(), bytes=len(raw))


def take(folder, name, spec, device):
    path = folder / (name + ".bin")
    if not name.isidentifier() or path.stat().st_size != spec["bytes"]:
        raise ValueError(path)
    dtype = np.dtype(spec["dtype"])
    if dtype.hasobject or not dtype.isnative:
        raise ValueError(dtype)
    shape = spec["shape"]
    size = int(np.prod(shape))
    tensor = torch.empty(
        size, dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype, device=device
    )
    digest = hashlib.sha256()
    buf = bytearray(min(CHUNK, spec["bytes"]))
    start = 0
    with path.open("rb") as f:
        while (n := f.readinto(buf)) > 0:
            piece = memoryview(buf)[:n]
            digest.update(piece)
            src = torch.from_numpy(np.frombuffer(piece, dtype=dtype))
            tensor[start : start + len(src)].copy_(src)
            start += len(src)
    if start != size or digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Corrupt tensor {name}")
    return tensor.reshape(shape)


class Staged(AllData):
    """Use the original packed batch implementation and the same terminal sentinels."""

    def __init__(self, root, device, manifest_hash):
        folder = root / "resident"
        info = read_json(verified(folder, "manifest.json", manifest_hash))
        count, held, totals = split_shape(info["training"])
        if info["creator"] != sha(Path(__file__)):
            raise ValueError("Cache provenance changed")
        if info["training"] == NATIVE_TRAINING:
            verified(root, "training.json", NATIVE_TRAINING)
            verified(folder, "geometry.json", info["geometry"])
        self._folder, self._manifest = folder, info
        self.device = torch.device(device)
        self.keys = tuple(info["atom_keys"])
        result = {}

        def read(key):
            spec = info["fields"][key]
            result[key] = take(folder, key, spec, "cpu" if key in EXTRA else self.device)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(read, sorted(info["fields"], key=lambda k: -info["fields"][k]["bytes"])))
        self.sizes = result.pop("sizes").numpy()
        self.held = result.pop("held").numpy()
        self.train = result.pop("train").numpy()
        self.sentinel = len(self.sizes)
        if (
            self.train.shape != (count,)
            or self.held.shape != (held,)
            or self.sizes.shape != (count + held, 2)
            or not np.array_equal(
                np.sort(np.concatenate((self.train, self.held))), np.arange(self.sentinel)
            )
            or self.sizes[self.train].sum(0).tolist() != totals
        ):
            raise ValueError("Unexpected data split")
        self.gram = None
        self.data = result
        # The historical base loader indexes these fields. Its subclass discards them.
        for k, dims in (("const", ()), ("dipole", (3,))):
            result[k] = torch.zeros((1, *dims), device=device, dtype=torch.double).expand(
                self.sentinel + 1, *dims
            )
        self.start = {k: offsets(result[k]) for k in ("n", "e")}

    def geometry_train(self):
        """Replay the production screen and leave the charge-training indices intact."""
        if self._manifest["training"] != NATIVE_TRAINING:
            raise ValueError("The historical release has its own frozen production split")
        fields = {k: self.data[k].cpu().numpy() for k in ("x", "pairs", "net", "z")}
        fields.update(sizes=self.sizes, held=self.held, train=self.train)
        return geometry.replay(fields, self._folder, self._manifest)


def assemble(root):
    clock = time.perf_counter()
    folder = root / "resident"
    folder.mkdir(exist_ok=True)
    if (folder / "manifest.json").exists():
        raise FileExistsError(folder)
    cfg, manifest = settings(root, torch.device("cpu"))
    if cfg["training"] != NATIVE_TRAINING:
        raise ValueError("Source manifest changed")
    count, held, totals = split_shape(cfg["training"])
    if manifest["count"] != count or [manifest["atoms"], manifest["edges"]] != totals:
        raise ValueError("Wrong MolPy inventory")
    d = AllData(root, "cpu", manifest)
    print("loaded and authenticated all shards", time.perf_counter() - clock, flush=True)
    files = {k: v.numpy() for k, v in d.data.items() if k not in UNUSED}
    files.update(sizes=d.sizes, held=d.held, train=d.train)
    with ThreadPoolExecutor(4) as pool:
        fields = dict(zip(files, pool.map(lambda k: put(folder, k, files[k]), files), strict=True))
    print(
        "stored", sum(f["bytes"] for f in fields.values()), time.perf_counter() - clock, flush=True
    )
    info = dict(
        training=cfg["training"],
        creator=sha(Path(__file__)),
        source_code=cfg["code"],
        atom_keys=[k for k in d.keys if k not in UNUSED],
        fields=fields,
        uid_sha=geometry.uid_hash(d.text["uid"]),
    )
    screen = geometry.prepare(files, d.text["uid"], info)
    save_json(screen, folder / "geometry.json")
    info["geometry"] = sha(folder / "geometry.json")
    save_json(info, folder / "manifest.json")
    stamp = sha(folder / "manifest.json")
    restored = Staged(root, "cpu", stamp)
    for name, arr in files.items():
        other = getattr(restored, name) if name in EXTRA else restored.data[name].numpy()
        if not np.array_equal(arr, other):
            raise ValueError(name)
    active = restored.geometry_train()
    if not np.array_equal(active, d.train[~np.isin(d.train, screen["excluded"])]):
        raise ValueError("Different production geometry index after staging")
    fixture = np.random.default_rng(704).permutation(d.train)[:8192]
    checks = 0
    for ids in (fixture, d.held[-128:]):
        slots, _, _, caps = plan(d, ids, 16384)
        for row in torch.as_tensor(slots):
            a, b = d.batch(row, caps), restored.batch(row, caps)
            if b.keys() != a.keys() - set(UNUSED) or not all(
                torch.equal(a[k], v) for k, v in b.items()
            ):
                raise ValueError("Restored batch differs from source")
            checks += 1
    steps = {
        str(c): [len(epoch(d, e, c)[0]) for e in range(8)]
        for c in (4096, 8192, 16384, 32768, 65536)
    }
    record = dict(
        manifest=stamp,
        training=cfg["training"],
        train_count=count,
        validation_count=held,
        verified_fields=len(fields),
        verified_batches=checks,
        geometry=info["geometry"],
        geometry_train_count=len(active),
        geometry_flagged_monitor=len(screen["flagged_monitor"]),
        epochs=steps,
        atoms_bonds=totals,
        seconds=time.perf_counter() - clock,
    )
    save_json(record, folder / "verified.json")
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    assemble(args.root)
