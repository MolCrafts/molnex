"""Lazily load the authenticated, frozen model family from a directory release."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from .validation import digest, read, require

CLASSICAL = "general-ff-classical"
COMPACT = "general-ff-compact-v2"
RUNTIME = "molpy-runtime"
INDEX = "5b068d596778fdb1d4bb74cf24a6b8dfc30eeb42e03f42b25522bec020b75ab4"
PROFILES = {
    "spice": ("settings.json", "687f3b909affd3d215b27666c39bdb269d0f66c44b79c71d7d10c770837fa419"),
    "joint": ("joint.json", "b4e6531ef9842828a54694e7525223fbc0c5788970a0bd61369c70cfe31b8c8d"),
}
CONTACT = "85dbda9554cb3b659afdc8dc9bbac4751c2836e93c746ee69b704a4b27880603"
MOMENTS = "c55f03b62f91f733330e59997d5fba2c684729401f206d888f1bdcf1bdf536f4"
SEPARATED = "47b4236bdb387dc9b793d03662e8494b0611d335a69b6ad78afc29178b577e94"
RUNTIME_LIST = "15a185fd88bc9aa925e80770599f986afed0b801c69c0b508fa9e224b6f0b89b"
NATIVE_RUNTIME_LIST = "77e7c32e208c962890e69e86c00b142e8474a19662b05875aed62623a41fadf8"


def _verify_files(root: Path, files: dict[str, str]) -> int:
    require(not root.is_symlink(), f"Unexpected link at {root}")
    for name, stamp in files.items():
        path = root / name
        require(
            not path.is_symlink()
            and path.resolve().is_relative_to(root.resolve())
            and digest(path) == stamp,
            f"Changed {path}",
        )
    return len(files)


def verify_runtime(runtime: Path) -> int:
    """Authenticate the MolPy distribution before importing the native library."""
    manifest = runtime / "SHA256SUMS"
    require(
        not manifest.is_symlink() and digest(manifest) in {RUNTIME_LIST, NATIVE_RUNTIME_LIST},
        "Unknown MolPy runtime",
    )
    entries = {}
    for line in manifest.read_text().splitlines():
        value, path = line.split("  ", 1)
        entries[path] = value
    return 1 + _verify_files(runtime, entries)


def verify(kit: Path) -> dict:
    """Check each supported weight file and the pinned MolPy build using only stdlib."""
    folder = kit / CLASSICAL / "models"
    files = {"contact.json": CONTACT, "moments.json": MOMENTS, "separated.json": SEPARATED}
    for name, token in PROFILES.values():
        files[name] = token
        files.update(read(folder / name, token)["models"])
    files["moments.pt"] = read(folder / "moments.json", MOMENTS)["source"]["weights"]
    weights = kit / COMPACT / "weights"
    index = read(weights / "index.json", INDEX)
    shards = {k: v["hash"] for k, v in index["shards"].items()}
    return dict(
        classical=_verify_files(folder, files),
        compact=_verify_files(weights, {"index.json": INDEX, **shards}),
        runtime=verify_runtime(kit / RUNTIME),
    )


class Models:
    """One immutable set of weights per session, with one active element slice.

    A different kit requires a fresh session. No process-wide cache, last-input
    cache, training checkpoint or fitted geometry is consulted.
    """

    def __init__(self, kit: Path):
        self.folder = kit / CLASSICAL / "models"
        self.weights = kit / COMPACT / "weights"
        self._networks = {}
        self._heads = {}
        self._shards = {}
        self._elements = None
        self._encoder = None

    @cached_property
    def pair_tables(self):
        import numpy as np

        from . import vdw

        data = read(self.folder / "contact.json", CONTACT)
        a, b = (vdw.decode(data["tables"][k]) for k in ("arithmetic", "geometric"))
        require(np.array_equal(a[:, 1], b[:, 1]), "Inconsistent LJ mixing")
        return a, b, data["support"]

    def encoder(self, elements):
        from .weights import assemble_encoder, load_shards

        key = tuple(sorted(set(elements)))
        if key != self._elements:
            # Retain the two large shared tensors across changes of element slice.
            # There can be at most twelve additional one-column element shards.
            files = ["core.npz", "context.npz", *(f"z{z}.npz" for z in key)]
            missing = [name for name in files if name not in self._shards]
            if missing:
                self._shards.update(load_shards(self.weights, missing))
            self._encoder = assemble_encoder(self._shards, key)
            self._elements = key
        return self._encoder

    def head(self, name):
        from .weights import load_readouts

        if name not in self._heads:
            self._heads[name] = load_readouts(self.folder, name, cache=self._networks)
        return self._heads[name]

    @cached_property
    def moments(self):
        from . import bond_moments

        data = read(self.folder / "moments.json", MOMENTS)
        require(data["quadrature"] < 1e-10, "Unexpected moments rule")
        net = bond_moments.restore(self.folder / "moments.pt", data["source"]["weights"])
        return net, data["rules"]

    @cached_property
    def separated(self):
        from .separated import Rule

        data = read(self.folder / "separated.json", SEPARATED)
        require(data["source"]["parent"] == MOMENTS, "Unexpected moments source")
        return Rule(**data["rule"])
