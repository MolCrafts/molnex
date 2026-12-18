"""Reduce an already audited water run to the per-run measurements and their hashes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response.common import digest, read, require

RAW = {
    "frames.dump",
    "oxygen.dump",
    "log.lammps",
    "restart.a",
    "restart.b",
    "stderr",
    "stdout",
    "observables.npz",
    "system.in",
    "system.data",
    "system.key",
    "system.prm",
    "system.table",
}


def clean(folder):
    receipt = read(folder / "receipt.json")
    keys = set(receipt["files"])
    require(
        folder.resolve() == folder
        and folder.parent.name == "runs"
        and keys <= RAW
        and {"frames.dump", "oxygen.dump", "observables.npz"} <= keys
        and receipt["case"]["steps"] >= 8192,
        "Unexpected result",
    )
    copied = receipt["summary"]
    for k in keys:
        p = folder / k
        require(
            p.is_file() and not p.is_symlink() and digest(p) == receipt["files"][k], "Mismatch " + k
        )
    with np.load(folder / "observables.npz", allow_pickle=False) as data:
        n = receipt["case"]["steps"]
        t = data["thermo"][n // 128 + 1 :]
        require(len(t) == copied["samples"] == n // 128 and np.isfinite(t).all(), "Missing samples")
        np.testing.assert_allclose(
            [t[:, 14].mean(), t[:, 1].mean()],
            [copied["pressure_atm"], copied["temperature_K"]],
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            t[:, 14].reshape(-1, 64).mean(1), copied["blocks_atm"], rtol=1e-12
        )
    nbytes = sum((folder / k).stat().st_size for k in keys)
    for k in sorted(keys):
        (folder / k).unlink()
    print(folder.name, len(keys), nbytes, copied["pressure_atm"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    for folder in p.parse_args().runs:
        clean(folder)
