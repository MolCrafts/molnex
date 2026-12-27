"""Materialize an isolated, CPU/GPU-identical readout task, before any signed fits."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from fixed_fit.contract import digest, files, read, require, save

LIBRARY = ("contract", "packing", "solver", "parity", "preflight", "trainer", "launch")
SLATER = "14772da1b272342b178a80a11d912ef61f0b2fd3d34fb5717eb1052573cc2aad"
APPS = {
    "cloud_fit": "31B",
    "multiframe": "24A",
    "rigid_force": "30A",
    "directional_fit": "55A",
    "medium_fit": "65A",
    "rank_coulomb": "72A",
    "coupled_fit": "78A",
}


def stage(root, module, inputs, protocol):
    here = Path(__file__).resolve().parent
    src = here.parent
    dst = root / "src"
    require(
        not (root / "evidence/approval.json").exists()
        and not (root / "results/latest.json").exists(),
        "Run already signed",
    )
    require(
        len(inputs) == 64
        and len(protocol) == 64
        and digest(root / "evidence/training.md") == protocol,
        "Invalid protocol",
    )
    header = read(root / "cache/fitting.json", inputs)
    require(
        header["protocol"] == protocol and header["arrays"] == digest(root / "cache/fitting.npz"),
        "Stale source",
    )
    copies = {f"fixed_fit/{name}.py": here / f"{name}.py" for name in LIBRARY}
    copies.update(
        {
            f"{module}/{name}.py": src / module / f"{name}.py"
            for name in ("training", "kernel", "oracle")
        }
    )
    if module in ("medium_fit", "coupled_fit"):
        copies.update(
            {
                f"rigid_force/{name}.py": src / "rigid_force" / f"{name}.py"
                for name in ("training", "kernel", "oracle")
            }
        )
    if module == "coupled_fit":
        copies.update(
            {
                f"medium_fit/{name}.py": src / "medium_fit" / f"{name}.py"
                for name in ("training", "kernel", "oracle")
            }
        )
    copies["lavas_job.py"] = src / "lavas_job.py"
    if module in ("cloud_fit", "rank_coulomb"):
        lib = "molpot/potentials/elec/slater.py"
        path = src.parents[1] / "src" / lib
        require(digest(path) == SLATER, "Changed overlap kernel")
        copies[lib] = path
    # Existing producer scripts and evidence remain in the same run directory.
    for name, path in copies.items():
        target = dst / name
        require(not target.is_symlink(), "Unsafe source destination")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        require(digest(target) == digest(path), "Copy incomplete")
    out = dict(
        name=APPS[module],
        module=module,
        files=files(dst),
        inputs=inputs,
        protocol=protocol,
        stage=digest(Path(__file__)),
    )
    print(save(root / "evidence/task.json", out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("module", choices=tuple(APPS))
    p.add_argument("inputs")
    p.add_argument("protocol")
    stage(**vars(p.parse_args()))
