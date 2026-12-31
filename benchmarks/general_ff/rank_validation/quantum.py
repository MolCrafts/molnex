"""SCF and analytic rigid forces for fresh pairs. No predictions enter this job."""

from __future__ import annotations

import argparse
import time
from functools import lru_cache
from pathlib import Path

import molpy as mp
import numpy as np
from scipy.linalg import block_diag

from generalization import dft
from rigid_force import gradient
from rigid_force import references as ref
from rigid_force.references import digest, read, write

SPEC = "d5017d00542770ad65883f6a1d0e6e07493401cb3f383d6341af1dd9491afd14"
BASE = "595d20ca6e64118993d84c385bf856e917decb51ca4c79ca3f34ca62367287d5"
DFT = "1b115dd243390cd0b226b4915152a3a126863b5468a9bb389f889a367af99d78"
LIMITS = dict(net=0.002, energy=0.001, force=0.005)


def assess(r, basis):
    if r["initial"] not in ("fragment", "default") or (r["initial"] == "default") != bool(
        r["initial_failure"]
    ):
        raise ValueError("Invalid initial state")
    _, net = ref.validate(r, r, basis, LIMITS)
    if abs(
        r["interaction"] - (r["energy"] - sum(r["monomers"])) * dft.KCAL
    ) > 1e-8 or not np.isfinite(r["interaction"]):
        raise ValueError("Inconsistent energy zero")
    return net


def agreement(left, right):
    if any(
        left[k] != right[k]
        for k in ("key", "pose", "pair", "orientation", "n", "nao", "monomers")
    ):
        raise ValueError("Mismatched geometry")
    delta = dict(
        energy=abs(left["interaction"] - right["interaction"]),
        force=float(np.linalg.norm(np.subtract(left["force"], right["force"]))),
    )
    if not all(0 <= v <= LIMITS[k] for k, v in delta.items()):
        raise ValueError(("Solver discrepancy", delta))
    return delta


class Solver:
    def __init__(self, root, token, gpu):
        self.base = root / "base"
        self.token = token
        self.gpu = gpu
        self.config = ref.settings(self.base, BASE)
        self.design = read(root / "records/design.json", token)
        self.data = read(self.base / "data/poses.json", ref.POSES)
        self.ledger = read(self.base / "qm/isolated.json", ref.MONO)["records"]
        self.info = dft.versions(gpu)
        self.code = digest(Path(__file__))
        if (
            digest(root / "evidence/spec.md") != self.design["spec"]
            or self.design["spec"] != SPEC
            or self.design["source"] != ref.POSES
            or self.config["config"] != dft.method()
            or digest(Path(dft.__file__)) != DFT
            or digest(Path(gradient.__file__)) != ref.GRAD
            or any(self.info[k] != self.config["status"][k] for k in ("numpy", "pyscf"))
            or len(self.design["records"]) != 512
            or len(self.design["probes"]) != 6
        ):
            raise ValueError("Invalid prerequisites")
        self.by_key = {p["key"]: p for p in self.design["records"]}
        if len(self.by_key) != 512:
            raise ValueError("Repeated pairs")
        if gpu:
            import cupy as cp

            if self.info != self.config["status"]:
                raise ValueError(("Changed GPU environment", self.info))
            cp.get_default_memory_pool().set_limit(size=22 * 2**30)

    @lru_cache(maxsize=64)
    def monomer(self, name):
        folder = self.base / "qm/isolated"
        file = folder / (name + ".npz")
        meta = read(file.with_suffix(".json"), self.ledger[name]["file"])
        orientation = self.data["orientations"][name]
        report = meta["report"]
        z = self.data["monomers"][orientation["id"]]["z"]
        if (
            meta["name"] != name
            or digest(file) != meta["array"]
            or meta["input"] != ref.POSES
            or meta["pilot"] != ref.PILOT
            or not report["electron_error"] <= 1e-7
        ):
            raise ValueError("Changed monomer")
        with np.load(file, allow_pickle=False) as f:
            dm = f["dm"]
        n = report["nao"]
        x = np.array(orientation["x"], float)
        if dm.shape != (n, n) or not np.isfinite(dm).all() or x.shape != (len(z), 3):
            raise ValueError("Changed density or coordinates")
        return z, x, dm, report["energy"], orientation["id"]

    def frame(self, key, index):
        p = self.by_key[key]
        pose = p["poses"][index]
        za, xa, da, ea, left = self.monomer(pose["a"])
        zb, xb, db, eb, right = self.monomer(pose["b"])
        x = np.concatenate((xa, mp.op.transform_points(xb, np.eye(3), pose["shift"])))
        if (
            left != p["left"]
            or right != p["right"]
            or abs(
                mp.Box(mp.core.Cell.undefined()).pairwise_distances(xa, x[len(za) :]).min()
                - pose["nearest"]
            )
            > 1e-9
        ):
            raise ValueError("Incorrect relative transform")
        fail = None
        try:
            r, _ = gradient.gradient(
                za + zb, x, len(za), dft.method(), self.gpu, block_diag(da, db)
            )
        except ValueError as exc:
            if (
                not exc.args
                or not isinstance(exc.args[0], tuple)
                or exc.args[0][0] != "Non-converged RKS"
            ):
                raise
            fail = str(exc)
            r, _ = gradient.gradient(za + zb, x, len(za), dft.method(), self.gpu)
        r.update(
            key=key,
            pair=p["pair"],
            pose=index,
            n=len(za),
            orientation=[pose["a"], pose["b"]],
            initial="default" if fail else "fragment",
            initial_failure=fail,
            monomers=[ea, eb],
            interaction=(r["energy"] - (ea + eb)) * dft.KCAL,
        )
        r["translation"] = assess(r, p["basis"])
        if self.gpu:
            import cupy as cp

            r["pool"] = cp.get_default_memory_pool().total_bytes()
        return r


def probes(root, token, output, cpu=None):
    if output.exists():
        raise FileExistsError(output)
    start = time.monotonic()
    solver = Solver(root, token, cpu is not None)
    nominal = None
    if cpu:
        nominal = read(root / "evidence/cpu.json", cpu)
        if nominal["program"] != solver.code or nominal["input"] != token or nominal["gpu"]:
            raise ValueError("Not a matching CPU pilot")
    rows = []
    diagnostics = []
    for j, (key, index) in enumerate(solver.design["probes"]):
        row = solver.frame(key, index)
        delta = agreement(row, nominal["records"][j]) if cpu else None
        print(
            j,
            row["nao"],
            row["cycles"],
            row["translation"],
            delta,
            round(time.monotonic() - start, 2),
            flush=True,
        )
        rows.append(row)
        diagnostics.append(delta)
    record = dict(
        input=token,
        reference=BASE,
        program=solver.code,
        status=solver.info,
        cpu=cpu,
        gpu=bool(cpu),
        records=rows,
        diagnostics=diagnostics,
        seconds=time.monotonic() - start,
    )
    print(write(output, record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("token")
    p.add_argument("output", type=Path)
    p.add_argument("--cpu")
    probes(**vars(p.parse_args()))
