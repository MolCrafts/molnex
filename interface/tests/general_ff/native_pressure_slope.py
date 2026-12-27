"""Off-centre NVT measurements with audited, temporary simulation workspaces."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

import native_liquid_response as native
from field_response.common import digest, read, require, save
from liquid_check import structure
from liquid_check import system as w
from liquid_response import calibration, confirmation, radial

PLAN = "d01cfe8e6b10e3d21e7e6042b582238050e47193f4f3d3a8a074451fb87cdc72"
RHO = (972, 1022)


def verify(a):
    proof = a.root / f"records/confirmation-{a.mode}.json"
    control = read(proof)
    lock = a.root / f"records/lock-{a.mode}.json"
    seed = read(lock, control["lock"])
    require(
        control["passed"]
        and control["mode"] == a.mode
        and seed["program"] == digest(confirmation.__file__)
        and seed["fit"] == native.CALIBRATION
        and control["runs"]
        == [confirmation.paired(a.root, a.mode, o, s, 65536) for o, s in seed["runs"]]
        and digest(a.output / "evidence/spec.md") == PLAN
        and digest(native.__file__) == confirmation.PROGRAM,
        "Unverified density protocol",
    )
    return dict(
        plan=PLAN,
        control=digest(proof),
        program=digest(__file__),
        engine=digest(a.engine),
        mpiexec=digest(a.mpi),
        fftw=digest(a.fftw),
        ranks=a.ranks,
        model=a.mode,
        base=digest(native.__file__),
    )


def corrected(folder, box, summary, n):
    oxy = native.checked.trajectory(folder / "oxygen.dump", box, n, True)
    y = np.stack(list(oxy.values()))[n // 512 :]
    counts, wave, near = structure.histogram(y[1:], box)
    curve = structure.rdf(counts, box, w.N)
    i = 115 + np.argmax(curve[115:165])
    with np.load(folder / "observables.npz", allow_pickle=False) as data:
        t = data["thermo"][n // 128 + 1 :]
        np.testing.assert_allclose(
            summary["blocks_atm"], t[:, 14].reshape(-1, 64).mean(1), atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(summary["pressure_atm"], np.mean(t[:, 14]), atol=1e-9, rtol=0)
        np.testing.assert_allclose(t[:, 6], box**3, atol=1e-7, rtol=0)
    output = {
        k: summary[k]
        for k in (
            "samples",
            "frames",
            "temperature_K",
            "pressure_atm",
            "pressure_sd_atm",
            "blocks_atm",
            "Tmax_K",
            "potential_kcal_mol",
            "oxygen_msd_4ps_A2",
        )
    }
    output.update(
        peak_A=float(structure.MID[i]),
        height=float(curve[i]),
        neighbors_3_3=float(2 * counts[:, :165].sum(1).mean() / w.N),
        Smin=float(wave.mean()),
        far_rms=float(np.sqrt(np.mean((curve[500:600] - 1) ** 2))),
        minimum_A=float(near.min()),
    )
    require(
        len(t) == 256
        and len(counts) == 64
        and len(output["blocks_atm"]) == 4
        and abs(output["temperature_K"] - w.T) < 3,
        "Invalid off-centre sample",
    )
    return output


def run(a):
    proof = verify(a)
    cfg = native.source(a)
    folder = calibration.inputs(a.parent, a.mode)
    center = 137 + a.rep * 1000
    seed = 7301 + a.rep
    k = cfg["strength"]
    frames = calibration.frames(a.snapshots, a.mode, center)
    x = calibration.wrapped(frames[65536][:, :, 4:7])
    scale = (997 / a.density) ** (1 / 3)
    box = w.BOX * scale
    stamp = a.output / f"records/check-{a.mode}-{a.density}.json"
    with tempfile.TemporaryDirectory(dir=a.scratch) as tmp:
        d = Path(tmp)
        if a.arm == "check":
            t, f, _ = native.run(a, folder, d / "ref", x, scale, 0, 0, 0)
            u, g, _ = native.run(a, folder, d / "trial", x, scale, k, 0, 0)
            e, p, force = radial.TAIL.response(x + (scale - 1) * w.center(x), box)
            error = [
                abs(u[3] - t[3] - k * e),
                float(np.max(abs(g - f - k * force))),
                abs(u[14] - t[14] - k * p),
            ]
            require(error[0] < 1e-4 and error[1] < 1e-4 and error[2] < 0.02, "Pair term changed")
            _, _, test = native.run(a, folder, d / "smoke", x, scale, k, 64, seed)
            print(
                save(
                    stamp,
                    dict(
                        proof=proof, density=a.density, box=box, errors=error, limits=test["limits"]
                    ),
                )
            )
            return
        check = read(stamp)
        require(
            check["proof"] == proof and check["density"] == a.density and check["box"] == box,
            "Run density preflight",
        )
        strength = 0 if a.arm == "ref" else k
        n = 32768
        path = a.output / f"records/{a.mode}-{a.density}-{a.rep}-{a.arm}.json"
        require(not path.exists(), "Finished trial")
        dest = d / "measurement"
        _, _, r = native.run(a, folder, dest, x, scale, strength, n, seed)
        expected = cfg["parent" if a.arm == "ref" else "table"]
        require(
            r["files"]["system.table"] == expected and r["scale"] == scale, "Changed table or box"
        )
        m = corrected(dest, box, r["summary"], n)
        payload = dict(
            proof=proof,
            preflight=digest(stamp),
            density=a.density,
            box=box,
            origin=center,
            seed=seed,
            arm=a.arm,
            steps=n,
            limits=r["limits"],
            seconds=r["seconds"],
            statistics=m,
            inputs={k: v for k, v in r["files"].items() if k.startswith("system.")},
        )
        print(a.mode, a.density, center, a.arm, m["pressure_atm"], save(path, payload), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "snapshots", "engine", "mpi", "fftw", "output", "scratch"):
        p.add_argument(key, type=Path)
    p.add_argument("mode", choices=("S", "P"))
    p.add_argument("density", type=int, choices=RHO)
    p.add_argument("rep", type=int, choices=(0, 1, 2))
    p.add_argument("arm", choices=("ref", "trial", "check"))
    p.add_argument("--ranks", type=int, choices=(4,), default=4)
    run(p.parse_args())
