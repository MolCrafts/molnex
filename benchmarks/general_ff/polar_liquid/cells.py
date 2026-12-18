"""Build matched water cells from the signed periodic polar water template, offline."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import audit
from liquid_check import system as liquid
from native_tables import frames
from nonbonded.identity import digest, read, save
from polar_box import export

SPEC = "d823cd9bf7cdf864460552e1d85f4a955c03940b3d1d392ce5bc841a4c42d0bd"
START = "c4899af68776667971714ab449e03a68a358a6cad52151b876309688e0590b4f"
RECORD = "68e76e0096a034b06db90c5d7a77fb3d6a3cecda6eed40872ba82cbff6f37a0b"
BINARY = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"
PROOF = "3801c3d493af99f3f14c68d68b7f67a859e10156360cdcca2762069251cee3af"
MESH = {64: 8, 48: 7, 40: 7, 36: 7, 32: 6}
SCALE = {"lo": 0.9999, "mid": 1.0, "hi": 1.0001}


def bases(root, source):
    if digest(root / "evidence/spec.md") != SPEC:
        raise ValueError("Missing criteria")
    d = source / "simulation/spline-137"
    h = read(source / "records/decks.json", RECORD)
    entry = h["cases"]["spline-137"]
    if digest(source / "records/start.npz") != START or any(
        digest(d / k) != v for k, v in entry["files"].items()
    ):
        raise ValueError("Changed liquid reference")
    with np.load(source / "records/start.npz") as start:
        a = start["x"]
        x = a + liquid.center(a) * (liquid.BOX / 27.936 - 1)
        velocity = {str(k): start[str(k)] for k in liquid.SEEDS}
    # Only read complete records through the preselected equilibration boundary.
    prefix = root / "records/through-65536.dump"
    with (d / "frames.dump").open("rb") as f:
        content = b"".join(
            f.readline() for _ in range((liquid.BURN // 4096 + 1) * (3 * liquid.N + 9))
        )
    if prefix.exists() and prefix.read_bytes() != content:
        raise ValueError("Changed trajectory prefix")
    prefix.write_bytes(content)
    frames = dict(audit.trajectory(prefix, liquid.BOX, liquid.BURN, False))
    audit.close(frames[0][:, :, 4:7], x)
    t = frames[liquid.BURN]
    y = t[:, :, 4:7].copy()
    audit.close(t[:, :, 1], np.tile(np.arange(1, liquid.N + 1)[:, None], (1, 3)), 0.0)
    audit.close(t[:, :, 2], np.tile([1, 2, 2], (liquid.N, 1)), 0.0)
    audit.close(t[:, :, 3], np.tile(entry["q"], (liquid.N, 1)), 1e-13)

    def length(b):
        return mp.op.vector_lengths(b - np.roll(b, 1, axis=1))

    audit.close(length(x), length(y))
    y = liquid.wrap_water(y)
    np.savez(root / "records/geometry.npz", initial=x, warm=y, **velocity)
    return digest(prefix)


def template(source):
    path = source / "cases/26A/check"
    proof = read(path / "fftw.json", PROOF)
    if not proof["passed"] or proof["binary"] != BINARY:
        raise ValueError("Unverified FFTW build")
    src = path / "water"
    info = read(src / "inference.json", proof["cases"]["water"]["deck"])
    deck = read(src / "deck.json", info["deck"])
    p = read(src / "parameters.json", deck["parameters"])
    if any(digest(src / file) != h for file, h in deck["files"].items()):
        raise ValueError("Changed engine input")
    t = p["templates"]["water"]
    if t["type_id"] != [1, 2, 2] or t["z"] != [8, 1, 1] or t["tinker"] != [1, 2, 3]:
        raise ValueError("Wrong water template")
    return src, t


def program(src, steps):
    header = (src / "system.in").read_text().split("neighbor 1.0 bin\n")
    if len(header) != 2:
        raise ValueError("Unexpected polar configuration")
    # AMOEBA evaluates both direct and reciprocal terms in the pair style.
    text = liquid.script(
        header[0] + "compute parts all pair amoeba\nneighbor 0.55 bin", steps, False
    )
    text = text.replace(
        "compute pbare all pressure NULL pair kspace", "compute pbare all pressure NULL pair"
    )
    text = text.replace(
        "compute preal all pressure NULL pair\ncompute plr all pressure NULL kspace\n", ""
    )
    text = text.replace("c_preal c_plr", "c_parts[4] c_parts[5]")
    if not steps:
        text = text.replace("thermo 64\n", "thermo 1\n")
    if steps > 1 and steps != liquid.LENGTH:
        text = text.replace(
            f"run {steps}\n", f"restart 8192 restart.a restart.b\nrun {steps}\n"
        )
    return text


def config(src, mesh):
    order = MESH[mesh]
    text = (src / "system.key").read_text()
    if mesh == 64:
        return text
    return (
        text.replace("pme-grid 64", f"pme-grid {mesh}")
        .replace("pme-order 8", f"pme-order {order}")
        .replace("polar-eps 1e-10", "polar-eps 1e-6")
    )


def emit(folder, src, t, x, v, scale, steps):
    folder.mkdir(parents=True)
    xyz = x + liquid.center(x) * (scale - 1)
    water = {"water": (t["smiles"], xyz)}
    _, n = export.structure(
        folder, water, {"water": t}, {"water": t["type_id"]}, liquid.BOX * scale
    )
    if (
        n != liquid.N * 3
        or (folder / "system.prm").read_bytes() != (src / "system.prm").read_bytes()
    ):
        raise ValueError("Changed static sites")
    path = folder / "system.data"
    moving = frames.with_velocity(path, v.reshape(-1, 3), amoeba=True)
    path.write_bytes(frames.encode(moving, amoeba=True))
    (folder / "system.in").write_text(program(src, steps))
    (folder / "system.table").write_bytes((src / "system.table").read_bytes())
    return {k: digest(folder / k) for k in export.FILES if k != "system.key"}


def build(root, source, polar, stage, meshes, steps, geometry, seeds):
    src, t = template(polar)
    if stage == "pressure":
        prefix = bases(root, source)
        if steps != 0 or geometry or seeds or meshes != list(MESH):
            raise ValueError("Cold mesh comparison")
    else:
        if (
            not geometry
            or digest(root / "records/geometry.npz") != geometry
            or steps < 32
            or steps % 32
        ):
            raise ValueError("Invalid trajectory")
        prefix = digest(root / "records/through-65536.dump")
    folder = root / "inputs" / stage
    folder.mkdir(parents=True)
    grid = {}
    for m in meshes:
        path = folder / f"mesh-{m}.key"
        path.write_text(config(src, m))
        grid[str(m)] = digest(path)
    cases = {}
    with np.load(root / "records/geometry.npz") as coords:

        def add(key, base, s, seed):
            speed = coords[str(seed)] if seed else np.zeros_like(coords[base])
            files = emit(folder / key, src, t, coords[base], speed, s, steps)
            cases[key] = dict(base=base, scale=s, seed=seed, files=files)

        if stage == "pressure":
            for base in ("initial", "warm"):
                for label, s in SCALE.items():
                    add(base + "-" + label, base, s, 0)
        else:
            for seed in seeds:
                add(str(seed), "initial", 1.0, seed)
    h = dict(
        cases=cases,
        grids=grid,
        stage=stage,
        steps=steps,
        q=t["q"],
        prefix=prefix,
        base=START,
        spec=SPEC,
        verified=PROOF,
        geometry=digest(root / "records/geometry.npz"),
        code=digest(Path(__file__)),
        helper=digest(Path(liquid.__file__)),
        exporter=digest(Path(export.__file__)),
    )
    print(save(folder / "index.json", h), h["geometry"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "polar"):
        p.add_argument(key, type=Path)
    p.add_argument("stage")
    p.add_argument("meshes", nargs="+", type=int)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--geometry")
    p.add_argument("--seeds", type=int, nargs="+")
    build(**vars(p.parse_args()))
