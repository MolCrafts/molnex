"""Build three TIP3P-Ew controls by changing only charges or LJ coefficients."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from liquid_check import audit, structure
from liquid_check import system as s
from native_tables import frames
from nonbonded.identity import digest, read, save

PLAN = "6f7023b7b1e59bfd08a5225d210b2181e6707550e551cc14be03f57ae987bc60"
SOURCE = "651a9b2e0b82bbf4a9218c7e71e1f671aae09d87452fc26ec93baa087554d273"
ORIGINAL = "68e76e0096a034b06db90c5d7a77fb3d6a3cecda6eed40872ba82cbff6f37a0b"
MODELS = ("ew", "ewq", "ewlj")
CHARGES = [-0.830, 0.415, 0.415]
EW = ("pair_coeff 1 1 0.102 3.188", "pair_coeff 2 2 0.0 1.0")
OLD = (
    "pair_coeff 1 1 0.10100898891687393 3.313683032989502",
    "pair_coeff 2 2 0.005584716796875 0.61455690860748291",
)


def validate(root):
    for f, k in (
        (root / "evidence/spec.md", PLAN),
        (Path(s.__file__), "b8b14fe842cd7a5f824e091cae91e24e414908e15ccd3a9667ae8233a02f7321"),
        (
            Path(audit.__file__),
            "ee4f3edcb90f8bffef8c91a5241f2187d31b0d1751d25deb3a1bd1ee7e84ebda",
        ),
        (
            Path(structure.__file__),
            "c0bc1cb101a4bc4fe5b93d9256784904ad842ecaa67ad6fc62917d67c573555a",
        ),
    ):
        if digest(f) != k:
            raise ValueError(f)


def change_charges(content, old, new):
    if sum(new) != 0:
        raise ValueError("Unexpected net charge")
    return frames.water_charges(content, old, new, s.N, amoeba=False)


def change_lj(content, src=OLD, dst=EW):
    if sum(s.startswith("pair_coeff ") for s in content.splitlines()) != 2:
        raise ValueError("Unexpected pair count")
    for a, b in zip(src, dst, strict=True):
        if content.splitlines().count(a) != 1:
            raise ValueError("Changed LJ parameters")
        content = content.replace(a + "\n", b + "\n")
    return content


def build(root, base):
    validate(root)
    h = s.reference(base, ORIGINAL)
    report = read(base / "evidence/liquid.json", SOURCE)
    if report["program"] != digest(Path(structure.__file__)):
        raise ValueError("Different analysis")
    with np.load(base / "records/start.npz", allow_pickle=False) as v:
        x = v["x"]
    r = x[:, 1:] - x[:, 0:1]
    audit.close(np.linalg.norm(r, axis=-1), 0.9572, 1e-10)
    audit.close((r[:, 0] * r[:, 1]).sum(1), 0.9572**2 * np.cos(np.deg2rad(104.52)), 1e-10)
    if (root / "records/decks.json").exists():
        raise FileExistsError("Already written")
    shutil.copyfile(base / "records/start.npz", root / "records/start.npz")
    cases = {}
    for mode in MODELS:
        for pilot in (True, False):
            for tag, *_ in s.settings(pilot):
                k = "lj-" + tag
                c = h["cases"][k]
                if set(c["files"]) != {"system.in", "system.data"}:
                    raise ValueError("Unexpected files")
                base_k = base / "decks" / k
                key = mode + "-" + tag
                dst = root / "decks" / key
                dst.mkdir(exist_ok=True)
                before = (base_k / "system.data").read_text()
                src = (base_k / "system.in").read_text()
                q = c["q"]
                data = before
                inp = src
                if mode in ("ew", "ewq"):
                    data = change_charges(before, q, CHARGES)
                    if change_charges(data, CHARGES, q) != before:
                        raise ValueError("Other data changed")
                    q = CHARGES
                if mode in ("ew", "ewlj"):
                    inp = change_lj(src)
                    if change_lj(inp, EW, OLD) != src:
                        raise ValueError("Other commands changed")
                (dst / "system.data").write_text(data)
                (dst / "system.in").write_text(inp)
                cases[key] = {
                    **c,
                    "name": mode,
                    "q": q,
                    "files": {n: digest(dst / n) for n in c["files"]},
                }
    print(
        save(
            root / "records/decks.json",
            dict(
                code=digest(Path(__file__)),
                cases=cases,
                initial=h["start"],
                plan=PLAN,
                source=SOURCE,
                original=ORIGINAL,
            ),
        )
    )


def reference(root, stamp):
    validate(root)
    record = read(root / "records/decks.json", stamp)
    if (
        not stamp
        or record["code"] != digest(Path(__file__))
        or record["plan"] != PLAN
        or record["original"] != ORIGINAL
        or record["source"] != SOURCE
        or record["initial"] != digest(root / "records/start.npz")
    ):
        raise ValueError("Inconsistent control inputs")
    for key, c in record["cases"].items():
        if any(digest(root / "decks" / key / file) != v for file, v in c["files"].items()):
            raise ValueError("Changed deck")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "base"):
        p.add_argument(n, type=Path)
    build(**vars(p.parse_args()))
