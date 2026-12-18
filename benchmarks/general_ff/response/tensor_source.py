"""Check molecular LR-CCSD tensors against both distributions of AlphaML v3."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import molpy as mp
import numpy as np

BOHR = 0.529177210903
REGISTER = "d5a5c3ef3c5feb20c79b203abe1e76a517f39ce65485afa0850815155dc47051"
SETS = {"qm7b": 7211, "showcase_1": 52, "showcase_2": 12}
ELEMENTS = {"H", "C", "N", "O", "S", "Cl"}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError("Incorrect SHA-256 " + str(path))
    return json.loads(path.read_text())


def save(data, path):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def matrix(values):
    xx, yy, zz, xy, xz, yz = values
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)


def geometry(frame):
    if not set(frame["atoms"]["element"]) <= ELEMENTS:
        raise ValueError("Invalid polarizability element")
    mp.Element.fill_atomic_numbers(frame)
    z = frame["atoms"]["atomic_number"].tolist()
    if not z:
        raise ValueError("Empty geometry")
    return z, frame.coords


def key(z, x):
    return hashlib.sha256(bytes(z) + np.rint(x * 1e7).astype("<i8").tobytes()).hexdigest()


def read_xyz(root):
    records = {}
    seen = {}
    for label, count in SETS.items():
        source = root / f"{label}_coords.xyz"
        with mp.io.xyz.XyzReader(source) as frames:
            frames.set_plain(True)
            if len(frames) != count:
                raise ValueError("Unexpected XYZ record count")
            for i, frame in enumerate(frames):
                header = frame.meta["comment"]
                match = re.search('ccsd_pol="([^"]*)"', header)
                method = "CCSD"
                if not match and label == "showcase_2":
                    match = re.search('b3lyp_pol="([^"]*)"', header)
                    method = "B3LYP"
                if not match:
                    raise ValueError("Missing tensor")
                vec = np.array([float(v) for v in match[1].split()])
                tensor = matrix(vec)
                z, x = geometry(frame)
                g = key(z, x)
                if not np.isfinite(vec).all() or np.linalg.eigvalsh(tensor)[0] <= 0:
                    raise ValueError("Invalid tensor")
                uid = f"{label}-{i + 1:04}"
                records[uid] = dict(
                    source=label,
                    index=i + 1,
                    uid=uid,
                    method=method,
                    duplicate=seen.get(g),
                    z=z,
                    x=x.tolist(),
                    raw=vec.tolist(),
                    A=(tensor * BOHR**3).tolist(),
                )
                seen.setdefault(g, uid)
    return records


def audit(root):
    source = root / "source"
    files = load(source / "sources.json", REGISTER)
    for name, meta in files.items():
        if digest(source / name) != meta["sha256"]:
            raise ValueError("Bad source " + name)
    records = read_xyz(source)
    print("read XYZ", len(records), flush=True)
    maxima = np.zeros(4)
    found = set()
    partial = {}
    ids = defaultdict(list)
    for uid, r in records.items():
        if r["source"] != "showcase_2":
            ids[key(r["z"], np.array(r["x"]))].append(uid)
    with tarfile.open(source / "CCSD_daDZ.tar.gz", "r|gz") as archive:
        for item in archive:
            if not item.name.endswith(".xyz"):
                continue
            if not item.isfile() or item.size > 1024 * 1024:
                raise ValueError("Unexpected CCSD member")
            with mp.io.xyz.XyzReader(archive.extractfile(item).read()) as frames:
                frames.set_plain(True)
                (frame,) = frames
            z, x = geometry(frame)
            g = key(z, x)
            if not ids[g]:
                raise ValueError("Nonmatching member " + item.name)
            raw = frame.meta["comment"].strip().split(",")
            if raw[0] != "Properties":
                raise ValueError("Wrong format")
            values = np.array(list(map(float, raw[1:9])))
            if values.shape != (8,) or not np.isfinite(values).all():
                raise ValueError(f"Bad polarizability fields {item.name}")
            if "-" in raw[9:]:
                partial[item.name] = [i for i, x in enumerate(raw) if x == "-"]
            uid = min(ids[g], key=lambda u: np.linalg.norm(records[u]["raw"] - values[2:8]))
            ids[g].remove(uid)
            found.add(uid)
            entry = records[uid]
            tensor = matrix(entry["raw"])
            iso = np.trace(tensor) / 3
            aniso = np.linalg.norm(tensor - iso * np.eye(3)) * np.sqrt(1.5)
            residual = [
                abs(iso - values[0]),
                abs(aniso - values[1]),
                max(abs(np.array(entry["raw"]) - values[2:8])),
                float(abs(np.array(entry["x"]) - x).max()),
            ]
            maxima = np.maximum(maxima, residual)
            entry["member"] = item.name
    expected = {k for k, r in records.items() if r["source"] != "showcase_2"}
    print(
        "direct matches", len(found), "expected", len(expected), "residuals", maxima, flush=True
    )
    if (
        found != expected
        or len(found) != 7263
        or np.any(maxima > np.array([1e-8, 1e-6, 1e-8, 1e-8]))
    ):
        raise ValueError("Original files are inconsistent")
    path = root / "analysis/tensors.json"
    path.write_text(json.dumps(list(records.values()), separators=(",", ":"), allow_nan=False))
    save(
        dict(
            sources=REGISTER,
            code=digest(Path(__file__)),
            sets=SETS,
            bohr_to_A=BOHR,
            shape="3x3",
            ccsd_matches=len(found),
            missing_other_fields=partial,
            duplicate_geometry={
                u: r["duplicate"] for u, r in records.items() if r["duplicate"]
            },
            b3lyp_only=[u for u, r in records.items() if r["method"] == "B3LYP"],
            max_difference_au_A=maxima.tolist(),
            table=digest(path),
        ),
        root / "analysis/tensor_audit.json",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    audit(cli.parse_args().root)
