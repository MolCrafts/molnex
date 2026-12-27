"""Molecular strain and a volume-derivative test for rigid water snapshots.

This module prepares static data files and reads observables. It never moves
atoms in time. Cell strain translates intact molecular centers only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from liquid_check import system as water
from native_tables import frames
from nonbonded.identity import digest, read
from water_terms import cases

SPEC = "368026734e9e70b19e550a4651583baeb11c1db3aac6ad2cffdefaaf3211bceb"
FIELDS = ("S", "M", "D")
SCALE = 1e-4
OFFSETS = (0, -2, 2, -1, 1)
LIMIT = 20.0
INPUTS = {"system.data", "system.prm", "system.in", "system.key", "system.table"}
FILE = Path(__file__)


def displaced(x, eps):
    x = np.asarray(x, dtype=float)
    require(
        x.ndim == 3
        and x.shape[1:] == (3, 3)
        and len(x)
        and np.isfinite(x).all()
        and np.isfinite(eps)
        and abs(eps) < 0.01,
        "Invalid strain input",
    )
    com = (x * water.MASS).sum(1, keepdims=True) / water.MASS.sum()
    along = x[:, 1:] - x[:, :1]
    d = np.linalg.norm(along, axis=2)
    require(np.all((d > 0.90) & (d < 1.05)), "Unwrap whole rigid bodies before straining")
    result = x + eps * com
    np.testing.assert_allclose(result[:, 1:] - result[:, :1], along, atol=3e-14, rtol=0)
    return result


def strain(text, eps):
    frame = frames.water_frame(text.encode(), water.N, water.BOX)
    moved = displaced(frame.coords.reshape(-1, 3, 3), eps)
    if not eps:
        return text
    return frames.move_water(frame, moved, water.BOX * (1 + eps)).decode()


def origin(root, tag, stamp):
    out = read(root / f"records/terms-{tag}.json", stamp)
    require(
        stamp
        and out["verified"]
        and out["sample"] in ("S", "P")
        and out["seed"] in water.SEEDS
        and tag == f"{out['sample']}-{out['seed']}"
        and set(out["rows"]) == {f"{tag}-{i}" for i in cases.STEPS},
        "Unverified parent rows",
    )
    return out


def source(parent, work, slot):
    row = parent["rows"][slot]
    data = {}
    for key in ("SS", "PS"):
        name = f"{slot}-{key}"
        base = work / "terms/pressure" / name
        info = read(base / "status.json", row["status"][key])
        inputs = info["inputs"]
        t = info["trial"]
        require(
            info["exit"] == 0
            and info["pass_native"]
            and info["native"] == parent["header"]["native"]
            and t["spec"] == cases.SPEC
            and t["name"] == name
            and t["short_source"] == "S"
            and t["mode"] == key[0]
            and t["steps"] == 0
            and t["grid"] == 36
            and t["ranks"] == 4
            and t["permanent_rank"] == 2
            and set(inputs) == INPUTS
            and all(digest(base / p) == v for p, v in inputs.items()),
            "Wrong native source",
        )
        data[key[0]] = (t, {k: (base / k).read_bytes() for k in INPUTS})
    require(
        all(data["S"][1][f] == data["P"][1][f] for f in ("system.data", "system.table")),
        "Unpaired energy and pressure",
    )
    return data


def deck(data, slot, field, offset):
    require(field in FIELDS and type(offset) is int and offset in OFFSETS, "Unsupported case")
    case, raw = data["S" if field == "S" else "P"]
    files = raw.copy()
    eps = SCALE * offset
    files["system.data"] = strain(raw["system.data"].decode(), eps).encode()
    if field == "D":
        for k in ("system.key", "system.prm"):
            old = b"polarization MUTUAL\n"
            require(raw[k].count(old) == 1, "Expected explicit mutual polarization")
            files[k] = raw[k].replace(old, b"polarization DIRECT\n")
    trial = dict(
        case,
        name=f"{slot}-{field}{offset:+d}",
        stage="virial",
        field=field,
        offset=offset,
        strain=eps,
        spec=SPEC,
    )
    return trial, files


def derivatives(energies, volume):
    require(
        set(energies) == set(OFFSETS)
        and np.isfinite(volume)
        and volume > 0
        and np.isfinite(list(energies.values())).all(),
        "Need five finite energies at a positive volume",
    )
    fac = -water.NKTV2P / (3 * volume)
    wide, narrow = [fac * (energies[k] - energies[-k]) / (2 * k * SCALE) for k in (2, 1)]
    return dict(
        wide=wide, narrow=narrow, extrap=(4 * narrow - wide) / 3, spread=abs(wide - narrow)
    )


def summarize(measured, reference):
    require(set(measured) == set(FIELDS), "Missing field")
    ticks = {f: {i: measured[f][i] for i in OFFSETS} for f in FIELDS}
    for f in FIELDS:
        a = ticks[f][0]
        if f != "D":
            original = reference[("S" if f == "S" else "P") + "S"]
            np.testing.assert_allclose(
                [a["pe"] / water.N, a["pressure"], a["induction"] / water.N],
                [original["energy"], original["pressure"], original["induction"]],
                atol=1.0e-5,
                rtol=0,
            )
        for i, r in ticks[f].items():
            s = ticks["S"][i]
            np.testing.assert_allclose(
                [r["permanent"], r["radial"], r["pe"] - s["pe"]],
                [s["permanent"], s["radial"], r["induction"]],
                atol=1e-7,
                rtol=0,
            )
            require(s["induction"] == 0.0, "Static induction")
    result = {}
    for field in (*FIELDS, "M-S", "D-S", "M-D"):
        f = field[0]

        def difference(i, name, f=f, field=field):
            return ticks[f][i][name] - (ticks[field[-1]][i][name] if len(field) > 1 else 0.0)

        pressure = difference(0, "pressure")
        raw = difference(0, "raw")
        energies = {i: difference(i, "pe") for i in OFFSETS}
        fd = derivatives(energies, water.BOX**3)
        error = pressure - fd["extrap"]
        result[field] = dict(
            energy=energies[0] / water.N,
            pressure=pressure,
            raw=raw,
            rigid=pressure - raw,
            error=error,
            ok=bool(max(abs(error), fd["spread"]) <= LIMIT),
            **fd,
        )
    return result
