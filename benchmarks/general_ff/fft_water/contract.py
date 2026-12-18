"""Engine identity and fail-closed water-run contracts. All MD stays in LAMMPS."""

from __future__ import annotations

from pathlib import Path

from fixed_fit.contract import require
from nonbonded.identity import digest, read
from rank_water import audit, preflight, results, series

PLAN = "2c9c7387c225346522e377098b1a6af2d19bbd9fa09b66e0d49e4faac9133302"
BUILD = "9b282a2524dde49c5913b6ddb96502591af20080fd39bf92ab096078f196e924"
PARENT = "8a6d4faa004a7494073c95fdaacb496c89f61a9223b35b6b507151e9ea1901d4"
OLD_DRIVER = "4106ce02860670233759c224a917005e3fb40720a82b6c12fb0642c44bc86196"
OLD_PERMITS = {
    "S": "abb8ba32df1c2f9d91fe5afa5c179fe72811d50a6bb7726c8e61ab828dd29892",
    "P": "7969c8158ee9bc5ec50d0293adca99545b36406e4ecfdb8c1d4bcaa4ecdda9d9",
}


def plan(root):
    require(
        digest(root / "evidence/replay.md") == PLAN
        and digest(root / "evidence/spec.md") == PARENT
        and digest(root / "inputs/index.json") == series.BASE
        and digest(root / "evidence/build.sh")
        == digest(Path(__file__).with_name("build.sh"))
        == BUILD
        and results.PERMITS == OLD_PERMITS,
        "Changed study design or physical inputs",
    )


def build(root, token):
    plan(root)
    require(isinstance(token, str) and len(token) == 64, "An engine fingerprint is required")
    m = read(root / "evidence/engine.json", token)
    require(
        m["plan"] == PLAN
        and m["source"] == digest(__file__)
        and m["builder"] == BUILD
        and m["fftw"]["library"] == "FFTW3"
        and m["previous"]["library"] == "KISS"
        and m["fftw"]["native"][2:] == m["previous"]["native"][2:],
        "Missing verified FFTW3 build",
    )
    return m


def approved(root, token, mode, pin):
    m = build(root, token)
    require(mode in series.MODES and pin and len(pin) == 64, "Preflight digest required")
    receipt = read(root / f"evidence/ready-{mode}.json", pin)
    require(
        receipt["engine"] == token
        and receipt["mode"] == mode
        and receipt["plan"] == PLAN
        and receipt["validator"] == digest(Path(__file__).with_name("compare.py"))
        and receipt["approved"]
        and receipt["original"] == OLD_PERMITS[mode],
        "Cross-engine check incomplete",
    )
    a = read(root / f"evidence/{mode}.json", receipt["permit"])
    require(
        a["approved"]
        and a["parallel"]["passed"]
        and a["mode"] == mode
        and a["ranks"] in series.COUNTS
        and a["grid"] in series.GRIDS
        and a["source"] == series.BASE
        and a["plan"] == PARENT
        and a["native"] == m["fftw"]["native"]
        and a["driver"] == m["program"]
        and a["program"] == digest(preflight.__file__)
        and a["audit"] == digest(audit.__file__)
        and a["variants"] == digest(series.__file__)
        and len(a["short"]) >= 2
        and all(q["passed"] for q in a["short"].values()),
        "Mismatched preflight",
    )
    return a
