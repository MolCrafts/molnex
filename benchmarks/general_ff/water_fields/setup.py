"""Read only already verified water geometries and fix the separation transforms."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np

from field_response import common as c

SPEC = "521501b523a74bc5e278c95fad075c0b26ae8bc7e46f8adefb3294954b8da728"
ANALYSIS = "d575b2ac87e823ebfcab18e9771b04c53a802a222b8d6748be88e1cae717e6c6"
PROGRAM = "4529b979925a3c6a84c481f0fa2543cdf3b0af44cd2e85b8221bca3087a57c03"
SPLIT = "2fcae156db85093a944ef60e768beb920099ab5243d7a338c1933a1152dce9ea"
NATIVE = "16eecd533574b00628077634e1273becc6bc99533bbbdc9ce9aa598f631b1857"
SOLVER = "a2cd9eda4c8f63b54ea9c96638c2daf3f218c3d2a6b72d7a1b3d6f4fc7c1e5cf"
COMMON = "e7d4dc2af1e968ffd9e5bd527dc5369322541406be34024472e00546a1ccbb79"
TAGS = ("01a", "01b", "01c")
SCALES = (1.0, 1.35, 2.0)
KCAL = 627.5094740631


def geometry(root, source, work):
    c.require(
        c.digest(root / "evidence/spec.md") == SPEC and c.digest(c.__file__) == COMMON,
        "Unexpected protocol",
    )
    records = c.read(source / "records/native-full.json", NATIVE)["cases"]
    for tag in TAGS:
        folder = work / "gradient" / tag / "abc" / "input"
        token = records[tag]["gradient"]["parts"]["abc"]["inference"]
        a = c.read(folder / "inference.json", token)
        b = c.read(folder / "deck.json", a["deck"])
        params = c.read(folder / "parameters.json", b["parameters"])
        xyz = np.array(params["initial"], dtype=float)
        c.require(
            xyz.shape == (9, 3)
            and np.isfinite(xyz).all()
            and [t["z"] for t in params["molecules"].values()] == [[8, 1, 1]] * 3
            and not b["steps"]
            and not b["network_calls_per_step"],
            "Expected three rigid waters",
        )
        yield tag, xyz.reshape(3, 3, 3), b["parameters"]


def expand(xyz, scale):
    x = np.asarray(xyz, dtype=float)
    c.require(
        x.shape == (3, 3, 3) and np.isfinite(x).all() and scale in SCALES,
        "Invalid diagnostic geometry",
    )
    oxygen = x[:, 0]
    displacement = mp.op.center_points(oxygen)[0] * (scale - 1.0)
    moved = x + displacement[:, None, :]
    np.testing.assert_allclose(moved - moved[:, :1], x - x[:, :1], atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        moved[:, 0, None] - moved[None, :, 0],
        scale * (oxygen[:, None] - oxygen[None]),
        atol=1e-13,
        rtol=0,
    )
    return moved


def signature(code=c.digest):
    return dict(
        plan=SPEC,
        setup=code(Path(__file__)),
        source=NATIVE,
        analysis=ANALYSIS,
        operator=SPLIT,
        solver=code(Path(c.__file__).with_name("quantum.py")),
        common=code(c.__file__),
        scales=list(SCALES),
        conversion=KCAL,
    )
