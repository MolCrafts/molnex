"""Compare fixed site fields under shared, stable reciprocal response operators."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import calibrate as fit
from local_readout import design as k
from local_readout import physics as p
from response_transfer import decompose as d
from site_fields import bounds as b

SPEC = "1fa2b93db6c8d5810bbc3501f4106ad6319f5e060acd848e7ad96c196e45a985"
READOUT = "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca"
PINS = (
    "0048094b478df6cecd249ff7d360d16e45f9ee9c9a4bfc291a64fbf42b8cdad1",
    "2e53584bae22d814720eb1d936001040b2df3aca13ceef0fdd3c20ea1d15442f",
    "3e3818cf750150d90c23a7323cc4ff937b7273ad4dec336eeb693619ea1203be",
)


def source(t, x, sets):
    args = p.inputs(t, x, sets)
    alpha = torch.tensor(t["alpha"] * 2, dtype=torch.float64)
    g = torch.tensor(t["thole"], dtype=torch.float64)
    f, h = p.interaction(*args, alpha, g)
    field = f[:, :3, 3:].sum(2).reshape(3, 8, 9).numpy()
    local = h[0, :9, :9].numpy()
    require(np.linalg.eigvalsh(local).min() > 0, "Unstable native readout")
    coords, q, dip, quad = (a.numpy() for a in args)
    point = []
    for i, r in enumerate(coords):
        frame = d.Frame(r, np.repeat([0, 1], 3), q, dip[i], quad[i], np.zeros((6, 6), bool))
        point.append(d.source(frame)[:3, 3:].sum(1).ravel())
    return np.array(point).reshape(3, 8, 9), field, np.linalg.inv(local)


def inputs(root, parent):
    require(
        tuple(c.digest(m.__file__) for m in (k, p, fit)) == PINS,
        "Changed static field evaluation",
    )
    models = fit.load(root, READOUT)
    recorded = c.read(root / "records/readout.json", READOUT)["arms"]
    x, _, _, sets, u, matrices = fit.data(root, parent)
    labels = c.read(root / "records/supervision.json", fit.DATA)
    frozen = []
    for i, stamp in enumerate(labels["shells"]):
        block = c.read(root / f"records/set-{i}.json", stamp)
        require(
            max(case["difference"] for case in block["cases"]) < 1e-8,
            "Unverified reference field",
        )
        frozen.append([row["field"] for row in block["cases"]])
    frozen = np.asarray(frozen).reshape(3, 8, 9)
    fields = dict(density=frozen)
    native = {}
    for name in k.ARMS:
        point, force, b0 = source(models[name], x, sets)
        fields[name] = force
        if name in ("base", "moment"):
            fields["point_" + name] = point
        else:
            np.testing.assert_array_equal(fields["point_moment"], point)
        native[name] = b0
    return fields, native, (u, *matrices), recorded


def stack(force):
    return (np.tile(np.eye(3), (3, 1)), *(np.sqrt(d.ELECTRIC) * v.T for v in force))


def evaluate(all_fields, native, ref, recorded):
    out = {}
    for name, force in all_fields.items():
        f = stack(force)
        rel = [
            float(np.linalg.norm(v - w) / np.linalg.norm(w))
            for v, w in zip(force, all_fields["density"], strict=True)
        ]
        direct = {}
        for key, b0 in native.items():
            direct[key] = b.report(b0, f, ref)
            if name == key:
                original = recorded[key]
                for v, m in zip(f, (original["uniform"], *original["response"]), strict=True):
                    np.testing.assert_allclose(v.T @ b0 @ v, m, rtol=0, atol=1e-10)
                np.testing.assert_allclose(
                    [v["relative"] for v in direct[key]["blocks"]],
                    original["errors"],
                    rtol=0,
                    atol=1e-10,
                )
        relaxed = b.Design(f, ref, False).unrestricted()
        fixed = b.Design(f, ref)
        symmetric = fixed.unrestricted()
        stable = fixed.constrained()
        near = b.Design(f[1:2], ref[1:2]).unrestricted()
        require(
            relaxed["dimension"] == 45
            and symmetric["dimension"] == near["dimension"] == 16
            and relaxed["rms"] <= symmetric["rms"] + 1e-9
            and symmetric["rms"] <= stable["rms"] + 1e-9
            and stable["rms"] <= min(v["rms"] for v in direct.values()) + 1e-8
            and near["rms"] <= 2 * symmetric["rms"] + 1e-9,
            "Inconsistent relaxation",
        )
        out[name] = dict(
            direct=direct,
            field_errors=rel,
            reciprocal=relaxed,
            symmetric=symmetric,
            stable=stable,
            near=near,
        )
        print(
            name,
            "input",
            rel,
            "direct",
            direct["joint"]["rms"],
            "all",
            relaxed["rms"],
            symmetric["rms"],
            stable["rms"],
            "near",
            near["rms"],
            "certificate",
            stable["certificate"]["gap"],
            stable["iterations"],
            flush=True,
        )
    return out


def run(root, readout, parent):
    torch.set_num_threads(1)
    require(c.digest(root / "evidence/spec.md") == SPEC, "Unknown 93 protocol")
    fields, native, ref, recorded = inputs(readout, parent)
    report = evaluate(fields, native, ref, recorded)
    data = dict(
        header=dict(
            spec=SPEC,
            reference=fit.DATA,
            readout=READOUT,
            operator=c.digest(b.__file__),
            program=c.digest(__file__),
            distance=list(k.DISTANCES),
            units=d.ELECTRIC,
        ),
        models=report,
        scope="training only",
    )
    print(c.save(root / "records/results.json", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "readout", "parent"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
