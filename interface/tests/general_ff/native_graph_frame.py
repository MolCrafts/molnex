"""Check exact graph multipoles in a separately compiled LAMMPS AMOEBA reader."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_angle_release as runner
import native_short_range as reader
from field_response import common as c
from graph_frame import build, convert
from native_rank.validation import bodies, peak
from offline import outputs
from paired_overlap import export
from rank_cluster import validation
from split_readout.kernel import checked

KERNEL = "2876f1e0b16b2f0e2be30d5b117bc9286d7cf361e38c6b9d325159d396230740"
BUILT = "99a28c02d7fb0bf8ffc2a5c1d89b91431f0e36fbbd10dd1ac0fab6f0f3e4a157"
CASES = "6d1c09549a669fb1f2923581821add1bbfd06ada738d2d797b0186b92d234da8"
FIXTURE = "2f189a4ae36f13eae187829101a0b24a070622a972d85c3faac1c04f115b4d4e"
NATIVE = "bd44d8f94bd162a2146d91c7f45cfbf4d8550958006a6654f1c2fab99b25e05f"


def signature(root, binary):
    manifest = c.read(root / "records/build.json", BUILT)
    kernel = c.read(root / "records/kernel.json", KERNEL)
    checked(
        manifest["builds"]["graph"]["executable"] == c.digest(binary) == NATIVE
        and kernel["build"] == BUILT
        and manifest["program"] == c.digest(build.__file__)
        and manifest["header"] == c.digest(build.HEADER)
        and c.digest(root / "evidence/spec.md") == build.SPEC
        and kernel["maximum"]["ad"] < 1.0e-9,
        "Unverified native graph kernel",
    )
    return dict(
        engine=NATIVE,
        source=CASES,
        fixture=FIXTURE,
        program=c.digest(__file__),
        kernel=KERNEL,
        build=BUILT,
        converter=c.digest(convert.__file__),
        runner=c.digest(runner.__file__),
        validation=c.digest(validation.__file__),
    )


def reference(params, x):
    ref, forces, _ = validation.evaluate(params, x, original=True)
    if "contact" in params:
        left, right = params["molecules"].values()
        val, grad = export.analytic(
            x, dict(left, contact_readout=params["contact"]["coefficients"]), right
        )
        forces += grad
        ref[:, 2] += val
    return ref, forces


def terms(energy):
    return energy[:, [7, 8, 3]]


def errors(params, x, f, thermo):
    ref, grad = reference(params, x)
    force, torque = bodies(params, x, f - grad)
    return dict(
        energy=peak(thermo[:, 1] - ref.sum(1)),
        terms=peak(terms(thermo) - ref),
        force=peak(f - grad),
        net=peak(force),
        torque=peak(torque),
        system_force=peak(f.sum(1)),
        system_torque=peak(np.cross(x, f).sum(1)),
    )


def execute(src, binary, dest):
    info, deck = outputs.readback(src)
    params = c.read(src / "parameters.json", deck["parameters"])
    checked(
        not info["axes"]["projected"]
        and not deck["steps"]
        and not info["graph_calls_per_step"]
        and not deck["network_calls_per_step"]
        and deck["amoeba"],
        "Unsupported frame or dynamics",
    )
    text, proof = runner.engine_case(binary, src, dest, deck["files"], 1)
    x, f, t = reader.frames(dest / "frames.dump", text, len(params["initial"]), 0, True)
    np.testing.assert_allclose(x[0], params["initial"], atol=1.0e-10, rtol=0)
    e = t[0, 1] - params["interaction"]["reference_pe"]
    printed = [
        float(l.split()[-1])
        for l in text.splitlines()
        if l.startswith("Rigid interaction kcal/mol ")
    ]
    checked(
        len(printed) == 1 and abs(e - printed[0]) < 1.0e-9 and "Total wall time:" in text,
        "Missing LAMMPS record",
    )
    error = errors(params, x, f, t)
    n = len(params["molecules"]["left"]["z"])
    vec = np.r_[e, 0.5 * (f[0, n:].sum(0) - f[0, :n].sum(0))]
    return error, vec, f[0], proof, terms(t)[0]


def single(a, label, row, data):
    source = a.suite / label
    parent = c.read(source / "inference.json", row["info"])
    original = c.read(source / "deck.json", parent["deck"])
    with tempfile.TemporaryDirectory(dir=a.work) as tmp:
        tmp = Path(tmp)
        raw = tmp / "exact"
        token = convert.convert(source, raw)
        new = c.read(raw / "inference.json", token)
        newdeck = c.read(raw / "deck.json", new["deck"])
        mask = new["axes"]["recovered"]
        changes = [k for k, p in original["files"].items() if p != newdeck["files"][k]]
        checked(
            changes == (["system.prm"] if mask else [])
            and len(mask) == len(parent["axes"]["projected"])
            and new["axes"]["graph_sites"] == new["axes"]["atoms"],
            "Unexpected input difference",
        )
        ready = tmp / "compact"
        outputs.compact(raw, ready)
        dest = tmp / "actual"
        error, vec, atom, proof, parts = execute(ready, a.binary, dest)
        # Keep engine records and signs, but do not store a duplicate of every table.
        receipt = a.work / label
        receipt.mkdir()
        for name in ("frames.dump", "log.lammps", "system.prm", "system.in"):
            (dest / name).rename(receipt / name)
        for name in ("inference.json", "parameters.json", "deck.json", "sections.json"):
            (ready / name).rename(receipt / name)
        checked(
            c.digest(receipt / "frames.dump") == proof["dump"]
            and c.digest(receipt / "log.lammps") == proof["log"],
            "Unverified files",
        )
    expected = np.asarray(data["expected"][row["mode"]][0])
    if row["change"]:
        atom = atom[::-1]
        vec[1:] *= -1
    error.update(
        predictive_energy=float(abs(expected[0] - vec[0])),
        predictive_force=peak(expected[1:] - vec[1:]),
    )
    for key, v in error.items():
        checked(
            0
            <= v
            < (
                1.0e-5
                if key in ("energy", "terms", "predictive_energy", "predictive_force")
                else 1.0e-4
            ),
            ("Native graph mismatch", label, key, v, error),
        )
    return dict(
        mode=row["mode"],
        source=row["info"],
        engine=proof,
        converted=token,
        sites=len(mask),
        error=error,
        terms=parts.tolist(),
        normalized=vec.tolist(),
        remap=row["change"],
        per_frame=0,
    ), atom


def run(a):
    torch.set_num_threads(1)
    proof = signature(a.root, a.binary)
    cases = c.read(a.suite / "record.json", CASES)["records"]
    data = c.read(a.parent / "evidence/requests.json", FIXTURE)["records"]
    a.work.mkdir()
    priority = [m + "-" + tag for m in "JSP" for tag in ("dev-2599", "dev-2863", "confirm-2913")]
    out = {}
    atoms = {}
    for label in priority + sorted(set(cases) - set(priority)):
        r = cases[label]
        case, atom = single(a, label, r, data[r["tag"]])
        if r["change"]:
            source = r["mode"] + "-" + r["tag"]
            case["swap"] = peak(atom - atoms[source])
            checked(case["swap"] < 1.0e-4, "Atomic permutation inconsistent")
        atoms[label] = atom
        out[label] = case
        print(len(out), label, case["sites"], case["error"]["force"])
    checked(
        len(out) == 116 and sum(bool(x["sites"]) for x in out.values()) == 63, "Wrong native census"
    )
    summary = {}
    for key in "JSP":
        v = [m for m in out.values() if m["mode"] == key]
        summary[key] = dict(
            count=len(v),
            changed=sum(bool(x["sites"]) for x in v),
            sites=sum(x["sites"] for x in v),
            worst={k: max(x["error"][k] for x in v) for k in v[0]["error"]},
            swap=max(x.get("swap", 0.0) for x in v),
        )
    print(summary)
    print(
        c.save(a.root / "records/engine.json", dict(signature=proof, records=out, summary=summary))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "suite", "binary", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
