"""Check a frozen response decomposition against existing static LAMMPS evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response import induced, rewrite
from field_response.common import require
from native_rank import reference
from rank_cluster import validation
from response_transfer import decompose as d

PLAN = "ef46735470c08f1c23d8b32e8df62db4d400b38cf4a6b18761a5d1404ab4c0f0"
FIT = "6213ef19b4f73f102752c42ea02a24d3a894812aae3b782a3359b3acd85955a9"
RESULTS = "2ecd5363b63c8c81f86753748b1a6a0e6c0ab766cd7b82812b097e2361a6a827"
NATIVE = "16eecd533574b00628077634e1273becc6bc99533bbbdc9ce9aa598f631b1857"
REF = "200abbab1910a2adb0a4f1b1069895124b7dbbe40aefa8a59c077c82293e727c"
MASK = "01471aeb527e2a6d863b27d65a61e92746dc3c8b3398cb0a3784346a50134eb6"
SITES = "c27024010ccbd20519df7d62ae3e4da7b4bbe2dff765d68aaa44012b001e7b4b"
OP = "277d2fc309096f5bec32899a985e9653fdf6481c4fcbbd00442f52fdfcb71fc5"
PARTS = ("abc", "ab", "bc", "ca")


def load(root, source):
    require(
        c.digest(root / "evidence/spec.md") == PLAN
        and c.digest(reference.__file__) == REF
        and c.digest(validation.__file__) == MASK
        and c.digest(rewrite.__file__) == SITES
        and c.digest(induced.__file__) == OP
        and reference.THOLE == d.THOLE
        and reference.ELECTRIC == d.ELECTRIC,
        "Inconsistent conventions",
    )
    graphs, solutions = rewrite.inputs(source, FIT)
    original = c.read(source / "records/results.json", RESULTS)
    native = c.read(source / "records/native-full.json", NATIVE)
    require(
        original["solutions"] == FIT
        and original["native"] == NATIVE
        and native["signature"]["solutions"] == FIT
        and native["signature"]["rewrite"] == SITES
        and set(native["cases"])
        == set(original["values"])
        == {f"{n:02d}{s}" for n in range(1, 24) for s in "abc"},
        "Incomplete reference",
    )
    return graphs, solutions, original["values"], native["cases"]


def frame(folder, part, graphs, solutions):
    a = folder / "input"
    state = c.read(a / "inference.json", part["inference"])
    layout = c.read(a / "deck.json", state["deck"])
    params = c.read(a / "parameters.json", layout["parameters"])
    require(
        c.read(folder / "result.json") == part
        and c.digest(folder / "engine/log.lammps") == part["log"]
        and c.digest(folder / "engine/frames.dump") == part["frames"]
        and all(c.digest(a / k) == v for k, v in layout["files"].items())
        and params["settings"]
        == dict(permanent_rank=2, penetration=False, polarization=True, short_range="off")
        and params["profile"] == "gas22"
        and not layout["steps"]
        and not layout["network_calls_per_step"],
        "Changed geometry or native identity",
    )
    tables = params["molecules"]
    count = [len(v["z"]) for v in tables.values()]
    owners = np.repeat(np.arange(len(count)), count)
    xyz = np.array(params["initial"], dtype=float)
    x, _, _, q, _, _, cross, alpha, electric = reference.inputs(params, xyz[None])
    dip, quad = reference.moments(tables, x, False)
    work = validation.energy_mask(tables, cross) & ~cross
    current = d.Frame(
        xyz, owners, q.numpy(), dip.detach().numpy()[0], quad.detach().numpy()[0], work.numpy()
    )
    np.testing.assert_array_equal(cross.numpy(), current.cross)
    require(electric == d.ELECTRIC, "Unexpected electrostatic conversion")
    alphas = {name: [] for name in d.LABELS}
    for entry in tables.values():
        plan = graphs["maps"][entry["smiles"]]
        index = plan["index"]
        order = np.asarray(plan["to_parent"])
        ref = graphs["records"][index]
        require(
            sorted(order.tolist()) == list(range(len(entry["z"])))
            and entry["z"] == np.asarray(ref["z"])[order].tolist()
            and entry["thole"] == d.THOLE,
            "Different atomic order",
        )
        for key in alphas:
            values = solutions[index]["values"][key]["alpha"]
            alphas[key].extend(np.asarray(values)[order])
    alphas = {k: np.asarray(v) for k, v in alphas.items()}
    np.testing.assert_array_equal(alpha.numpy(), alphas["gradient"])
    return current, alphas


def summary(records, ids):
    stats = {}
    for name in d.LABELS:
        arms = [records[k]["models"][name] for k in ids]
        shift = np.array([[v["mae_shift"][a] for a in d.AXES] for v in arms])
        energy = np.array([[v["total_shift"][a] for a in d.AXES] for v in arms])
        error = np.array([v["error"] for v in arms])
        leading = np.array(
            [
                abs(v["leading"] - records[k]["reference"])
                for k, v in zip(ids, arms, strict=True)
            ]
        )
        stats[name] = dict(
            mae=float(abs(error).mean()),
            bias=float(error.mean()),
            isolated_mae=float(leading.mean()),
            mae_shift=shift.mean(0).tolist(),
            absolute_shift=abs(energy).mean(0).tolist(),
            mean_energy_shift=energy.mean(0).tolist(),
            worst=ids[int(abs(error).argmax())],
        )
    for values in stats.values():
        require(
            abs(sum(values["mae_shift"]) - values["mae"] + stats["element"]["mae"]) < 1e-9,
            "Unclosed MAE",
        )
    return dict(cases=len(ids), crystals=len(set(k[:2] for k in ids)), models=stats)


def run(root, source, work):
    torch.set_num_threads(1)
    graphs, solutions, original, actual = load(root, source)
    out = {}
    residual = 0.0
    discrepancy = 0.0
    endpoint = 0.0
    specific = 0.0
    for tag in sorted(original):
        clusters = {}
        for unit in PARTS:
            current, alphas = frame(
                work / "gradient" / tag / unit,
                actual[tag]["gradient"]["parts"][unit],
                graphs,
                solutions,
            )
            tables, r = d.layout(current, alphas)
            clusters[unit] = tables
            residual = max(residual, r)
            for arm in induced.ARMS:
                exact = actual[tag][arm]["parts"][unit]["terms"][1]
                difference = abs(tables[arm]["values"][-1] - exact)
                require(
                    difference < 1e-7, ("Native induction mismatch", tag, unit, arm, difference)
                )
                specific = max(specific, difference)
        target = original[tag]["reference"]
        models, err = d.nonadditive(clusters, target)
        discrepancy = max(discrepancy, err)
        for key, values in models.items():
            delta = abs(values["nonadditive"] - original[tag][key])
            require(delta < 1e-7, ("Native three-body mismatch", tag, key, delta))
            endpoint = max(endpoint, delta)
        out[tag] = dict(models=models, clusters=clusters, reference=target)
        if len(out) % 10 == 0:
            print(len(out), residual, endpoint, flush=True)
    groups = {}
    for name, accept in (
        ("all", lambda k: True),
        ("water", lambda k: k.startswith("01")),
        ("other", lambda k: not k.startswith("01")),
    ):
        groups[name] = summary(out, [k for k in sorted(out) if accept(k)])
        print(name, groups[name]["models"]["gradient"], flush=True)
    message = dict(
        spec=PLAN,
        fit=FIT,
        results=RESULTS,
        native=NATIVE,
        source=c.digest(__file__),
        analysis=c.digest(d.__file__),
        axes=list(d.AXES),
        records=out,
        groups=groups,
        checks=dict(
            residual=residual, isolated=discrepancy, endpoint=endpoint, induction=specific
        ),
    )
    print(c.save(root / "records/results.json", message))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "work"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
