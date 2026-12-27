"""Independent rank, response and short-range checks. Each engine run is a subprocess."""

from __future__ import annotations

import argparse
import shutil
from functools import lru_cache
from pathlib import Path

import native_moments as bent
import native_spherical as spherical
import numpy as np
import response_native as response
import torch
from frozen_coulomb import PANEL
from pair_panel import digest, read, write
from verify_moments import vectors

import native_penetration as penetration
import native_response as induction
import native_switches as switches
from axes import basis, moments
from medium import cluster
from medium.deploy import Predictor
from medium.shards import load
from medium.validate_reference import checked
from native_medium import checked_engine
from predict import axes_for
from reference import ELEMENTS

ALPHA_DATA = {
    "graphs": "a528febff09f51a28ec08193f2252c889c01e98476d8862e03172aca83b03cd3",
    "tensors": "8528b443e8edaa83649b9d63231f03b8376028ea4b79d74a1887ccec05d21dee",
    "response_tables": "82097c2f37bd1145c20e25cbe950fec2fa7e078b8dc45a36cdce09daad915642",
}


def loader(weights, info):
    @lru_cache(maxsize=6)
    def get(elements, task):
        net, summary = load(weights / "b8m", elements, task, expected_hash=info["manifest"])
        if summary["source"] != info["source"]:
            raise ValueError("Invalid trial")
        return net, summary

    return get


def run_export(get, weights, request, target):
    el, task = cluster.selection(request)
    net, summary = get(tuple(el), task)
    result = cluster.export(request, Predictor(net), summary, target, weights / "b8m")
    if result["subnetwork"]["used"] != summary["used"]:
        raise ValueError("Wrong file selection")
    return result


@torch.inference_mode()
def moments_check(get):
    full, _ = get(ELEMENTS, "joint")
    maximum = 0.0
    for name in bent.SPECIES:
        g = bent.molecule(name)
        parent = full(g, reference=True)["physical"]
        recipe = axes_for(g)
        for rank, profile in enumerate(("point", "dipole", "quadrupole")):
            part, meta = get(tuple(sorted(set(g["z"].tolist()))), profile)
            if (
                "cloud.pt" in meta["used"]
                or ("dipole.pt" in meta["used"]) != (rank >= 1)
                or ("quadrupole.pt" in meta["used"]) != (rank >= 2)
            ):
                raise ValueError("A disabled head was loaded")
            obj = cluster.moments(g, part(g, reference=True)["physical"], rank)
            q = torch.tensor(obj["q_e"], dtype=torch.double)
            coeff = torch.tensor(obj["coefficients"], dtype=torch.double)
            torch.testing.assert_close(q, parent["charge"], rtol=0, atol=1e-12)
            for x in (
                switches.BASE[:3],
                switches.THIRD,
                switches.SULFIDE,
                switches.SULFIDE @ switches.TURN,
            ):
                pos = torch.from_numpy(x)
                mu, tensor = moments(parent["coefficients"], *basis(pos, recipe))
                m, t = vectors(pos, coeff)
                maximum = max(
                    maximum,
                    float((mu * (rank >= 1) - m).abs().max()),
                    float((tensor * (rank >= 2) - 3 * t).abs().max()),
                )
    if not maximum < 1e-11:
        raise ValueError("Incorrect truncated multipoles")
    return maximum


def prepare_bent(folder, get, weights, info):
    qa = moments_check(get)
    cases = []
    for family, state, items in switches.structures():
        for polar in [False] if family == "mixed" else [False, True]:
            for rank in range(3):
                req = dict(
                    profile=bent.PROFILE,
                    components=items,
                    electrostatics=dict(permanent_rank=rank, polarization=polar, penetration=False),
                    response=bent.RESPONSE if polar else None,
                )
                label = f"{family}/r{rank}-p{int(polar)}/{state}"
                result = run_export(get, weights, req, folder / label)
                if (
                    result["inferences"] != 1 + (family == "mixed")
                    or result["network"] != info["source"]
                ):
                    raise ValueError("Wrong number of templates")
                cases.append(dict(label=label, hash=digest(folder / label / "manifest.json")))
    if len(cases) != 75:
        raise ValueError("Missing switches")
    write(folder / "catalogue.json", dict(weights=info["source"], head_error=qa, cases=cases))


def prepare_response(folder, get, weights, info, base):
    for k, h in ALPHA_DATA.items():
        checked(base / ("analysis/" + k + ".json"), h)
    coord = induction.starting(base)
    expected = read(base / "analysis/response_tables.json")["context"]
    cases = []
    signatures = {}
    common = 0.0
    for group, pair in induction.PAIRS.items():
        for shape in induction.SHAPES:
            for on in (False, True):
                req = dict(
                    profile=response.PROFILE,
                    components=induction.layout(coord, pair, shape),
                    electrostatics=dict(permanent_rank=0, polarization=on, penetration=False),
                )
                label = f"{group}/r0-p{int(on)}/{shape}"
                result = run_export(get, weights, req, folder / label)
                if (
                    bool(result["response"]) != on
                    or result["parent"] != info["source"]
                    or ("response" in result["subnetwork"]) != on
                ):
                    raise ValueError("Unexpected response usage")
                tables = read(folder / label / "sites.json")
                if set(tables) != set(pair):
                    raise ValueError("Wrong response templates")
                for k, t in tables.items():
                    if k in expected and on:
                        np.testing.assert_allclose(
                            t["alpha_A3"], expected[k]["alpha"], rtol=0, atol=1e-11
                        )
                    for col in ("q_e", "alpha_A3") if on else ("q_e",):
                        observed = np.array(t[col])
                        old = signatures.setdefault((k, col), observed)
                        common = max(common, float(abs(observed - old).max()))
                cases.append(dict(label=label, hash=digest(folder / label / "manifest.json")))
    if common >= 1e-11:
        raise ValueError("Parameter dependence on context or coordinates")
    write(
        folder / "catalogue.json",
        dict(
            cases=cases,
            profiles=len(induction.PAIRS),
            geometries=list(induction.SHAPES),
            parent=info["source"],
            response=response.CHOSEN,
            spread=common,
        ),
    )


def prepare_sites(folder, get, info, pen, contacts):
    path = pen / "probes/panel.json"
    panel = read(path, PANEL)
    dest = folder.parent / "probes"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(path, dest / "panel.json")
    book = read(contacts)
    if book["source"] != info["source"] or book["manifest"] != info["manifest"]:
        raise ValueError("Different site model")
    base = book["tables"]["scan"]
    tables = {}
    for name, item in panel["monomers"].items():
        for on in (False, True):
            model, _ = get(tuple(sorted(set(item["z"]))), "cloud" if on else "point")
            site = spherical.predict_sites(item["smiles"], Predictor(model), on)
            match = base[name]
            if site["z"] != match["z"] or site["smiles"] != match["smiles"]:
                raise ValueError("Changed dimer fragment")
            np.testing.assert_allclose(site["q_e"], match["q"], rtol=0, atol=1e-12)
            if on:
                np.testing.assert_allclose(site["core_e"], match["core"], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(site["exponent_inv_A"], match["grid"])
                np.testing.assert_allclose(
                    site["q_e"], tables[name, False]["q_e"], rtol=0, atol=1e-12
                )
            tables[name, on] = site
    penetration.write_scans(panel, tables, folder, False, info["source"], digest(contacts))


def run(a):
    engine = a.engine.resolve()
    checked_engine(engine)
    root = a.root
    out = root / "profiles"
    out.mkdir(exist_ok=True)
    weights = a.weights or root / "shards"
    info = read(root / "analysis/frozen.json")
    get = loader(weights, info)
    contacts = root / "contacts/sites.json"
    src = out / a.task
    dest = out / (a.task + ".json")
    if src.exists():
        raise FileExistsError(src)
    if a.task == "bent":
        prepare_bent(src, get, weights, info)
        switches.replay(src, engine, dest, a.library_path)
    elif a.task == "response":
        prepare_response(src, get, weights, info, a.response)
        induction.replay(src, engine, a.library_path, dest)
    else:
        prepare_sites(src, get, info, a.penetration, contacts)
        penetration.replay(
            src, engine, a.library_path, dest, False, a.workers, sites=digest(contacts)
        )
    print("verified", a.task, digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("bent", "response", "penetration"))
    for arg in ("root", "response", "penetration", "engine"):
        p.add_argument(arg, type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--library-path", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a)
