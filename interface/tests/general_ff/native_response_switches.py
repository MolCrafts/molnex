"""Check response slicing, graph reuse and every permanent/penetration/response switch."""

from __future__ import annotations

import argparse
import itertools
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
import native_angle_release as engine
import native_short_range as reader
from native_rank import export
from nonbonded.identity import digest, read, save
from r1_response import generate, readout, three_body
from r1_response.readout import require
from rank_cluster import validation


def files(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def permutation(req):
    result = []
    for row in req["molecules"]:
        mol = chemistry.read_graph(row["smiles"])
        n = len(row["xyz"])
        require(mol.n_atoms == n, "Hydrogens lost")
        for atom in mol.atoms:
            atom["atom_map"] = n + 1 - atom.get("atom_map", 0)
        s = mp.io.smiles.write_smiles(
            mol, canonical=False, hydrogens="organic_subset", include_stereo=True
        )
        result.append(dict(smiles=s, xyz=row["xyz"][::-1]))
    return dict(req, molecules=result)


def check_params(folder, r):
    p = read(folder / "deck.json", r["deck"])
    m = read(folder / "parameters.json", p["parameters"])
    cfg = r["settings"]
    require(
        r["graphs"] == 2
        and r["copies"] == 3
        and p["network_calls_per_step"] == r["graph_calls_per_step"] == p["steps"] == 0
        and p["amoeba"] == export.use_amoeba(cfg)
        and (p["curves"] > 0) == cfg["penetration"],
        "Wrong switch routing or repeated graph",
    )
    first, second, last = m["molecules"].values()

    # Learned columns are identical. Rotating into a bonded native frame involves
    # coordinate subtraction, so translated copies can differ by roundoff here.
    def graph_values(t):
        return {k: v for k, v in t.items() if k != "frames"}

    require(
        graph_values(first) == graph_values(second) and last["smiles"] != first["smiles"],
        "Copy mismatch",
    )
    require(
        all(("frames" in t) == p["amoeba"] for t in (first, second, last)), "Unexpected site axes"
    )
    for a, b in zip(first.get("frames", []), second.get("frames", []), strict=True):
        require(
            set(a) == set(b) == {"atoms", "mu", "theta"} and a["atoms"] == b["atoms"],
            "Frame axes changed",
        )
        for k in ("mu", "theta"):
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-13)
    for t in (first, last):
        require(
            ("alpha" in t) == ("thole" in t) == cfg["polarization"]
            and ("grid" in t) == ("core" in t) == cfg["penetration"]
            and ("coeff" in t) == (cfg["permanent_rank"] > 0)
            and abs(sum(t["q"])) < 1e-10,
            "Wrong site output",
        )
    return p, m


def run_case(binary, base, src, meta):
    deck, params = check_params(src, meta)
    out = base / "engine"
    _, proof = engine.engine_case(binary, src, out, deck["files"], 1)
    text = (out / "log.lammps").read_text()
    require(
        text.startswith("LAMMPS (30 Sep 2026)")
        and "WARNING:" not in text
        and "ERROR:" not in text
        and "Total wall time:" in text
        and all(digest(out / k) == digest(src / k) == h for k, h in deck["files"].items()),
        "Native output",
    )
    xyz, force, t = reader.frames(
        out / "frames.dump", text, len(params["initial"]), 0, deck["amoeba"]
    )
    np.testing.assert_allclose(xyz[0], params["initial"], atol=1e-10, rtol=0)
    comp = validation.compare(params, xyz, force, t, 0)
    (line,) = [v for v in text.splitlines() if v.startswith("Rigid interaction kcal/mol ")]
    energy = float(line.split()[-1])
    require(abs(energy - t[0, 1] + meta["interaction"]["reference_pe"]) < 1e-9, "Offset mismatch")
    return dict(
        source=digest(src / "inference.json"),
        parameters=deck["parameters"],
        outputs=proof,
        physical=comp,
        energy=energy,
    ), params


def run(root, reference, weights, work, binary):
    torch.set_num_threads(1)
    parent = read(root / "records/native-full.json", three_body.TRIMERS)
    original = parent["cases"]["03b"]["parts"]["abc"]
    info = read(reference / "inference.json", original["inference"])
    req = read(reference / "request.json", info["request"])
    require(
        digest(binary) == parent["signature"]["engine"]
        and info["site_response"] == generate.RELEASE
        and digest(root / "evaluation/scores.json") == generate.EVIDENCE
        and digest(root / "evidence/spec.md") == readout.SPEC,
        "Wrong base or engine",
    )
    work.mkdir(parents=True)
    evidence = {}
    q = None
    alpha = None
    zero_plan = None
    for rank, pen, polar in itertools.product(range(3), (False, True), (False, True)):
        name = f"rank{rank}-pen{int(pen)}-polar{int(polar)}"
        query = dict(req, permanent_rank=rank, penetration=pen, polarization=polar)
        base = work / name
        src = base / "input"
        plan = generate.execute(weights, query)
        if not rank and not polar and not pen:
            zero_plan = plan
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            chosen = Path(tmp) / "slice"
            other = Path(tmp) / "reference"
            generate.execute(weights, query, chosen, slice_only=True)
            require(
                files(chosen) == plan["files"]
                and plan["elements"] == [1, 6, 8]
                and {k for k in plan["files"] if k.startswith("83A/")}
                == ({generate.META, generate.WEIGHTS} if polar else set())
                and ("site_response" in plan) == polar,
                "Unnecessary weights",
            )
            meta = generate.execute(chosen, query, src)
            if polar:
                generate.execute(weights, query, other)
            else:
                generate.cluster.execute(weights, query, other)
            require(files(src) == files(other), "Slice and full outputs differ")
            if polar:
                (chosen / generate.WEIGHTS).unlink()
                try:
                    generate.load(chosen, plan)
                except (ValueError, FileNotFoundError):
                    pass
                else:
                    raise ValueError("Missing response silently replaced")
        item, params = run_case(binary, base, src, meta)
        tables = list(params["molecules"].values())
        charges = np.concatenate([t["q"] for t in tables])
        q = charges if q is None else q
        np.testing.assert_allclose(q, charges, atol=1e-12, rtol=0)
        if polar:
            sites = np.concatenate([t["alpha"] for t in tables])
            alpha = sites if alpha is None else alpha
            np.testing.assert_allclose(sites, alpha, atol=1e-12, rtol=0)
        if rank == 2 and not pen and polar:
            require(abs(item["energy"] - original["interaction"]) < 1e-9, "Slice changed energy")
            new = work / "renumber"
            swapped = generate.execute(weights, permutation(query), new / "input")
            changed, renum = run_case(binary, new, new / "input", swapped)
            require(abs(changed["energy"] - item["energy"]) < 1e-8, "Numbering changed energy")
            for a, b in zip(tables, renum["molecules"].values(), strict=True):
                for key in ("z", "alpha", "q"):
                    np.testing.assert_allclose(a[key], b[key][::-1], atol=1e-10, rtol=0)
        evidence[name] = dict(item, plan=plan)
        print(
            name,
            item["physical"]["maximum"]["energy"],
            item["physical"]["maximum"]["force"],
            flush=True,
        )
    require(
        len(evidence) == 12
        and all(set(zero_plan["files"]) <= set(z["plan"]["files"]) for z in evidence.values()),
        "Wrong rank hierarchy",
    )
    h = root / "records/switches.json"
    require(not h.exists(), "Existing results")
    print(
        save(
            h,
            dict(
                parent=three_body.TRIMERS,
                driver=digest(__file__),
                binary=digest(binary),
                source=digest(generate.__file__),
                cases=evidence,
                renumber=changed,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "reference", "weights", "work", "binary"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
