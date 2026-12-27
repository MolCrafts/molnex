"""Exercise a frozen graph table against an unmodified standalone LAMMPS executable."""

from __future__ import annotations

import argparse
import copy
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from bonded_profiles import mixture, models, render, tabulate, vdw
from bonded_profiles import physics as h
from field_response.common import digest, read, require, save
from native_tables import frames

ENGINE = "404aa95a56f27f2a9a862a7ba17cf555828dc0b35d2525eb11f24b0d2bc742ca"
EXTRA = {
    "phenol": "Oc1ccccc1",
    "three": "C1CC1",
    "sulfone": "CS(C)(=O)=O",
    "nitrile": "CC#N",
    "ethylene": "C=C",
    "pyridine": "n1ccccc1",
    "four": "C1CCC1",
    "ester": "CC(=O)OC",
    "alkene": "F/C=C/Br",
    "ether": "COC",
    "five": "C1CCCC1",
    "water": "O",
    "dihydrogen": "[H][H]",
}


def extra_pose(label, smiles):
    mol = models.parse(tabulate.mapped(smiles))
    x = chemistry.coordinates(mol, 140)
    # Avoid making the analytic comparison depend on a perfectly linear starting angle.
    x += np.random.default_rng(140).normal(0, 0.009, x.shape)
    return dict(
        template=label,
        atoms=[
            [i + 1, a["atomic_number"], *v.tolist()]
            for i, (a, v) in enumerate(zip(mol.atoms, x, strict=True))
        ],
    )


def panel(kit):
    templates = read(kit / "examples/effective-0-off/topology.json")["templates"]
    poses = read(kit / "examples/poses.json")["instances"]
    more = [extra_pose(k, v) for k, v in EXTRA.items()]
    cases = {a["template"]: dict(instances=[a]) for a in [*poses, *more]}
    cases["mixture"] = dict(instances=poses)
    permuted = copy.deepcopy(poses)
    for instance in permuted:
        instance["atoms"].reverse()
    cases["reordered"] = dict(instances=permuted)
    return dict(templates={**templates, **EXTRA}), cases


def reference(table, graphs, poses, profile):
    intramolecular = np.zeros(6)
    groups = []
    all_x, all_f, q, s, e = [], [], [], [], []
    for i, item in enumerate(poses["instances"]):
        key = item["template"]
        _, g, c, _ = graphs[key]
        x = np.array(render.geometry(table["templates"][key], item), dtype=float)
        a, f = h.evaluate(g, x[None], c, profile)
        intramolecular += a[0]
        groups.extend([i] * len(x))
        all_x.extend(x)
        all_f.extend(f[0])
        q.extend(g.charge)
        s.extend(g.sigma)
        e.extend(g.well)
    force = np.asarray(all_f)
    if len(poses["instances"]) > 1:
        i, j = np.triu_indices(len(groups), 1)
        other = np.not_equal(np.array(groups)[i], np.array(groups)[j])
        i, j = i[other], j[other]
        q, s, e = map(np.asarray, (q, s, e))
        nb, df = h.pairwise(
            np.array(all_x)[None],
            np.column_stack([i, j]),
            q[i] * q[j],
            vdw.mix(s[i], s[j], profile.mix),
            np.sqrt(e[i] * e[j]),
        )
        force += df[0]
        intramolecular[-2:] += nb[0]
    return intramolecular, force


def engine(lmp, files, steps):
    with tempfile.TemporaryDirectory(prefix="classical-") as tmp:
        for k, v in files.items():
            Path(tmp, k).write_text(v)
        run = subprocess.run(
            [str(lmp), "-log", "none", "-in", "system.in"],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        text = run.stdout + run.stderr
        require(
            run.returncode == 0 and "WARNING" not in text and "ERROR" not in text, text[-2200:]
        )
        values = []
        for line in text.splitlines():
            words = line.split()
            if len(words) == 11 and words[0].isdigit():
                values.append(list(map(float, words)))
        rows = np.array(values)
        data = mp.io.read_lammps_data(Path(tmp, "system.data"), atom_style="full")
        force = frames.single_dump(
            Path(tmp, "forces.dat"), ("id", *frames.FORCE), data["atoms"].n_rows, step=steps
        )
        require(
            rows[0, 0] == 0
            and rows[-1, 0] == steps
            and np.isfinite(rows).all()
            and np.isfinite(force).all(),
            "Truncated output",
        )
        require(np.array_equal(force[:, 0], np.arange(1, len(force) + 1)), "Atom order")
        return rows, force[:, 1:]


def check(lmp, table, graphs, cases, key):
    errors = {}
    for label, pose in cases.items():
        profile = h.PROFILES[key]
        e, f = reference(table, graphs, pose, profile)
        files = render.render(table, pose, forces=True)
        if label == "reordered":
            require(
                files == render.render(table, cases["mixture"], forces=True), "Map dependence"
            )
        rows, forces = engine(lmp, files, 0)
        require(len(rows) == 1 and forces.shape == f.shape, "Wrong output shape")
        all_e = np.r_[e.sum(), e]
        delta = np.abs(rows[0, 1:8] - all_e)
        df = float(np.abs(forces - f).max())
        require(
            df < 2e-7 and float(delta.max()) < 1e-8, f"{key} {label} / {df}, {delta.tolist()}"
        )
        errors[label] = {"terms": delta.tolist(), "force": df, "atoms": len(f)}
    checks = {}
    for label in ("mixture", "phenol", "nitrile"):
        steps = 512
        rows, _ = engine(
            lmp, render.render(table, cases[label], steps=steps, forces=True), steps
        )
        drift = float(np.max(abs(rows[:, 9] - rows[0, 9])))
        scale = max(float(rows[:, 8].max()), 1.0)
        require(drift / scale < 0.005 and np.max(rows[:, 10]) < 2000, "Short NVE failed")
        checks[label] = dict(
            steps=steps,
            drift=drift,
            relative_to_peak_ke=drift / scale,
            max_K=float(rows[:, 10].max()),
        )
    return dict(
        cases=len(errors),
        max_E=float(np.max([r["terms"] for r in errors.values()])),
        max_F=max(r["force"] for r in errors.values()),
        nve=checks,
        energy_columns=["total", "bond", "angle", "proper", "improper", "LJ", "Coulomb"],
        peak=np.max([r["terms"] for r in errors.values()], axis=0).tolist(),
        instances=sum(r["atoms"] for r in errors.values()),
    )


def invalid(table, cases):
    n = 0
    for code in (
        "template",
        "element",
        "atom",
        "coordinate",
        "missing",
        "net",
        "lj",
        "scale",
        "duplicate",
        "overlap",
        "units",
        "axis",
    ):
        pose = copy.deepcopy(cases["mixture"])
        t = copy.deepcopy(table)
        a = pose["instances"][0]
        row = t["templates"][a["template"]]
        if code == "template":
            a["template"] = "none"
        elif code == "element":
            a["atoms"][0][1] = 5
        elif code == "atom":
            a["atoms"][0][0] = 2
        elif code == "coordinate":
            a["atoms"][1][3] = float("nan")
        elif code == "missing":
            row["angle"].pop()
        elif code == "net":
            row["charge_e"][0] += 0.1
        elif code == "lj":
            row["sigma_A"][0] = -1
        elif code == "scale":
            t["scale14"][0] = 0.49
        elif code == "units":
            for atom in a["atoms"]:
                atom[2:] = [u / 10 for u in atom[2:]]
        elif code == "axis":
            i, j, k = row["angle"][0][0]
            pos = {q[0]: q for q in a["atoms"]}
            pos[k][2:] = (2 * np.array(pos[j][2:]) - np.array(pos[i][2:])).tolist()
        elif code == "duplicate":
            row["bond"].append(row["bond"][0])
        else:
            a["atoms"][0][2:] = a["atoms"][1][2:]
        try:
            render.render(t, pose)
        except ValueError:
            n += 1
        else:
            raise ValueError("Incorrectly accepted " + code)
    return n


def run(a):
    torch.set_num_threads(1)
    require(digest(a.lmp) == ENGINE, "Unverified engine")
    proof = read(a.folder / "settings.json")
    nets = mixture.networks(a.folder, proof)
    tables = models.pair_tables(a.folder / "contact.json")
    request, cases = panel(a.kit)
    result = {}
    for key in h.PROFILES:
        data, graphs = tabulate.assemble(
            request, nets, a.kit / "weights", tables, key, proof["settings"]
        )
        with tempfile.TemporaryDirectory(prefix="models-") as tmp:
            path = Path(tmp, "static")
            stamp = render.save_table(path, data)
            table = render.read_table(path)
            require(table == data, "Corrupt rendering")
            (path / "table.json").write_bytes(render.encode({}))
            try:
                render.read_table(path)
            except ValueError:
                pass
            else:
                raise ValueError("Corrupt table was accepted")
        n = invalid(table, cases)
        v = check(a.lmp, table, graphs, cases, key)
        result[key] = dict(sha=stamp, rejected=n + 1, **v)
        print(key, v["cases"], v["max_E"], v["max_F"], v["nve"], flush=True)
    print(
        save(
            a.out,
            dict(
                program=digest(__file__),
                renderer=digest(render.__file__),
                compiler=digest(tabulate.__file__),
                mixture=digest(mixture.__file__),
                models=digest(a.folder / "settings.json"),
                engine=ENGINE,
                inputs=list(cases),
                results=result,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "folder", "lmp", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
