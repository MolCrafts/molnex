"""Replay locked 78xC corrections using the stock LAMMPS gas16 evaluator and MolPy."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

import native_rerun
import native_split_batch as archive
import native_split_readout as runner
import paired_replay
from cluster_transfer import data
from coupled_fit import deck
from medium_contacts import panel
from nonbonded.identity import digest, read, save
from radial_roles import check, export, train
from rank_cluster import validation
from split_readout import curves, predict
from split_readout.kernel import checked

CHANNEL = {"J": "j88", "S": "s78xC", "P": "p78xC"}


def observe(folder, row, gen, engine):
    plan = deck.prepare(folder, row, gen, gen.mode, write_curves=export.write_curves)
    text, receipt, sections = paired_replay.engine(engine, folder / "scan", folder / "engine", plan)
    paired_replay.verify(folder / "engine", plan, sections)
    params, x, f, t, en = native_rerun.reload(folder, plan, text)
    checked(
        params["interaction"] == deck.cluster.reference_zero(params)
        and params["paired"] == gen.info
        and not plan["network_calls_per_frame"],
        "Different electrostatic reference or graph access",
    )
    np.testing.assert_allclose(x, row["x"], atol=1e-10, rtol=0)
    n = row["n"]
    co = np.array(next(iter(params["molecules"].values()))["radial_readout"])
    np.testing.assert_array_equal(co[:, :, :4], gen.full[:, :, :, 0])
    if gen.config != "J":
        np.testing.assert_array_equal(
            co[:, :, 4:], gen.full[:, :, :, curves.PROFILES.index(gen.config)]
        )
    energy, delta = export.analytic(x, n, co)
    raw = t.copy()
    raw[:, 1] -= energy
    raw[:, 3] -= energy
    clean = f - delta
    # The archived renderer's energy and force checks are independent of the
    # added table. Subtract its analytic value and gradient, then require all
    # original single-atom, torque and force tolerances to pass.
    saved = [
        validation.compare(params, x[i : i + 1], clean[i : i + 1], raw[i : i + 1], 0)
        for i in range(3)
    ]
    worst = {name: max(case["maximum"][name] for case in saved) for name in runner.LIMITS}
    force = 0.5 * (f[:, n:].sum(1) - f[:, :n].sum(1))
    return dict(
        engine=receipt,
        sections=sections,
        scan=digest(folder / "scan/scan.json"),
        input=plan["source"],
        maximum=worst,
        prediction=np.column_stack((en, force)).tolist(),
        correction=energy.tolist(),
        profile=gen.config,
        number=row["number"],
        key=row["key"],
        graph=gen.info,
        per_frame=0,
    )


def evidence(folder, params, key):
    """Check effective native switches, including the disabled polarizability rows."""
    sites = list(params["molecules"].values())
    polar = key == "P"
    checked(
        key in CHANNEL
        and len(sites) == 2
        and params["settings"]
        == dict(
            polarization=polar,
            permanent_rank=2,
            penetration=True,
            short_range="off" if key == "J" else "78A",
        )
        and all(
            ("alpha" in m) == ("thole" in m) == polar and ("abcd" in m) == (key != "J")
            for m in sites
        ),
        "Contradictory exported switches",
    )
    for name in ("scan", "engine"):
        p = folder / name
        (style,) = [
            line
            for line in (p / "system.in").read_text().splitlines()
            if line.startswith("pair_style ")
        ]
        checked(
            ("polar/rspace" in style.split()) == polar and "mpole/rspace" in style.split(),
            "Wrong LAMMPS interaction list",
        )
        rows = [
            line.split()
            for line in (p / "system.prm").read_text().splitlines()
            if line.startswith("polarize ")
        ]
        wanted = [
            (a, m["thole"]) if polar else (0.0, 0.0)
            for m in sites
            for a in m.get("alpha", [0.0] * len(m["z"]))
        ]
        checked(
            [int(x[1]) for x in rows] == list(range(1, 1 + sum(len(m["z"]) for m in sites)))
            and [(float(x[2]), float(x[3])) for x in rows] == wanted,
            "Different LAMMPS polarizabilities",
        )
    lines = (folder / "engine/log.lammps").read_text().splitlines()
    (ix,) = [
        i
        for i, line in enumerate(lines)
        if line.startswith("   Step") and line.split()[-1] == "v_interaction"
    ]
    columns = lines[ix].split()
    terms = np.loadtxt(lines[ix + 1 : ix + 4], ndmin=2)[
        :, [columns.index("c_parts[4]"), columns.index("c_parts[5]")]
    ]
    checked(
        terms.shape == (3, 2) and np.isfinite(terms).all() and (polar or not terms[:, 1].any()),
        "Unexpected polarization energy",
    )
    return terms.tolist()


def run_case(a, origin, folder, row, key, gen, token, expected):
    label = f"{key}-{row['number']:04d}"
    dst = folder / (label + ".zip")
    tmp = a.work / "scratch" / label
    if not dst.exists():
        checked(not tmp.exists(), ("Preserve the interrupted directory separately", tmp))
        result = observe(tmp, row, gen, a.binary)
        difference = runner.compare(result, expected)
        proof = save(tmp / "result.json", result)
        runner.sealed(tmp, row, gen, proof)
        params = read(tmp / "first/parameters.json")
        terms = evidence(tmp, params, key)
        deck = digest(tmp / "scan/system.table")
        np.save(tmp / "permanent.npy", gen.full[:, :, :, 0], allow_pickle=False)
        archive.packed(
            tmp,
            dst,
            dict(
                signature=origin,
                elements=gen.info["elements"],
                subset=token,
                permanent=digest(tmp / "permanent.npy"),
                terms=terms,
                result=proof,
                delta=difference,
                deck=deck,
            ),
            row["number"] in runner.PROBES,
        )
    report, _ = archive.check_archive(dst, origin, row, expected, key, gen.info["elements"])
    checked(report["subset"] == token and report["graph"] == gen.info, "Changed subset")
    if tmp.exists():
        shutil.rmtree(tmp)
    return report


def origin(a):
    return dict(
        lock=a.pin,
        operator=digest(export.__file__),
        training=digest(train.__file__),
        driver=digest(__file__),
        engine=digest(a.binary),
        runner=digest(runner.__file__),
        archive=digest(archive.__file__),
        deck=digest(deck.__file__),
        prior=check.LOCK,
    )


def tasks(groups, parts):
    checked(0 < parts <= len(groups), "Invalid number of parts")
    loads = [0] * parts
    assigned = {}
    for k, indices in sorted(groups.items(), key=lambda v: (-len(v[1]), v[0])):
        i = int(np.argmin(loads))
        assigned[k] = i
        loads[i] += len(indices)
    return assigned


def readout(a):
    train.sealed(a.root, a.pin)
    base, ids, _ = predict.sealed(a.previous, check.LOCK, "dev")
    with np.load(a.root / "release/dev.npz", allow_pickle=False) as raw:
        for k, v in ids.items():
            np.testing.assert_array_equal(v, raw[k])
        pred = {k: raw[v] for k, v in CHANNEL.items()}
    np.testing.assert_allclose(base["j88"], pred["J"], atol=1e-9, rtol=0)
    doc = panel.inputs(a.contacts)
    return doc, ids, pred, archive.assignments(doc, ids)


def accepted(a, signature):
    previous = read(a.root / "records/native-probe.json", a.pilot)
    checked(
        previous["signature"] == signature and previous["passed"] and len(previous["records"]) == 6,
        "Pilot required",
    )


def execute(a, signature, doc, ids, pred, groups):
    full = a.part is not None
    path = a.work / f"part-{a.part}.json" if full else a.root / "records/native-probe.json"
    checked(not path.exists(), "No replacement")
    if full:
        accepted(a, signature)
    state = export.inventory(a.root, a.previous, a.short, a.pin)
    files = a.work / "replay"
    files.mkdir(exist_ok=True, parents=True)
    assignments = tasks(groups, a.parts)
    entries = {}
    control = {i: {} for i in runner.PROBES}
    for chemical, ix in sorted(groups.items()):
        rows = ix if full else [i for i in ix if i in runner.PROBES]
        if not rows or (full and assignments[chemical] != a.part):
            continue
        elements = list(chemical)
        for key in ("S", "P") if full else tuple(CHANNEL):
            name = key + "-" + "-".join(map(str, elements))
            dest = a.work / "subsets" / name
            if not dest.exists():
                stamp = export.create(a.weights, dest, key, elements, state, a.pin)
                save(dest.with_suffix(".json"), dict(token=stamp))
            else:
                stamp = read(dest.with_suffix(".json"))["token"]
            gen = export.load(dest, stamp, key, elements, a.pin)
            target = export.choose(state, key, elements)
            for k, v in gen.reduced.items():
                np.testing.assert_array_equal(target[k], v)
            if key != "J":
                np.testing.assert_array_equal(target["short"], gen.graphs.matrices[gen.mode])
            for i in rows:
                label = f"{key}-{i:04d}"
                row = panel.pair_data(doc, int(ids["indices"][i]), i)
                expected = pred[key][3 * i : 3 * i + 3]
                report = run_case(a, signature, files, row, key, gen, stamp, expected)
                if not full:
                    _, control[i][key] = archive.check_archive(
                        files / (label + ".zip"), signature, row, expected, key, elements
                    )
                entries[label] = report["archive"]
                print(label, len(entries), report["delta"], flush=True)
    proof = (
        {} if full else {str(i): archive.agreement(item).tolist() for i, item in control.items()}
    )
    checked(entries and (full or len(entries) == 6), "Empty validation")
    print(
        save(
            path,
            dict(
                signature=signature,
                records=entries,
                part=a.part,
                parts=a.parts,
                checks=proof,
                passed=True,
            ),
        )
    )


def gather(a, signature, doc, ids, pred, groups):
    # The permanent branch is physically unchanged. Reuse every signed 88 J replay.
    accepted(a, signature)
    filepath = a.root / "records/native-dev.json"
    checked(
        a.native and a.replay and len(a.collect) == a.parts and not filepath.exists(),
        "Missing audit",
    )
    signed = read(a.previous / "eval/native-dev.json", a.native)
    checked(signed["signature"]["lock"] == check.LOCK, "Different permanent release")
    origin88 = signed["signature"]
    stamps = {}
    for i, pin in enumerate(a.collect):
        result = read(a.work / f"part-{i}.json", pin)
        checked(
            result["passed"]
            and result["part"] == i
            and result["parts"] == a.parts
            and result["signature"] == signature
            and not set(stamps).intersection(result["records"]),
            "Wrong validation part",
        )
        stamps.update(result["records"])
    checked(len(stamps) == 2 * archive.COUNT, "Wrong number of cases")
    maximum = {key: np.zeros(4) for key in CHANNEL}
    physical = {key: {n: 0.0 for n in runner.LIMITS} for key in CHANNEL}
    match = np.zeros(3)
    subsets = {}
    for chem, ix in groups.items():
        elements = list(chem)
        for i in ix:
            row = panel.pair_data(doc, int(ids["indices"][i]), i)
            common = {}
            for key in CHANNEL:
                label = f"{key}-{i:04d}"
                obj = (a.replay if key == "J" else a.work / "replay") / (label + ".zip")
                expected = pred[key][3 * i : 3 * i + 3]
                audit, common[key] = archive.check_archive(
                    obj, origin88 if key == "J" else signature, row, expected, key, elements
                )
                if key != "J":
                    checked(
                        audit["archive"] == stamps[label] and audit["graph"]["readout"] == a.pin,
                        "New table mismatch",
                    )
                else:
                    checked(
                        audit["archive"] == signed["archives"][label]
                        and audit["graph"]["readout"] == check.WEIGHT,
                        "Previous table mismatch",
                    )
                channel = key + "-" + "-".join(map(str, elements))
                checked(
                    subsets.setdefault(channel, audit["subset"]) == audit["subset"],
                    "Inconsistent subset",
                )
                maximum[key] = np.maximum(maximum[key], audit["delta"])
                for n, v in audit["worst"].items():
                    physical[key][n] = max(physical[key][n], v)
            match = np.maximum(match, archive.agreement(common))
    checked(len(subsets) == 87, "Routing coverage")
    final = dict(
        signature=signature,
        prior=a.native,
        pilot=a.pilot,
        parts=a.collect,
        cases=len(stamps),
        reused=archive.COUNT,
        poses=3 * archive.COUNT,
        maximum={k: v.tolist() for k, v in maximum.items()},
        physical=physical,
        agreement=match.tolist(),
        subsets=subsets,
        passed=True,
    )
    print(final["maximum"], physical, match)
    print(save(filepath, final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "short", "weights", "contacts", "work", "binary"):
        parser.add_argument(k, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--pilot")
    parser.add_argument("--part", type=int)
    parser.add_argument("--collect", nargs="+")
    parser.add_argument("--native")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checked(digest(args.binary) == data.ENGINE, "Invalid LAMMPS binary")
    job = gather if args.collect else execute
    job(args, origin(args), *readout(args))
