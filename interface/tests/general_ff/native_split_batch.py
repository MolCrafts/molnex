"""Gas16 J/S/P replay from physical subsets, with raw engine traces and regenerable tables."""

from __future__ import annotations

import argparse
import io
import json
import shutil
import zipfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import native_routed_split as audit
import native_split_readout as runner
from medium_contacts import panel
from nonbonded.identity import digest, read, save
from split_readout import predict, sliced
from split_readout.kernel import checked

PILOT = "497801f6d74f80918cbc32b771327b4fda13c9fbf27a4cfeb41de25914b012d8"
COUNT = 320
SITE = ("z", "bonds", "net", "smiles", "core", "grid", "q", "recipe", "coeff", "frames")
PROFILES = dict(J="j88", S="s88", P="p88")


def evidence(folder, params, key):
    """Check effective native switches, including the disabled polarizability rows."""
    sites = list(params["molecules"].values())
    polar = key == "P"
    checked(
        key in PROFILES
        and len(sites) == 2
        and params["settings"]
        == dict(
            polarization=polar,
            permanent_rank=2,
            penetration=True,
            short_range="off" if key == "J" else "60A",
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


def assignments(doc, ids):
    groups = defaultdict(list)
    for i, (index, r) in enumerate(panel.selected(doc, "dev", COUNT)):
        checked(
            index == ids["indices"][i]
            and r["key"] == ids["keys"][i]
            and r["pair"] == ids["pairs"][i]
            and [r["left"], r["right"]] == ids["names"][i].tolist()
            and r["category"] == ids["category"][i]
            and r["face"] == ids["face"][i],
            "Prediction order or dimer mismatch",
        )
        elements = tuple(
            sorted({z for side in ("left", "right") for z in doc["monomers"][r[side]]["z"]})
        )
        groups[elements].append(i)
    checked(
        len(groups) == 29 and sum(map(len, groups.values())) == COUNT, "Incomplete dev inventory"
    )
    return groups


def signature(a):
    control = read(a.pilot / "report.json", PILOT)
    checked(
        control["signature"] == audit.signature()
        and control["passed"]
        and digest(a.binary) == runner.data.ENGINE
        and set(control["controls"]) == {f"{p}-{i:04d}" for i in runner.PROBES for p in PROFILES},
        "Unapproved native probes",
    )
    for case, entry in control["controls"].items():
        checked(
            digest(a.pilot / case / "result.json") == entry["proof"]
            and max(entry["delta"]) < 1e-5
            and entry["pair_error"] < 1e-10,
            "Different pilot assignment",
        )
    return dict(
        source=digest(Path(__file__)),
        native=control["signature"],
        slicing=sliced.code(),
        route=PILOT,
        lock=a.pin,
    )


def packed(folder, dst, detail, keep_table):
    """Archive immutable parameters, input and output hashes and the original force dumps."""
    tmp = dst.with_suffix(".partial")
    checked(not dst.exists() and not tmp.exists(), "Unfinished or existing record")
    save(folder / "receipt.json", detail)
    with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix == ".table" and not (keep_table and path.name == "system.table"):
                continue
            z.write(path, path.relative_to(folder).as_posix())
    with zipfile.ZipFile(tmp) as z:
        checked(z.testzip() is None, "Corrupted replay archive")
    tmp.rename(dst)


def check_archive(dst, origin, row, expected, key, elements):
    with zipfile.ZipFile(dst) as z:

        def take(name, token=None):
            data = z.read(name)
            if token is not None:
                checked(sha256(data).hexdigest() == token, "Changed archived content")
            return data

        def doc(name, token=None):
            return json.loads(take(name, token))

        meta = doc("receipt.json")
        checked(
            meta["signature"] == origin and meta["elements"] == elements,
            "Mixed generator or elements",
        )
        result = doc("result.json", meta["result"])
        plan = doc("scan/scan.json", result["scan"])
        info = doc("first/inference.json", result["input"])
        layout = doc("first/deck.json", info["deck"])
        params = doc("first/parameters.json", layout["parameters"])
        sections = doc("engine/sections.json", result["sections"])
        for parent, files in (("scan/", plan["files"]), ("engine/", sections["inputs"])):
            for name, stamp in files.items():
                if not name.endswith(".table") or (
                    row["number"] in runner.PROBES and parent == "scan/"
                ):
                    take(parent + name, stamp)
        take("engine/frames.dump", result["engine"]["dump"])
        take("engine/log.lammps", result["engine"]["log"])
        permanent = np.load(
            io.BytesIO(take("permanent.npy", meta["permanent"])), allow_pickle=False
        )
    checked(
        result["profile"] == key
        and result["number"] == row["number"]
        and result["key"] == row["key"]
        and info["pair"] == row["pair"]
        and params["paired"] == result["graph"] == info["paired"]
        and plan["files"] == layout["files"] == sections["source"]
        and plan["source"] == result["input"]
        and plan["frames"] == 3
        and not any(
            (
                result["per_frame"],
                plan["network_calls_per_frame"],
                layout["network_calls_per_step"],
                info["graph_calls_per_step"],
                layout["steps"],
                sections["network_calls_per_frame"],
            )
        )
        and all(0 <= result["maximum"][name] <= limit for name, limit in runner.LIMITS.items()),
        "Invalid saved native evidence",
    )
    np.testing.assert_allclose(row["x"][0], params["initial"], rtol=0, atol=1e-10)
    error = runner.compare(result, expected)
    np.testing.assert_array_equal(error, meta["delta"])
    if key == "J":
        np.testing.assert_array_equal(permanent, params["molecules"]["left"]["split_coefficients"])
    shared = [{k: v[k] for k in SITE} for v in params["molecules"].values()]
    report = dict(
        delta=error,
        worst=result["maximum"],
        terms=meta["terms"],
        deck=meta["deck"],
        archive=digest(dst),
        subset=meta["subset"],
        graph=result["graph"],
    )
    return report, (shared, permanent, np.asarray(meta["terms"])[:, 0])


def run_case(a, origin, folder, row, key, gen, token, expected):
    label = f"{key}-{row['number']:04d}"
    dst = folder / (label + ".zip")
    tmp = a.work / "scratch" / label
    if not dst.exists():
        checked(not tmp.exists(), ("Preserve the interrupted directory separately", tmp))
        result = runner.observe(tmp, row, gen, a.binary)
        difference = runner.compare(result, expected)
        proof = save(tmp / "result.json", result)
        runner.sealed(tmp, row, gen, proof)
        params = read(tmp / "first/parameters.json")
        terms = evidence(tmp, params, key)
        _, deck = audit.inspect_deck(tmp, params)
        np.save(tmp / "permanent.npy", gen.full[:, :, :, 0], allow_pickle=False)
        packed(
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
    report, _ = check_archive(dst, origin, row, expected, key, gen.info["elements"])
    checked(report["subset"] == token and report["graph"] == gen.info, "Changed subset")
    if tmp.exists():
        shutil.rmtree(tmp)
    return report


def batch(a, origin, doc, ids, pred, groups, release):
    folder = a.work / "replay"
    folder.mkdir(exist_ok=True, parents=True)
    out = a.work / f"part-{a.part}-{a.parts}.json"
    checked(not out.exists() and 0 <= a.part < a.parts <= 8, "Invalid part or already complete")
    records = {}
    start = perf_counter()
    for group, indices in sorted(groups.items()):
        numbers = [i for i in indices if i % a.parts == a.part]
        if not numbers:
            continue
        elements = list(group)
        for key, head in PROFILES.items():
            name = key + "-" + "-".join(map(str, group))
            slim = a.work / "subsets" / str(a.part) / name
            if slim.exists():
                token = read(slim.with_suffix(".json"))["token"]
            else:
                token = sliced.create(a.root, a.weights, slim, release, elements, key)
                save(slim.with_suffix(".json"), dict(token=token))
            gen = sliced.load(slim, token, release, elements, key)
            for i in numbers:
                label = f"{key}-{i:04d}"
                row = panel.pair_data(doc, int(ids["indices"][i]), i)
                report = run_case(
                    a, origin, folder, row, key, gen, token, pred[head][3 * i : 3 * i + 3]
                )
                records[label] = report["archive"]
                print(
                    label,
                    report["delta"],
                    len(records),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
            del gen
    checked(len(records) == len(range(a.part, COUNT, a.parts)) * len(PROFILES), "Incomplete shard")
    print(save(out, dict(signature=origin, part=a.part, parts=a.parts, records=records)))


def agreement(items):
    checked(set(items) == set(PROFILES), "Missing a native profile")
    base, ref, mpole = items["J"]
    peak = np.zeros(3)
    for key in ("S", "P"):
        shared, w, term = items[key]
        diff = audit.equivalent(base, shared)
        checked(
            ref.shape == w.shape
            and ref.ndim == 3
            and ref.shape[2] == 4
            and term.shape == mpole.shape == (3,),
            "Missing permanent terms",
        )
        peak = np.maximum(peak, [diff, np.max(abs(ref - w)), np.max(abs(term - mpole))])
    checked(
        np.isfinite(peak).all() and max(peak) < 1e-9,
        "Permanent electrostatics drifted across profiles",
    )
    return peak


def pool(a, origin, doc, ids, pred, groups, release):
    dest = a.root / "eval/native-dev.json"
    checked(not dest.exists() and len(a.collect) == a.parts, "Wrong part pins or existing output")
    pins = {}
    for part, token in enumerate(a.collect):
        rec = read(a.work / f"part-{part}-{a.parts}.json", token)
        checked(
            rec["signature"] == origin
            and rec["part"] == part
            and rec["parts"] == a.parts
            and set(rec["records"])
            == {f"{p}-{i:04d}" for i in range(part, COUNT, a.parts) for p in PROFILES},
            "Mixed or incomplete shard",
        )
        pins.update(rec["records"])
    elements = {i: list(group) for group, indices in groups.items() for i in indices}
    values = defaultdict(list)
    peaks = []
    subsets = {}
    for i in range(COUNT):
        row = panel.pair_data(doc, int(ids["indices"][i]), i)
        group = {}
        for key, head in PROFILES.items():
            path = a.work / "replay" / f"{key}-{i:04d}.zip"
            result, shared = check_archive(
                path, origin, row, pred[head][3 * i : 3 * i + 3], key, elements[i]
            )
            checked(
                pins[path.stem] == result["archive"] and result["graph"]["readout"] == release,
                "Unverified subset or replay",
            )
            group[key] = shared
            values[key].append(result)
            tag = key + "-" + "-".join(map(str, elements[i]))
            checked(
                subsets.setdefault(tag, result["subset"]) == result["subset"],
                "Unstable subset selection",
            )
        peaks.append(agreement(group))
    profiles = {}
    for key, rows in values.items():
        profiles[key] = dict(
            cases=len(rows),
            frames=3 * len(rows),
            delta=np.max([s["delta"] for s in rows], axis=0).tolist(),
            atom_pairs=sum(s["deck"]["pairs"] for s in rows),
            curves=sum(s["deck"]["curves"] for s in rows),
            table_error=max(s["deck"]["error"] for s in rows),
            maximum={k: max(s["worst"][k] for s in rows) for k in runner.LIMITS},
        )
    checked(len(pins) == 3 * COUNT and len(subsets) == 87, "Incomplete routing evidence")
    print(profiles, flush=True)
    print(
        save(
            dest,
            dict(
                signature=origin,
                release=release,
                pairs=COUNT,
                profiles=profiles,
                permanent_delta=np.max(peaks, axis=0).tolist(),
                net_calls_per_frame=0,
                archives=pins,
                parts=a.collect,
                subsets=subsets,
            ),
        )
    )


def main(a):
    torch.set_num_threads(1)
    origin = signature(a)
    pred, ids, lock = predict.sealed(a.root, a.pin, "dev")
    doc = panel.inputs(a.contacts)
    g = assignments(doc, ids)
    action = pool if a.collect else batch
    action(a, origin, doc, ids, pred, g, lock["weights"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "contacts", "weights", "pilot", "work", "binary"):
        p.add_argument(field, type=Path)
    p.add_argument("pin")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, required=True)
    p.add_argument("--collect", nargs="+")
    main(p.parse_args())
