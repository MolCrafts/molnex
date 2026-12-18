"""Pack measured LAMMPS frames and selected study endpoints into a local viewer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PINS = {
    "pair": "441cbd5be0acee6fda396b8151748a4361c64ae84a5412ff4f96db536634b6f1",
    "monomer": "762ec2661186a0cbf181f5badfa84d36b9f7c6161e4a76f18824c7ec0a170210",
    "upstream": "6ae50f0c929065027b2a742a23ff9dc17ea5c4f0c83912577e30d37f7edaa9c8",
    "speed": "1b2287554bc567b6221158a1a09b1b1c8210644fc32435d018c80fcfa2f5e844",
    "triple": "e35f352ae29a1e23bb0846072a0ad18e1c7478201d6808e0820d87e63c0936e3",
    "r36": "20b847bd4cf97ecba1b6937151306f71440356443de15b24cb4839f9fd54760e",
    "r37": "3a51c29eb4d93d196a40c59ade0321ead991d255be53b4377a63f01229efc265",
    "mp": "c754c145081966e0ec25e0b3f6b8f35ee0886c5dfabdfad7bb783de0d3be2015",
    "fft": "3801c3d493af99f3f14c68d68b7f67a859e10156360cdcca2762069251cee3af",
    "failures": "11686c84d6df23969f665e08a12c25bdff99814b606a1bb68e9f371d41b2e54b",
}
HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked(p, stamp):
    if digest(p) != stamp:
        raise ValueError((p, stamp))
    return json.loads(p.read_bytes())


def topology(params):
    elements = []
    ids = []
    charge = []
    alpha = []
    bonds = []
    entries = list(params.get("molecules", {}).values())
    if not entries:
        entries = [params["templates"][it["name"]] for it in params["instances"]]
    for mid, entry in enumerate(entries, 1):
        offset = len(elements)
        bonds.extend([[i + offset, j + offset] for i, j in entry["bonds"]])
        elements.extend(entry["z"])
        ids.extend([mid] * len(entry["z"]))
        charge.extend(entry["q"])
        alpha.extend(entry.get("alpha", [0.0] * len(entry["z"])))
    return dict(z=elements, molecule=ids, q=charge, alpha=alpha, bonds=bonds)


def measure(folder, report, *, pme=False):
    h = checked(folder / "inference.json", report["deck" if pme else "inference"])
    deck = checked(folder / "deck.json", h["deck"])
    params = checked(folder / "parameters.json", deck["parameters"])
    files = deck["files"]
    log = folder / ("direct.log" if pme else "engine.log")
    if (
        not report["passed"]
        or not h["version"] == "26A"
        or deck["network_calls_per_step"] != 0
        or any(digest(folder / file) != s for file, s in files.items())
        or digest(log) != report["log"]
        or not log.read_text().startswith("LAMMPS (22 Jul 2025 - Update 4)")
    ):
        raise ValueError("Unexpected engine or input")
    p = folder / ("direct.npz" if pme else "audit.npz")
    if digest(p) != report["archive" if pme else "trajectory"]:
        raise ValueError("Changed trajectory")
    top = topology(params)
    with np.load(p) as archive:
        t = archive["thermo"]
        x = archive["x"]
        f = archive["f"]
    if (
        x.shape != f.shape
        or f.shape != (len(t), len(top["z"]), 3)
        or t[-1, 0] != deck["steps"]
        or np.any(np.diff(t[:, 0]) <= 0)
        or t[0, 0] != 0
    ):
        raise ValueError("Incomplete frame series")
    pol = bool(params["polarization"])
    energy = t[:, 1]
    etotal = t[:, 7] if t.shape[1] == 8 else t[:, 6]
    if pme:
        e, force = report["energies"]["potential"], report["force"]
    elif "independent" in report:
        e, force = (report["independent"][key] for key in ("total", "force"))
    else:
        e, force = (report["errors"][key] for key in ("total", "force"))
    return dict(
        **top,
        t=t[:, 0].astype(int).tolist(),
        x=x.round(10).tolist(),
        f=f.round(10).tolist(),
        e=energy.tolist(),
        total=etotal.tolist(),
        polar=t[:, 8].tolist() if pol else None,
        code=sorted(files),
        box=params.get("box_A"),
        graphs=h["graphs"],
        copies=h["copies"],
        active=h["retained_r1_parameters"],
        full=h["full_r1_parameters"],
        energyError=e,
        forceError=force,
        drift=report["drift_per_molecule"],
        log=report["log"],
        deck=h["deck"],
        forcePeak=float(np.max(np.linalg.norm(f, axis=-1))),
    )


def speed(cost):
    data = {}
    config = None
    for group, name in (("monomer", "local"), ("upstream", "upstream")):
        blob = checked(cost / f"evidence/offline-{name}.json", PINS[group])
        current = blob["config"]
        if config is not None and any(
            config[k] != current[k] for k in ("records", "natoms", "threads", "repeats")
        ):
            raise ValueError("Different export benchmarks")
        config = current
        for k, v in blob["results"].items():
            stats = {f: v[f]["ms_per_graph"] for f in ("individual", "packed")}
            data[k] = dict(retained=v["retained"], columns=v["columns"], **stats)
    raw = checked(cost / "evidence/timing.json", PINS["speed"])
    return dict(
        offline=data,
        atoms=config["natoms"],
        graphs=len(config["records"]),
        native={k: v["summary"] for k, v in raw["results"].items()},
    )


def datasets(base, triple):
    before = checked(base / "v26/general-ff-26.json", PINS["pair"])
    out = {}
    for data, sub, comp, key in (
        ("fig", "common", "pol_total", "public"),
        ("fig", "repulsive", "pol_total", "repulsive"),
        ("splinter", "common", "pol_total", "split"),
        ("atlas", "primary", "old_mutual", "atlas"),
        ("atlas", "common", "pol_total", "overlap"),
    ):
        group = before["results"][data][sub]
        values = {
            k: w["pair_mae"]
            for k, w in group["metrics"].items()
            if k in ("old_mutual", "mutual", "pol_total", "static", "ff_total")
        }
        comparison = group["paired"]["mutual-" + comp]
        bands = comparison["pairs"]
        gap = values["mutual"] - values[comp]
        np.testing.assert_allclose(gap, comparison["delta"][0], atol=1e-9)
        out[key] = dict(
            values=values,
            n=group["pairs"],
            points=group["rows"],
            first="mutual",
            second=comp,
            delta=gap,
            lo=bands["lower"][0],
            hi=bands["upper"][0],
        )
    tri = checked(triple / "evaluation/three.json", PINS["triple"])
    for label in ("all", "original"):
        g = tri[label]
        c = g["comparisons"]["p_minus_pol"]
        v = g["metrics"]
        out[label] = dict(
            values={k: v[k]["mae"] for k in ("zero", "direct", "pol", "p")},
            n=g["crystals"],
            points=g["n"],
            first="p",
            second="pol",
            delta=c["change"][0],
            lo=c["intervals"][0][0],
            hi=c["intervals"][0][1],
        )
    return out


def gather(base, cost, triple, native, polar):
    primary = checked(native / "cases/26A/report.json", PINS["r36"])
    mp = checked(native / "records/verify26-mp-26A.json", PINS["mp"])
    pme = checked(polar / "cases/26A/check/direct.json", PINS["r37"])
    fft = checked(polar / "cases/26A/check/fftw.json", PINS["fft"])
    diag = checked(polar / "records/pilot-pilot5.json", PINS["failures"])
    parity = checked(native / "evidence/parity-26A.json", primary["parity"])
    if (
        not primary["passed"]
        or not pme["passed"]
        or not fft["passed"]
        or sum(r["frames"] for r in mp["cases"].values()) != 550
        or not all(
            r["thermo_max_abs_delta"] == r["max_A"] == r["max_kcal_mol_A"] == 0
            for r in mp["cases"].values()
        )
    ):
        raise ValueError("Missing engine checks")
    cases = {k: measure(native / "cases/26A" / k, primary["cases"][k]) for k in mp["cases"]}
    for k in ("water", "mix"):
        cases[k + "-pme"] = measure(polar / "cases/26A/check" / k, pme["cases"][k], pme=True)
    return dict(
        cases=cases,
        pins=PINS,
        speed=speed(cost),
        sets=datasets(base, triple),
        tests=parity["tested"],
        failures=diag["result"],
        modes=pme["sensitivity"],
    )


def render(data, out):
    out.mkdir(parents=True, exist_ok=True)
    body = (HERE / "engine.html.in").read_text()
    info = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if "<" in info or "/mdata/" in info or "/tmp/" in info:
        raise ValueError("Nonportable evidence")
    for key, content in (
        ("DATA", info),
        ("CSS", (HERE / "engine.css").read_text()),
        ("JS", (HERE / "engine.js").read_text()),
    ):
        if body.count("@" + key + "@") != 1:
            raise ValueError(key)
        body = body.replace("@" + key + "@", content)
    page = out / "general-ff-native.html"
    page.write_text(body)
    print(page.stat().st_size, digest(page))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cost", "triple", "native", "polar", "out"):
        p.add_argument(k, type=Path)
    args = vars(p.parse_args())
    dest = args.pop("out")
    render(gather(**args), dest)
