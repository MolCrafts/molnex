"""Verify the 27 warm start, and then all selected 30 development metrics from graphs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cross_domain.context import interaction, pair_sites
from fixed_fit.contract import digest, read, require, save
from fixed_fit.selection import audit
from generalization import channels, development, freeze
from generalization.geometry import pull
from rigid_force import kernel, radial
from rigid_force.joining import PROTOCOL, warm
from rigid_force.load import load
from rigid_force.training import Samples


def score(item):
    energy = np.array(item["des"]) * 0.5 + np.array(item["organic"]) * 0.5
    np.testing.assert_allclose(energy, item["energy"], rtol=0, atol=1.0e-12)
    return float(np.array([1.0, 0.5]) @ (0.25 * energy + 3.0 / 16 * np.array(item["force"])))


def choose(root, base):
    start = warm(base)
    records, sources = audit(root, kernel.ARMS, 8192, 256, (1024, 4), score)
    for j, name in enumerate(kernel.ARMS):
        k = j % 2
        rec = records[name]
        inc = rec["weights"]
        n = start["widths"][k]
        require(not inc[n:].any(), "Inactive channels changed")
        rec["weights"] = inc[:n] + start["start"][:n, k]
    return records, sources


def winners(records):
    def order(k):
        return records[k]["score"], kernel.ARMS.index(k)

    out = {}
    for m in kernel.MODES:
        out[m] = min((k for k in kernel.ARMS[2:] if k.endswith("_" + m)), key=order)
        out["energy_" + m] = "energy_" + m
    return out


def evaluate(base, des, production, weights, labels):
    transform = development.transform(base)

    def profiles(table, x):
        return {k: channels.parameters(table, x, transform, w) for k, w in weights.items()}

    cache = development.Cache(production, profiles)
    entries = []
    records = []
    force_index = 0
    for j, (g, a, b, x, label) in enumerate(development.rows(base, des)):
        left, profiles_a = cache.get(a)
        right, profiles_b = cache.get(b)
        d, r = radial.displacement(x, len(left["z"]))
        cp, cf = radial.charge(left, right, d, r)
        pol, pf, pivot, err = radial.induction(left, right, x)
        take = label["organic"]
        target = np.zeros_like(cf)
        if take:
            target[:] = labels["force"][force_index : force_index + 3]
            force_index += 3
        item = dict(
            cp=cp,
            pol=pol,
            y=label["y"],
            group=np.full(len(r), j),
            domain=np.full(len(r), take),
            cp_force=cf,
            pol_force=pf,
            force=target,
            pivot=pivot,
            solve=err,
        )
        for k in weights:
            one, two = profiles_a[k], profiles_b[k]
            rep, disp = interaction(one, two, r)
            energy, f = radial.short_range(*pair_sites(one, two), d, r)
            np.testing.assert_allclose(energy, rep + disp, atol=1.0e-10, rtol=1.0e-12)
            use = k.endswith("mutual")
            item[k] = energy + cp + use * pol
            item["f_" + k] = (f + cf + use * pf) * take
        records.append(g["pair"])
        entries.append(item)
    output = {k: np.concatenate([row[k] for row in entries]) for k in entries[0]}
    require(
        len(records) == 752
        and len(output["y"]) == 22760
        and force_index == len(labels["force"]) == 1536,
        "Incomplete development",
    )
    return (
        output,
        records,
        dict(
            graphs=len(cache.memo),
            error=cache.worst,
            pivot=float(output["pivot"].min()),
            solve=float(output["solve"].max()),
        ),
    )


def stats(a, k):
    x = a[k] - a["y"]
    m = development.scores(x, a["group"], a["domain"])
    f = np.linalg.norm(a["f_" + k][a["domain"]] - a["force"][a["domain"]], axis=1)
    v = f.reshape(-1, 3)
    record = dict(
        des=m["des"],
        organic=m["organic"],
        energy=[m["mae"], m["rmse"]],
        force=[float(v.mean()), float(np.mean(np.sqrt(np.mean(v * v, axis=1))))],
        energy_max=m["maximum"],
        force_max=float(f.max()),
        force_p95=float(np.percentile(f, 95)),
    )
    return dict(**record, score=score(record))


def check(a, h, data, records):
    dev = data["dev"]
    np.testing.assert_array_equal([h["records"][i] for i in np.unique(data["pair"][dev])], records)
    for k in ("y", "domain", "cp", "pol", "force"):
        np.testing.assert_allclose(a[k], data[k][dev], atol=1.0e-9, rtol=1.0e-13)
    for k in ("cp_force", "pol_force"):
        np.testing.assert_allclose(
            a[k][a["domain"]], data[k][dev & data["domain"]], atol=1.0e-9, rtol=1.0e-13
        )


def beginning(root, base, des, production):
    stamp = digest(root / "cache/fitting.json")
    h, data = pull(root / "cache", "fitting", stamp)
    require(
        h["base"] == freeze.OUT
        and h["protocol"] == PROTOCOL
        and digest(root / "evidence/training.md") == PROTOCOL,
        "Not the signed warm start",
    )
    weights = {k: freeze.require(base, k)[0] for k in kernel.MODES}
    labels = load(root, base, "dev", h["labels"]["dev"])
    a, records, encoder = evaluate(base, des, production, weights, labels)
    check(a, h, data, records)
    choice = read(base / "release/manifest.json", freeze.OUT)
    prior = read(base / "results/replay.json", choice["replay"])
    d = Samples.__new__(Samples)
    d.prepare(data, "cpu")
    plan, caps = d.plan(kernel.CAPS[0])
    z = torch.zeros(kernel.SHAPE, dtype=torch.float64)
    output = d.valid_output(d.batchset(plan, caps, "dev"), kernel.predict, z)
    initial = d.validation(output, z)
    scores = {}
    with np.load(base / "results/development.npz", allow_pickle=False) as archive:
        require(
            digest(base / "results/development.npz") == prior["arrays"], "Modified energy replay"
        )
        for k, mode in enumerate(kernel.MODES):
            np.testing.assert_allclose(
                archive[choice["choice"][mode]], a[mode], atol=1.0e-9, rtol=1.0e-13
            )
            scores[mode] = stats(a, mode)
            for i in range(k, 8, 2):
                np.testing.assert_allclose(
                    a[mode] - a["y"], output[:, i, 0], atol=1.0e-9, rtol=1.0e-13
                )
                np.testing.assert_allclose(
                    a["f_" + mode] - a["force"], output[:, i, 2:], atol=1.0e-9, rtol=1.0e-13
                )
                for key, value in scores[mode].items():
                    np.testing.assert_allclose(
                        value, initial[kernel.ARMS[i]][key], atol=1.0e-9, rtol=1.0e-13
                    )
    path = root / "evidence/initial.npz"
    np.savez(path, **a)
    print(
        scores,
        encoder,
        save(
            path.with_suffix(".json"),
            dict(
                initial=scores,
                base=freeze.OUT,
                inputs=stamp,
                source=digest(Path(__file__)),
                encoder=encoder,
                arrays=digest(path),
                records=records,
            ),
        ),
    )


def replay(root, base, des, production):
    selected, sources = choose(root, base)
    h, data = pull(root / "cache", "fitting", sources["data"])
    init = read(root / "evidence/initial.json")
    require(
        h["protocol"] == PROTOCOL
        and init["base"] == freeze.OUT == h["base"]
        and init["inputs"] == sources["data"]
        and init["arrays"] == digest(root / "evidence/initial.npz")
        and init["source"] == digest(Path(__file__)),
        "Different starting point",
    )
    labels = load(root, base, "dev", h["labels"]["dev"])
    a, records, encoder = evaluate(
        base, des, production, {k: v["weights"] for k, v in selected.items()}, labels
    )
    check(a, h, data, records)
    initial = read(root / "evidence/calibration.json")["initial"]
    report = {}
    for k, rec in selected.items():
        mode = k.split("_")[-1]
        metrics = stats(a, k)
        for v, x in metrics.items():
            np.testing.assert_allclose(x, rec["metrics"][v], atol=1.0e-9, rtol=1.0e-13)
            np.testing.assert_allclose(
                init["initial"][mode][v], initial[k][v], atol=1.0e-9, rtol=1.0e-13
            )
        report[k] = dict(**metrics, step=rec["step"])
        print(k, report[k], flush=True)
    chosen = winners(selected)
    require(chosen == winners(report), "Ambiguous winner")
    dst = root / "results/development.npz"
    np.savez(dst, **a)
    print(
        chosen,
        save(
            dst.with_name("replay.json"),
            dict(
                sources=sources,
                protocol=PROTOCOL,
                base=freeze.OUT,
                program=digest(Path(__file__)),
                initial=digest(root / "evidence/initial.json"),
                choice=chosen,
                scores=report,
                arrays=digest(dst),
                encoder=encoder,
                records=records,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "des", "production"):
        p.add_argument(k, type=Path)
    p.add_argument("--initial", action="store_true")
    args = vars(p.parse_args())
    torch.set_num_threads(1)
    (beginning if args.pop("initial") else replay)(**args)
