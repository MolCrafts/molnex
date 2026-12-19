"""Build the paired continuation using the sealed 65A data without changing any labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cluster_transfer.data import ENGINE as ENGINE
from coupled_fit import baseline, fields, kernel, profiles
from fixed_fit.contract import digest, read, require, save
from generalization.geometry import pull
from medium_fit import cache as paired
from medium_fit import freeze, geometry, replay

RUNNER = "296d5d634b701a0a0437170298e551df8beca628197cbaef23898dfab1ff942c"
ACCELERATOR = "ab10c6351ff6630008c85b8308315b77320a64135350c9e5bf665f4c3945386c"
NATIVE_CHECK = "6d89b7f7f7abbdb19edfe2ca0bad8c1f3a274c0e85257546ff02976cb5272ea0"
ORIGINAL = "8216caf24a1f4046abebdd5e00fc36f7b0bd129766be3b333cd2061d6ace36e3"
STRESS = "acb5564f13e24daa85bcd3b8263d1f0d104121c1d0824accc31d223f87d4c02d"
ARGS = ("root", "previous", "large", "contacts", "static")
PINS = ("compare", "release", "joint", "native")


def arrays(root, name, pin):
    meta = read(root / "records" / (name + ".json"), pin)
    path = root / "cache" / (name + ".npz")
    require(
        meta["arrays"] == digest(path)
        and meta["source"] == fields.static_cache.GEOMETRY
        and meta["program"] == digest(Path(fields.__file__))
        and meta["audit"] == digest(Path(fields.audit.__file__))
        and meta["mode"] == name
        and not meta["probe"]
        and meta["spec"] == fields.SPEC
        and meta["graphs"] == 961
        and meta["sites"] == 1008
        and meta["parity"] < 1e-10
        and meta["count"] == 9604
        and meta["frames"] == 235138
        and meta["pivot"] > 0
        and meta["residual"] < 1e-10
        and len(meta["fd"]) == 65,
        "Different angular or response data",
    )
    for z in meta["fd"].values():
        require(
            all(0 <= z[k] < (2e-6 if k.endswith("_force") else 1e-7) for k in fields.FIELDS)
            and z["residual"] < 1e-10,
            "Inaccurate independent derivatives",
        )
    with np.load(path, allow_pickle=False) as f:
        require(set(f) == set(fields.FIELDS), "Unexpected labels in static replacement")
        return meta, dict(f)


def replace(d, original, actual):
    for key in fields.FIELDS:
        source = d[key]
        v = actual[key]
        require(
            source.shape == v.shape and source.dtype == v.dtype and np.isfinite(v).all(),
            ("Invalid physical column", key),
        )
        np.testing.assert_allclose(
            original[key], source, rtol=0, atol=1e-6 if key.endswith("_force") else 1e-7
        )
        if key.endswith("_force"):
            require(not v[~d["has_force"]].any(), "No new force labels")
    d.update({k: actual[k] for k in fields.FIELDS})


def compare_native(root, name, pin, static, pairs, expected):
    meta, out = baseline.artifact(root / "records", "native-dev-" + name, pin)
    sign = meta["signature"]
    if name == "joint":
        require(
            sign["program"] == RUNNER
            and sign["sections"] == ACCELERATOR
            and sign["engine"] == ENGINE,
            "Different 78A engine or curve packaging",
        )
    numbers = sign["numbers"]
    idx = (np.array(numbers)[:, None] * 3 + np.arange(3)).reshape(-1)
    require(
        sign["profile"]["static"] == static
        and sign["profile"]["radial"] == geometry.BASE
        and sign["profile"]["code"] == digest(Path(profiles.__file__))
        and sign["profile"]["elements"] == [1, 6, 7, 8, 9, 15, 16, 17]
        and sign["spec"] == fields.SPEC
        and sign["mode"] == name
        and sign["split"] == "dev"
        and numbers == sorted(set(numbers))
        and len(numbers) >= 8
        and min(numbers) >= 0
        and max(numbers) < 320
        and [pairs[752 + i] for i in numbers] == meta["pairs"]
        and len(meta["results"]) == 2 * len(numbers)
        and meta["frames"] == 6 * len(numbers)
        and meta["network_calls_per_step"] == 0
        and meta["errors"]["force"] < 1e-4
        and meta["errors"]["energy"] < 1e-5,
        "Missing native pilot or incorrect readouts",
    )
    peaks = {}
    for k in (*kernel.MODES, *("f_" + m for m in kernel.MODES)):
        diff = float(abs(out[k] - expected[k][22760 + idx]).max())
        require(
            diff < (1e-4 if k.startswith("f_") else 1e-5), ("Engine vs held radial table", k, diff)
        )
        peaks[k] = diff
    return peaks


def force_columns(a, values):
    """Align the legacy scalar force components with the packed energy-only rows."""
    live = a["domain"]
    require(live.dtype == np.bool_ and live.ndim == 1, "Invalid force mask")
    for key in ("force", "f_static", "f_mutual"):
        require(not a[key][~live].any(), "Nonzero total force in an energy-only row")
    # 60A archived component gradients even where it did not predict a total
    # force. 78A stores zeros on those same rows. Form deltas in one convention.
    out = dict(a)
    for key in ("cp_force", "pol_force"):
        require(not values[key][~live].any(), "Unexpected force on an energy-only row")
        out[key] = np.where(live[:, None], a[key], 0.0)
    return out


def shifted(a, values):
    a = force_columns(a, values)
    expected = {}
    for mode in kernel.MODES:
        profile, name = baseline.shift(a, values, mode)
        for prefix in ("", "f_"):
            expected[prefix + mode] = profile[prefix + name]
    return expected


def inputs(root, previous, large, contacts, static, compare, release, joint, native):
    require(digest(root / "evidence/training.md") == fields.SPEC, "Changed protocol")
    b = fields.binding(static, release)
    require(b["approved"], "72A failed its development gate")
    for mode in kernel.MODES:
        freeze.recover(large, mode, compare)
    src = read(large / "release/manifest.json", compare)
    prior = read(large / "results/replay.json", src["replay"])
    token = prior["sources"]["data"]
    header, d = pull(large / "cache", "fitting", token)
    require(
        header["schema"] == "65A"
        and header["protocol"] == geometry.PROTOCOL
        and header["initial"] == geometry.BASE
        and header["native"] == baseline.NATIVE
        and header["reference"] == baseline.PLAN
        and header["labels"]["dev"] == baseline.DEV
        and prior["choice"] == src["choice"] == replay.winners(prior["scores"])
        and prior["eligible"] == replay.gates(prior["choice"], prior["scores"]),
        "Different 65A antecedent",
    )
    control, gold = arrays(root, "original", ORIGINAL)
    meta, values = arrays(root, "joint", joint)
    require(
        meta["static"] == b
        and control["static"]["branch"] == "R1"
        and set(meta["fd"]) == set(control["fd"]),
        "Unmatched static correction",
    )
    stress = read(root / "records/counterfactual.json", STRESS)
    require(
        stress["program"] == digest(Path(baseline.__file__))
        and stress["static"] == baseline.DIAGNOSTIC,
        "Missing development diagnostic",
    )
    evidence = read(root / "records/engine-diagnostic.json", NATIVE_CHECK)
    require(
        evidence["reference"] == STRESS and len(evidence["parity"]) == 32,
        "Missing split-engine check",
    )
    replace(d, gold, values)
    old, pairs = baseline.baseline(previous, large, contacts)
    require(
        pairs == [header["records"][i] for i in np.unique(d["pair"][d["dev"]])],
        "Different dev cases",
    )
    for k in ("y", "force", "domain", "medium"):
        np.testing.assert_array_equal(d[k][d["dev"]], old[k])
    common = np.stack([replay.summarize(old, k) for k in kernel.MODES])
    np.testing.assert_allclose(common, d["initial"], rtol=0.0, atol=1e-8)
    new = {k: v[d["dev"]] for k, v in values.items()}
    expected = shifted(old, new)
    checks = compare_native(root, "joint", native, b, pairs, expected)
    controls = paired.initial(d, expected)
    effects = baseline.effects(force_columns(old, new), new)
    for j, k in enumerate(kernel.MODES):
        values = effects["controls"][k]["after"]
        np.testing.assert_allclose(d["initial"][j], replay.metrics(values), rtol=0, atol=1e-8)
    evidence = dict(
        schema=kernel.NAME,
        protocol=fields.SPEC,
        parent=token,
        compare=compare,
        program=digest(Path(__file__)),
        initial=geometry.BASE,
        static=b,
        joint=joint,
        native=native,
        original=ORIGINAL,
        checks=checks,
        controls=controls,
        impact=effects,
        records=header["records"],
        labels=header["labels"],
        reference=header["reference"],
    )
    return evidence, d


def stage(**args):
    torch.set_num_threads(1)
    path = args["root"] / "cache/fitting.npz"
    require(
        not path.exists() and not (args["root"] / "evidence/task.json").exists(), "Already staged"
    )
    record, d = inputs(**args)
    np.savez(path, **d)
    print(record["checks"], record["impact"])
    print(save(path.with_suffix(".json"), dict(record, arrays=digest(path))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ARGS:
        p.add_argument(key, type=Path)
    for key in PINS:
        p.add_argument(key)
    stage(**vars(p.parse_args()))
