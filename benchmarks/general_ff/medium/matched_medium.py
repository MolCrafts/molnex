"""Charge replacement alone on the frozen 17 dimers, with unmodified LJ and atom maps."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from matched_pairs import COMPONENTS, MODELS, price, templates
from matched_report import UNIT, describe, groups
from matched_source import MATCHED
from pair_panel import digest, read, write
from splinter_prepare import TEMPLATES

from medium.validate_reference import checked

OLD_MAP = "1d73efbce44c5360e2af14cc3f8f7f9d21854a99dee3c141a0ba42a1c4043549"
OLD_REPORT = "45d3b3921071de05d6291772946270bd56bcb0fbfa95b9bf1fa7de14ed2f20f9"
SCORES = {
    476: "d7c88a11c39d5d000e71e83cf2ed1ff342017dc644fc83165f264fb676140118",
    508: "4a9b9f493a11b738b67e664ab05ce10cfdbaf272946947e1c87dcff878a12d67",
    562: "3a8a8ec35eaf552b2a2b510617a9667618b70c9ac6b3552f57a3e671fe2e25c4",
}
COORDS = {
    476: "ceb86b5e9042b9dc147695a98fb6d6e3529de6da54e7af7f345a522cca4f41cf",
    508: "99a41e59a4fa238ca4fa48fb88f672a75cfa1d024893fc2764efea67c0735a75",
    562: "9c12f665cb176565eec5428cfdf6836d57c547996a9f7353a00cb2788156e258",
}
ACTIVE = ("effective", "point", "cloud")
LABELS = {
    "original": "original",
    "point": "b5all_direct",
    "cloud": "b5all_cloud",
    "b7s": "b7s",
    "b7e": "b7e",
}
NEW = {"effective": "b8m", "point": "b8m_direct", "cloud": "b8m_cloud"}


def copy(p, q, h):
    checked(p, h)
    if not q.exists():
        q.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, q)
    checked(q, h)


def prepare(root, prior):
    old = prior / "source"
    dest = root / "matched/source"
    box = dest / "box"
    copy(old / "templates.json", dest / "templates.json", TEMPLATES)
    copy(old / "components.json", dest / "components.json", COMPONENTS)
    for k in MATCHED:
        copy(old / f"blocks/{k}.npz", dest / f"blocks/{k}.npz", COORDS[k])
    period = root / "periodic"
    decks = period / "decks"
    book = read(period / "exports.json")
    for arm in ACTIVE:
        data = book[arm]
        file = read(period / "exports" / arm / "export.json", data["export"])
        for name, h in file["native"].items():
            checked(decks / arm / name, h)
        copy(decks / arm / "system.data", box / (arm + ".data"), file["native"]["system.data"])
        if arm == "cloud":
            for name, out in (
                ("request.json", "cloud.json"),
                ("sites.json", "sites.json"),
                ("manifest.json", "manifest.json"),
            ):
                copy(decks / arm / name, box / out, file["records"][name])
            copy(
                decks / arm / "system.in.settings",
                box / "cloud.settings",
                file["native"]["system.in.settings"],
            )
            for name, h in file["native"].items():
                if name.startswith("tables/"):
                    copy(decks / arm / name, box / name, h)
    copy(old / "box/original.data", box / "original.data", read(box / "manifest.json")["source"])
    mapping = templates(dest, models=("original", *ACTIVE))
    previous = read(prior / "analysis/mapping.json", OLD_MAP)
    contacts = read(root / "contacts/sites.json")
    if contacts["source"] != read(root / "analysis/frozen.json")["source"]:
        raise ValueError("Incompatible fragment tables")
    for family, entries in mapping.items():
        for k, m in entries.items():
            old_m = previous[family][k]
            if any(m[key] != old_m[key] for key in ("order", "permutations", "template")):
                raise ValueError("Changed correspondence")
            ref = contacts["tables"][family][k]
            for i, (atom, old_atom) in enumerate(zip(m["atoms"], old_m["atoms"], strict=True)):
                if any(atom[key] != old_atom[key] for key in ("epsilon", "sigma", "original")):
                    raise ValueError("Changed LJ")
                for key, other in (
                    ("point", "q"),
                    ("cloud", "q"),
                    ("effective", "effective"),
                    ("core_e", "core"),
                    ("k_inv_A", "grid"),
                ):
                    np.testing.assert_allclose(atom[key], ref[other][i], rtol=0, atol=1e-10)
    output = root / "matched/analysis"
    output.mkdir(parents=True, exist_ok=True)
    write(output / "mapping.json", mapping)
    return mapping


def summarize(data, labels, kinds):
    r = data["reference"]
    out = {}
    for name, mask in groups(r[:, 2, 0], data["minimum"], kinds).items():
        if not mask.any():
            continue
        s = {}
        for arm in labels:
            total = data[arm][mask]
            el = data[arm + "_elec"][mask]
            stats = describe(total, el, r[mask, 2])
            stats["jun_mae"] = float(abs(total - r[mask, 0, 0]).mean())
            stats["scaled_mae"] = float(abs(total - r[mask, 3, 0]).mean())
            s[arm] = stats
        out[name] = dict(n=int(mask.sum()), models=s)
    return out


def equal_pairs(blocks, labels, control):
    """Give each represented fragment pair unit weight within each distance or energy band."""
    result = {}
    keys = (
        "mae",
        "bias",
        "electrostatic",
        "median",
        "scaled_mae",
        "jun_mae",
        "remaining",
        "cancellation",
    )
    for name, previous in control.items():
        subset = [r["groups"][name] for r in blocks.values() if name in r["groups"]]
        count = sum(r["n"] for r in subset)
        if len(subset) != previous["pairs"] or count != previous["count"]:
            raise ValueError("Changed fragment selection")
        means = {}
        if subset:
            for arm in labels:
                means[arm] = {
                    k: float(np.mean([r["models"][arm][k] for r in subset])) for k in keys
                }
            for old, label in LABELS.items():
                for metric, reference in previous["means"][old].items():
                    np.testing.assert_allclose(means[label][metric], reference, atol=1e-10, rtol=0)
        result[name] = dict(pairs=len(subset), count=count, means=means)
    return result


def price_block(root, prior, mapping, k):
    a, b, count = MATCHED[k]
    folder = root / "matched"
    left = mapping["prot"][a]["atoms"]
    atoms = left + mapping["lig"][b]["atoms"]
    n = len(left)
    with np.load(folder / f"source/blocks/{k}.npz") as f:
        x = f["coords"]
        kind = f["meta"][:, 1].astype(int)
        idx = f["meta"][:, 0].astype(int)
        ref = np.array(
            read(folder / "source/components.json", COMPONENTS)["blocks"][str(k)]
        ).reshape(count, 4, 5)
        np.testing.assert_array_equal(ref[:, 2, 1], f["meta"][:, 2])
    with np.load(checked(prior / f"analysis/{k}.npz", SCORES[k])) as f:
        old = dict(f)
    np.testing.assert_array_equal(old["reference"], ref)
    np.testing.assert_array_equal(old["index"], idx)
    stats = price(atoms, n, x, models=("original", *ACTIVE))
    rotated = price(atoms, n, (x + 3.5)[:, :, [2, 0, 1]], models=("original", *ACTIVE))
    for key, v in stats.items():
        np.testing.assert_allclose(
            rotated[key], v if v.ndim == 1 else v[:, :, [2, 0, 1]], atol=1e-8, rtol=0
        )
        if key.startswith("original") or key in ("lj", "minimum"):
            np.testing.assert_allclose(v, old[key], rtol=0, atol=1e-10)
    d = np.linalg.norm(x[:, :n, None] - x[:, None, n:], axis=3)
    for arm in ("effective", "point"):
        q = np.asarray([v[arm] for v in atoms])
        e = UNIT * np.sum(q[:n, None] * q[None, n:] / d, axis=(1, 2))
        np.testing.assert_allclose(stats[arm + "_elec"], e, rtol=0, atol=1e-10)
    stats.update(index=idx, reference=ref, kind=kind)
    path = folder / f"analysis/{k}.npz"
    np.savez_compressed(path, **stats)
    combined = dict(minimum=stats["minimum"], reference=ref, kind=kind, index=idx)
    for raw, names in ((old, LABELS), (stats, NEW)):
        for name, key in names.items():
            combined[key] = raw[name]
            combined[key + "_elec"] = raw[name + "_elec"]
    return combined, dict(
        block=k, labels=[a, b], frames=count, hash=digest(path), control=SCORES[k]
    )


def run(root, prior):
    mapping = prepare(root, prior)
    blocks = []
    results = {}
    labels = [LABELS[k] for k in MODELS] + list(NEW.values())
    for k in MATCHED:
        values, meta = price_block(root, prior, mapping, k)
        blocks.append(values)
        results[str(k)] = dict(**meta, groups=summarize(values, labels, values["kind"]))
    all_data = {k: np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    if len(all_data["index"]) != 440 or len(np.unique(all_data["index"])) != 440:
        raise ValueError("Wrong matching panel")
    groups = summarize(all_data, labels, all_data["kind"])
    previous = read(prior / "analysis/report.json", OLD_REPORT)["pair_means"]
    pair_means = equal_pairs(results, labels, previous)
    print(
        "All frames",
        [
            (k, round(v["mae"], 5), round(v["electrostatic"], 5))
            for k, v in groups["all"]["models"].items()
        ],
    )
    print(
        "Equal pairs",
        [
            (k, round(v["mae"], 5), round(v["electrostatic"], 5))
            for k, v in pair_means["all"]["means"].items()
        ],
    )
    write(
        root / "matched/analysis/report.json",
        dict(
            control=OLD_MAP,
            blocks=results,
            groups=groups,
            pair_means=pair_means,
            control_report=OLD_REPORT,
            mapping=digest(root / "matched/analysis/mapping.json"),
            contacts=digest(root / "contacts/sites.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.root, a.prior)
