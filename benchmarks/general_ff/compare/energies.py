"""Cross fragment energy tables in common Å, e and kcal/mol. No distance cutoff."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from spherical import COULOMB, cross_distances
from splinter_prepare import digest, load, save

from compare.components import cli, geometries
from medium.contacts import prior

PAIRS = "d5e8187148f5059ab2e3622a495d5833a042435878dfadccb41611ca37d3d691"
GAFF = "5def05d1fed60f8bfa6958f3f2dcd2387905dbc4e429dd19efdf47aaab4105a6"
SAPT = "f7235fe018a7862338ca3ed090828d24b7746755480df89ce5e2003e38838d1f"
MEDIUM = "9fdfcc640ecbf4dfe8bf747519a402b3877c573f1e13a779d5524cbe5856fb3c"
R1 = "a3acf7d748e2e730b3a2a2674990c3bf63aabe3c4a3b343fb631514580a50b09"
POST = "95e07daf2a72b8aa32a1be369c893c3bce6d0a8df85fb59066704ff6a4973297"
OFFICIAL = 332.0637141491396
MM = ("ff_total", "pol_total", "ELEC", "POLARIZATION", "DISP", "PAULI", "CHARGE_TRANSFER")
ALIAS = ("ff_total", "pol_total", "pol", "pol_ind", "pol_disp", "pol_rep", "pol_ct")


def lj(a, b, d, *, shift=False):
    sig = (np.asarray(a["sigma"])[:, None] + np.asarray(b["sigma"])[None]) * 0.5
    eps = np.sqrt(np.asarray(a["epsilon"])[:, None] * np.asarray(b["epsilon"])[None])
    if not ((sig >= 0).all() and (eps >= 0).all() and (d > 0).all()):
        raise ValueError("Invalid Lennard-Jones input")
    t = (sig / d) ** 6
    value = 4 * eps * t * (t - 1)
    if shift:
        cut = (sig / 10.0) ** 6
        value = np.where(d < 10, value - 4 * eps * cut * (cut - 1), 0.0)
    return value.sum((1, 2))


def point(a, b, d, k):
    return k * np.einsum("fij,i,j->f", 1.0 / d, a, b)


def prior_energy(root, hashcode, index, info):
    folder = root / "contacts"
    report = load(folder / "report.json", hashcode)
    file = folder / ("scan.npz" if index < 0 else f"{index}.npz")
    rec = report["manifests"][str(index)]
    if (
        digest(file) != rec["energy"]
        or rec["parent"] != info["file"]
        or rec["sites"] != report["sites"]
        or rec["columns"] != ["direct", "effective", "shells", "valence", "cloud"]
    ):
        raise ValueError("Mismatched historical energy")
    with np.load(file) as f:
        return f["energy"]


def matched(a, block, d, rows, selection, first, second):
    root = a.run / "matched/analysis"
    file = root / f"{block}.npz"
    meta = load(root / "report.json", POST)
    if digest(file) != meta["blocks"][str(block)]["hash"]:
        raise ValueError(block)
    shifted = lj(first, second, d, shift=True)
    k = 332.06371 / 1.0000346111527092
    with np.load(file) as f:
        np.testing.assert_array_equal(f["index"], rows["index"][selection])
        np.testing.assert_array_equal(f["reference"][:, 2, 0], rows["reference"][selection])
        np.testing.assert_allclose(
            f["effective_elec"], rows["r1"][selection] * (k / COULOMB), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            f["point_elec"], rows["r1_direct"][selection] * (k / COULOMB), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(f["lj"], shifted, rtol=2e-8, atol=1e-6)
        return float(abs(f["lj"] - shifted).max())


def process(task):
    a, i = task
    folder = a.root
    book = load(folder / "records/pairs.json", PAIRS)
    pairs = [p for p in book["pairs"] if p["index"] == i]
    raw = load(folder / "records/catalog-official.json", book["tables"])
    gaff = load(folder / "records/gaff.json", GAFF)["tables"]
    base, roster = prior(a.earlier / "analysis", i)
    f18 = prior_energy(a.medium, MEDIUM, i, roster)
    f22 = prior_energy(a.run, R1, i, roster)
    name = "scan" if i < 0 else str(i)
    file = folder / f"clusters/{name}.npz"
    detail = load(file.with_suffix(".json"))
    if (
        detail["inputs"] != PAIRS
        or digest(file) != detail["sha256"]
        or tuple(detail["columns"]) != MM
        or detail["script"] != digest(Path(__file__).with_name("official_pairs.py"))
    ):
        raise ValueError("Different force field evaluation")
    with np.load(file) as f:
        ext = f["scores"]
        mask = f["pol"]
    n = len(base)
    if ext.shape != (n, len(MM)) or sum(p["n"] for p in pairs) != n:
        raise ValueError(name)
    values = dict(
        es_reference=base["reference"],
        kind=base["kind"],
        min_r=base["min_r"],
        index=base["index"],
        pair=base["pair"],
        pol_ok=mask,
        b7s=base["energy"][:, 1],
        b8m=f18[:, 1],
        r1=f22[:, 1],
        b8m_direct=f18[:, 0],
        r1_direct=f22[:, 0],
        b8m_cloud=f18[:, 4],
        r1_cloud=f22[:, 4],
        ff=np.full(n, np.nan),
        ff_lj=np.full(n, np.nan),
        pol_q=np.full(n, np.nan),
        **dict(zip(ALIAS, ext.T, strict=True)),
    )
    if i >= 0:
        ref = load(folder / "components/index.json", SAPT)["archives"][i]
        src = folder / f"components/{i}.npy"
        if digest(src) != ref["sha256"] or ref["parent"] != roster["file"]:
            raise ValueError(src)
        y = np.load(src)[:, 2]
        np.testing.assert_array_equal(y[:, 1], base["reference"])
        values.update(
            reference=y[:, 0],
            exchange=y[:, 2],
            induction=y[:, 3],
            dispersion=y[:, 4],
            gaff_lj=np.full(n, np.nan),
        )
    history = {}
    error = 0.0
    for j, (sl, p, x, _, _) in enumerate(geometries(a, i, roster["pairs"], base)):
        case = pairs[j]
        l, r = case["left"], case["right"]
        if (
            case["j"] != j
            or case["start"] != sl.start
            or case["stop"] != sl.stop
            or l.split("/", 1)[1] != p["left"]
            or r.split("/", 1)[1] != p["right"]
            or not (mask[sl] == case["pol"]).all()
        ):
            raise ValueError(case)
        u, v = raw[l]["ff"]["params"], raw[r]["ff"]["params"]
        d = cross_distances(x, len(u["q"]))
        np.testing.assert_allclose(d.min((1, 2)), base["min_r"][sl], rtol=0, atol=1e-10)
        values["ff"][sl] = point(u["q"], v["q"], d, OFFICIAL)
        values["ff_lj"][sl] = lj(u, v, d)
        actual = values["ff_total"][sl]
        alternate = values["ff"][sl] + values["ff_lj"][sl]
        np.testing.assert_allclose(actual, alternate, rtol=1e-10, atol=1e-7)
        error = max(error, float(abs(actual - alternate).max()))
        if case["pol"]:
            values["pol_q"][sl] = point(
                raw[l]["pol"]["params"]["q"], raw[r]["pol"]["params"]["q"], d, OFFICIAL
            )
        if i >= 0:
            values["gaff_lj"][sl] = lj(gaff[l], gaff[r], d)
            if i == 3 and case["block"] in (476, 508, 562):
                history[case["block"]] = matched(a, case["block"], d, values, sl, gaff[l], gaff[r])
    for k, z in values.items():
        valid = mask if k.startswith("pol") and k != "pol_ok" else np.ones(n, bool)
        if z.shape != (n,) or not np.isfinite(z[valid]).all() or not np.isnan(z[~valid]).all():
            raise ValueError((k, z.shape))
    out = folder / f"energies/{name}.npz"
    np.savez(out, **values)
    report = dict(
        pairs=len(pairs),
        rows=n,
        pol=int(mask.sum()),
        official=detail,
        ff_check=error,
        shifted_match=history,
        hash=digest(out),
    )
    print(name, n, report["pol"], error, history, flush=True)
    return report


if __name__ == "__main__":
    p = cli()
    p.add_argument("run", type=Path)
    p.add_argument("medium", type=Path)
    a = p.parse_args()
    (a.root / "energies").mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        indices = list(range(-1, 9))
        out = list(pool.map(process, [(a, i) for i in indices]))
    save(
        dict(
            archives=dict(zip(indices, out, strict=True)),
            program=digest(Path(__file__)),
            inputs=PAIRS,
            components=SAPT,
            gaff=GAFF,
            medium=MEDIUM,
            r1=R1,
        ),
        a.root / "energies/index.json",
    )
