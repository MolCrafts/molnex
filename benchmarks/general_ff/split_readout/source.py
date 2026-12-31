"""Establish molecule, frame, atom, force and source identities before fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from medium_contacts import panel
from nonbonded.identity import digest, read, save
from rigid_force import radial
from split_readout import kernel as k
from split_readout.kernel import checked

PLAN = "510af47cc3aa0e39edb23246fa703b16b5faab56c52a9bb30711aedabca04071"
RELEASE = {
    65: "c50fab977941771e02ee7a626418bec7cd297a440be82c1ce988adcfe073682e",
    78: "00c2db6bf322a658b76c8ef4797752eaf052811945bda3703b065013aa43310c",
}
PARENTS = {
    65: "8275d1482845084a443a92b17f6eb3f2c0078c078292ba1844ebe90c8f017990",
    72: "b74e75ca16a47531cf9fdcbcbac91221c08029fddacf7ffa6757658b1aefda2c",
    78: "7fa7f93fa3a37a1ad6a2e481e38b015c25541ad5799fc093cf51d662cc31987f",
}
ISOLATED = dict(
    fit="b779c0a480dcffd6826a0633f96e61f0dce272d47930b1b01e489159ad261148",
    dev="71e438ecb5594fc44791380fdc7dad00df43cfadca48817b843dd68f7f2bb9dd",
)
N = 8256
MONOMERS = 384
CONTACTS = 1701363


def headers(root, dirs, contacts):
    checked(digest(root / "evidence/spec.md") == PLAN, "Changed protocol")
    a, b, c = (read(dirs[i] / "cache/fitting.json", PARENTS[i]) for i in (65, 72, 78))
    checked(
        a["records"] == b["records"] == c["records"]
        and a["labels"] == c["labels"]
        and all(b["parts"][s] == h for s, h in ISOLATED.items())
        and c["parent"] == PARENTS[65],
        "Unmatched corpus",
    )
    doc = panel.inputs(contacts)
    rows = panel.selected(doc, "fit", 2432) + panel.selected(doc, "dev", 320)
    geom = read(dirs[65] / "cache/geometry.json", a["geometry"])
    checked(
        geom["records"] == a["records"][-2752:] == [r["pair"] for _, r in rows]
        and geom["indices"] == [i for i, r in rows],
        "Reordered fitting rows",
    )
    for split, n in (("fit", 2432), ("dev", 320)):
        signed = read(contacts / "qm" / (split + ".json"), a["labels"][split])
        checked(
            signed["split"] == split
            and signed["indices"] == [i for i, r in rows if r["split"] == split]
            and len(signed["indices"]) == n,
            "Wrong force source",
        )
    ids = geom["ids"]
    checked(
        len(ids) == len(set(ids)) == MONOMERS
        and set(ids) == {r[key] for _, r in rows for key in ("left", "right")},
        "Missing graph",
    )
    return doc, rows, ids, dict(zip((65, 72, 78), (a, b, c), strict=True))


def paths(dirs, meta):
    z = {}
    for i in dirs:
        p = dirs[i] / "cache/fitting.npz"
        checked(digest(p) == meta[i]["arrays"], "Altered cache")
        z[i] = p
    return z


def pair_weights(root, num, mode):
    header = read(root / "release/manifest.json", RELEASE[num])
    arm = header["choice"][mode]
    record = header["tables"][arm]
    path = root / "release" / (arm + ".npy")
    checked(
        digest(path) == record["sha256"]
        and record["shape"] == [1024, 4]
        and arm.endswith("_" + mode),
        "Mismatched readout",
    )
    w = np.load(path, allow_pickle=False)
    checked(w.shape == (1024, 4) and np.isfinite(w).all(), "Invalid parameters")
    return w


def extract(z, ids, rows, doc):
    a, b, c = (z[n] for n in (65, 72, 78))
    data = {}
    for key in ("n", "dev", "pair", "atoms"):
        t = a[key][-N:]
        np.testing.assert_array_equal(b[key][-N:], t)
        np.testing.assert_array_equal(c[key][-N:], t)
        data[key] = t
    checked(
        int(data["n"].sum()) == CONTACTS
        and np.all(a["has_force"][-N:])
        and np.all(b["valid"][-N:])
        and np.all(b["domain"][-N:] == 2)
        and np.all(a["medium"][-N:]),
        "Invalid coverage",
    )
    np.testing.assert_array_equal(data["dev"], np.arange(N) >= 7296)
    np.testing.assert_array_equal(data["pair"], 6852 + np.arange(N) // 3)
    data["indices"] = np.array([i for i, _ in rows])
    data["keys"] = np.array([r["key"] for _, r in rows])
    data["pairs"] = np.array([r["pair"] for _, r in rows])
    data["names"] = np.array([[r["left"], r["right"]] for _, r in rows])
    np.testing.assert_array_equal(a["original"][-N:], 5120 + np.repeat(data["indices"], 3))
    data["r"] = a["r"][-CONTACTS:]
    data["unit"] = a["direction"][-CONTACTS:]
    np.testing.assert_array_equal(data["r"], b["r"][-CONTACTS:])
    np.testing.assert_array_equal(data["r"], c["r"][-CONTACTS:])
    np.testing.assert_array_equal(data["unit"], c["direction"][-CONTACTS:])
    count = np.array([len(doc["monomers"][s]["z"]) for s in ids])
    dev = np.array([doc["monomers"][s]["split"] == "dev" for s in ids])
    atom = int(count.sum())
    checked(
        len(ids) == 384 and int(dev.sum()) == 64 and count.max() <= k.CAP and atom == 5525,
        "Unexpected molecule size",
    )
    np.testing.assert_array_equal(count, b["count"][-MONOMERS:])
    np.testing.assert_array_equal(1 + dev, b["anchor"][-MONOMERS:])
    h = b["features"][-atom:]
    q = b["fields"][-atom:, 0]
    begin = np.cumsum(count) - count
    checked(abs(np.add.reduceat(q, begin)).max() < 1e-8, "Charge not conserved")
    kind = a["kind"][-atom:]
    elements = np.asarray(k.CHEM)[kind]
    np.testing.assert_array_equal(elements, np.concatenate([doc["monomers"][s]["z"] for s in ids]))
    data.update(
        ids=np.array(ids), count=count, element=elements, h=h, q=q, site_dev=np.repeat(dev, count)
    )
    lookup = a["lookup"]
    np.testing.assert_array_equal(lookup, c["lookup"])
    idx = {}
    for side in ("l", "u"):
        v = a[side][-CONTACTS:]
        np.testing.assert_array_equal(v, c[side][-CONTACTS:])
        other = b[side][-CONTACTS:]
        np.testing.assert_array_equal(lookup[v] // 16, other)
        idx[side] = v
        data[side] = other - (len(b["features"]) - atom)
    for x, y in (("l", "u"), ("u", "l")):
        np.testing.assert_array_equal(lookup[idx[x]] % 16, kind[data[y]])
    for key in ("pol", "pol_force", "y", "force"):
        np.testing.assert_allclose(a[key][-N:], c[key][-N:], rtol=0, atol=1e-8)
    data.update(
        target=np.column_stack((a["y"][-N:], a["force"][-N:])),
        jref=b["y"][-N:],
        induced=np.column_stack((a["pol"][-N:], a["pol_force"][-N:])),
    )
    for name, obs in (("r1", a), ("cloud", c)):
        data[name] = np.column_stack((obs["cp"][-N:], obs["cp_force"][-N:]))
    data["category"] = np.array([r["category"] for _, r in rows])
    data["face"] = np.array([r["face"] for _, r in rows])
    return data, idx


def positions(data, doc, rows):
    lookup = {s: i for i, s in enumerate(data["ids"])}
    atom = np.cumsum(data["count"]) - data["count"]
    cuts = np.r_[0, np.cumsum(data["n"])]
    triples = []
    for index, (_, r) in enumerate(rows):
        x = panel.cartesian(doc, r, True)
        ai, bi = lookup[r["left"]], lookup[r["right"]]
        na, nb = data["count"][[ai, bi]]
        left, right = atom[[ai, bi]]
        d, dist = radial.displacement(x, na)
        sl = slice(cuts[3 * index], cuts[3 * (index + 1)])
        np.testing.assert_allclose(
            data["unit"][sl], (d / dist[..., None]).reshape(-1, 3), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(data["r"][sl], dist.ravel(), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(
            data["l"][sl].reshape(3, na, nb),
            np.broadcast_to((left + np.arange(na))[None, :, None], dist.shape),
        )
        np.testing.assert_array_equal(
            data["u"][sl].reshape(3, na, nb),
            np.broadcast_to((right + np.arange(nb))[None, None, :], dist.shape),
        )
        triples.append((left, na, right, nb))
    data["slices"] = np.repeat(triples, 3, axis=0)
    np.testing.assert_array_equal(data["atoms"], data["slices"][:, 1] + data["slices"][:, 3])
    np.testing.assert_array_equal(data["n"], data["slices"][:, 1] * data["slices"][:, 3])


def short_values(data, idx, cache, dirs):
    w = {}
    for i, mode in enumerate(("static", "mutual")):
        code = mode[0]
        w[code + "60"] = cache["start"][:, i, :]
        for num in (65, 78):
            w[code + str(num)] = pair_weights(dirs[num], num, mode)
    keys = np.unique(np.concatenate(list(idx.values())))
    loc = {s: np.searchsorted(keys, t) for s, t in idx.items()}
    h = cache["features"][keys]
    fitted = h @ np.concatenate(list(w.values()), axis=1)
    param = cache["prior"][keys, None, :] * np.exp(
        cache["limits"] * np.tanh(fitted.reshape(len(keys), -1, 4))
    )
    vals = {name: np.empty((N, 4)) for name in w}
    stops = np.r_[0, np.cumsum(data["n"])]
    for j in range(0, N, 3):
        sl = slice(stops[j], stops[j + 3])
        _, na, _, nb = data["slices"][j]
        r = data["r"][sl].reshape(3, na, nb)
        d = data["unit"][sl].reshape(3, na, nb, 3) * r[..., None]
        ids = [val[sl].reshape(3, na, nb)[0] for val in loc.values()]
        p, q = (param[v] for v in ids)
        for step, name in enumerate(w):
            e, f = radial.short_range(p[:, :, step], q[:, :, step], d, r)
            vals[name][j : j + 3] = np.column_stack((e, f))
    return vals


def generate(root, large, static, joint, contacts):
    dirs = {65: large, 72: static, 78: joint}
    doc, rows, ids, meta = headers(root, dirs, contacts)
    files = paths(dirs, meta)
    path = root / "cache/medium.npz"
    checked(not path.exists(), "Source already sealed")
    with (
        np.load(files[65], allow_pickle=False) as a,
        np.load(files[72], allow_pickle=False) as b,
        np.load(files[78], allow_pickle=False) as c,
    ):
        data, idx = extract({65: a, 72: b, 78: c}, ids, rows, doc)
        print("verified identities", flush=True)
        positions(data, doc, rows)
        print("verified distances and directions", flush=True)
        data.update(short_values(data, idx, a, dirs))
    checked(
        all(x.dtype.kind in "US" or np.isfinite(x).all() for x in data.values()), "Nonfinite cache"
    )
    np.savez(path, **data)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                arrays=digest(path),
                frames=N,
                contacts=CONTACTS,
                graphs=len(ids),
                plan=PLAN,
                source=PARENTS,
                release=RELEASE,
                program=digest(Path(__file__)),
                kernel=digest(Path(k.__file__)),
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "large", "static", "joint", "contacts"):
        parser.add_argument(key, type=Path)
    generate(**vars(parser.parse_args()))
