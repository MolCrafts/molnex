"""Emit only response, distance and score summaries. Never ship source geometries."""

from __future__ import annotations

from math import dist, sqrt

ARMS = ("base", "moment", "uniform", "local", "joint", "separate", "cross", "allowed")
FILES = (
    ("switch89", 89, "results"),
    ("field90", 90, "results"),
    ("read91", 91, "readout"),
    ("ref91", 91, "supervision"),
    ("limit93", 93, "results"),
    ("fit94", 94, "params"),
    ("run92", 92, "native-full"),
    ("run94", 94, "native-full"),
    ("lock92", 92, "lock"),
    ("lock94", 94, "lock"),
)
SCORES = (("result92", 92, "results"), ("result94", 94, "results"))


def add(sources, options, score):
    for rows, tokens in ((FILES, options), (SCORES, score)):
        if tokens:
            for (key, n, stem), v in zip(rows, tokens, strict=True):
                sources[key] = (n, "records/" + stem + ".json", v)


def require(cond):
    if not cond:
        raise ValueError("Unmatched local fields or water signatures")


def matrix(s, files):
    old, new = s["read91"], s["fit94"]
    n, k = s["run92"], s["run94"]
    p = s["pins"]
    require(
        s["switch89"]["results"] == p["field"]
        and s["switch89"]["axes"] == ["internal", "field", "coupling"]
        and old["signature"]["labels"] == p["ref91"]
        and new["signature"]["readout"] == p["read91"]
        and s["limit93"]["header"]["readout"] == p["read91"]
        and s["lock92"]["signature"]["native"] == p["run92"]
        and s["lock94"]["signature"]["replay"] == p["run94"]
        and s["lock92"]["rows"] == s["lock94"]["rows"]
        and k["signature"]["source"] == p["lock92"]
        and n["signature"]["models"] == p["read91"]
        and k["signature"]["params"] == p["fit94"]
        and len(n["proofs"]) == 960
        and len(k["proofs"]) == 576
        and n["steps"] == k["steps"] == 0
    )
    references = s["ref91"]
    models = {}
    params = files["local_fields"] = [
        [
            "model",
            "qH_e",
            "alphaO_A3",
            "alphaH_A3",
            "thole",
            "uniform_error",
            "error_2.85",
            "error_3.65",
            "error_5.50",
        ]
    ]
    pairs = files["source_pairs"] = [
        [
            "OO_shell_A",
            "i",
            "j",
            "partner_OO_A",
            "partner_minimum_A",
            "kind",
            "response_kcal_mol",
            *ARMS,
        ]
    ]
    for key in ARMS:
        a = (old if key in old["arms"] else new)["arms"][key]
        t = a["template"]
        vec = [t["q"][1], *t["alpha"][:2], t["thole"]]
        err = a["errors"] if key in old["arms"] else a["errors"]["joint"]["errors"]
        params.append([key, *vec, *err])
        models[key] = dict(parameters=vec, errors=err, blocks=a["response"])
    shells = []
    for num, stamp in enumerate(references["shells"]):
        name = "shell" + str(num)
        require(stamp == p[name])
        row = s[name]
        target = row["target"]
        sources = row["sources"]
        m = new["masks"]["allowed"][num + 1]
        cells = []
        for i, x in enumerate(sources):
            for j, y in enumerate(sources):
                if i > j:
                    continue
                oo = dist(x[0], y[0])
                close = min(dist(p, q) for p in x for q in y)
                require(bool(m[i][j]) == (close >= 1.45 and oo >= 2.40) and m[i][j] == m[j][i])
                kind = "single" if i == j else "pair" if m[i][j] else "overlap"
                cells.append([i, j, oo, close, kind])
                pairs.append(
                    [
                        row["distance"],
                        i + 1,
                        j + 1,
                        oo,
                        close,
                        kind,
                        target[i][j],
                        *(models[a]["blocks"][num][i][j] for a in ARMS),
                    ]
                )
        shells.append(dict(distance=row["distance"], matrix=target, cells=cells))
    limits = {}
    bounds = files["fixed_field_bounds"] = [
        ["field", "reciprocal45", "symmetry16", "stable16", "dual_bound", "near16", "allowed16"]
    ]
    for key, a in s["limit93"]["models"].items():
        line = [
            a["reciprocal"]["rms"],
            a["symmetric"]["rms"],
            a["stable"]["rms"],
            a["stable"]["certificate"]["lower"],
            a["near"]["rms"],
            new["bounds"].get(key, {}).get("allowed", {}).get("rms"),
        ]
        limits[key] = line
        bounds.append([key, *line])
    shares = files["response_switches"] = [
        ["group", "model", "internal", "field", "coupling", "MAE"]
    ]
    group = {}
    for subset, info in s["switch89"]["groups"].items():
        group[subset] = {}
        for name, row in info["models"].items():
            group[subset][name] = row["mae_shift"] + [row["mae"]]
            shares.append([subset, name, *group[subset][name]])
    distances = []
    scale = files["isolated_work"] = [["scale", "model", "density", "point", "damped"]]
    for row in s["field90"]["summary"]:
        values = {
            name: [z["mae"][k] for k in ("density", "point", "damped")]
            for name, z in row["models"].items()
        }
        for name, v in values.items():
            scale.append([row["scale"], name, *v])
        distances.append(dict(scale=row["scale"], mae=values))
    mu = [old["projection"][name]["mu"][2] for name in ("original", "target")]
    replay = dict(
        count=len(n["proofs"]) + len(k["proofs"]),
        force=max(n["maxima"]["force"], k["maxima"]["force"]),
        energy=max(n["maxima"]["energy"], k["maxima"]["energy"]),
    )
    return dict(
        models=models,
        shells=shells,
        bounds=limits,
        groups=group,
        series=distances,
        mu=mu,
        replay=replay,
    )


def scores(s, files):
    r, a = s["result92"], s["result94"]
    require(
        r["lock"] == s["pins"]["lock92"]
        and a["lock"] == s["pins"]["lock94"]
        and a["original"] == s["pins"]["result92"]
        and r["names"] == a["names"] == ["leading", "full"]
        and all(r["scores"][m] == a["scores"][m] for m in ("base", "joint"))
    )
    records = {**r["scores"], **a["scores"]}
    trials = []
    table = files["triples"] = [["case", "seed", "endpoint", "PBE0_kcal_mol", *ARMS]]
    stats = files["triples_mae"] = [
        ["model", "endpoint", "MAE", "RMSE", "bias", "P95", "seed137", "seed1137", "seed2137"]
    ]
    for i, key in enumerate(s["lock92"]["rows"]):
        y = r["reference"][i]
        v = {**s["run92"]["predictions"][key], **s["run94"]["predictions"][key]}
        values = {name: [v[name][k] for k in r["names"]] for name in ARMS}
        trials.append(dict(key=key, target=y, predictions=values))
        for j, kind in enumerate(r["names"]):
            table.append([key, key.split("-")[0], kind, y[j], *(values[name][j] for name in ARMS)])
    for name in ARMS:
        d = records[name]
        for j, kind in enumerate(r["names"]):
            e = [v["predictions"][name][j] - v["target"][j] for v in trials]
            require(
                len(e) == 48
                and abs(sum(map(abs, e)) / 48 - d["mae"][j]) < 1e-10
                and abs(sqrt(sum(x * x for x in e) / 48) - d["rmse"][j]) < 1e-10
            )
            stats.append(
                [
                    name,
                    kind,
                    *(d[k][j] for k in ("mae", "rmse", "bias", "p95")),
                    *(x[j] for x in d["seeds"]),
                ]
            )
    pairs = {**r["contrasts"], **a["contrasts"]}
    gates = {
        "joint-base": r["primary"],
        "allowed-joint": a["gates"]["joint"],
        "allowed-base": a["gates"]["base"],
    }
    return dict(arms=records, rows=trials, pairs=pairs, tests=gates, decision=a["passed"])
