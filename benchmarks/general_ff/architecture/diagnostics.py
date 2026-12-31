"""Aggregate signed architecture controls. Exclude coordinates, labels and per-pair scores."""

from __future__ import annotations

INPUTS = {
    "joinedDev": (
        88,
        "cache/dev.json",
        "f6aae7b311c2ca8565b3fee8995ef40e09367b78e1beb6efed1f4242f6937af4",
    ),
    "fieldDev": (
        87,
        "records/dev.json",
        "b672f6461fcb8211b980047297432512b3fb3f39cd6bc7536bbc8d3bc443f9d3",
    ),
    "fieldRetro": (
        87,
        "records/confirm.json",
        "a7009a07401f9653e6203edac2fd956a8b94a1f656e9e898ab24839c84f2d542",
    ),
    "splitDev": (
        88,
        "eval/dev.json",
        "00ec5016b7a3c5036a047bfad30cdfabc00fed5dfad5ee72b391278e16458fc5",
    ),
    "splitRetro": (
        88,
        "eval/confirm.json",
        "23c73d6a8b4cb59caee56dda517359f541a5eaaeccdd07c0b4c49df07285b91d",
    ),
    "radialDev": (
        99,
        "records/dev.json",
        "f673f8e3a9643ec374e590f772423fd92e9403c1081c674a84cf07f57a1c9356",
    ),
    "radialRetro": (
        99,
        "records/confirm.json",
        "f3557a0adf4f58bc1ca351b77c494210157289025831e07d2537ece2ea6101ad",
    ),
    "cluster": (
        95,
        "records/full.json",
        "15bae10ae4ce5ac1534a21869b0a85b632fd08bd9c60911c96ba21813f3ad2a7",
    ),
    "remap": (
        96,
        "records/results.json",
        "f867a0683aa79c27628cd2088973c287c1e51632f8be0901af7050c24444fc72",
    ),
    "strain": (
        97,
        "records/results.json",
        "1873e25e0a4025915aa3575b386f0b92dce0a7e2775fc396c675a1c44fc63ed8",
    ),
    "control": (
        98,
        "records/results.json",
        "89bd058465f1337cadcc5681ea5c6a983c6777d43d2a44c97740c0a4712df2ba",
    ),
    "compiled": (
        100,
        "records/native.json",
        "6ef54ae04b8b8aae45e41c089c4ce239fb1f70cfeca120fd76efb23322d60afb",
    ),
    "replay": (
        101,
        "records/compatible.json",
        "d25483cbe23d39d5b22c9729635208f8573f47c1bfbaff2f2569557bc41d1c25",
    ),
    "first": (
        101,
        "records/rank1.json",
        "1dda35f00bfb3e724f73f13e97f5c4369a7e75d6f507b92c2b3588dda110b4d5",
    ),
    "census": (
        101,
        "records/coverage.json",
        "d218d47c1768f388884036b31f2bdf65d49d45a43e641bc7d22c01da3cc2a861",
    ),
    "rejected": (
        101,
        "records/rejected.json",
        "a297fca9400388a1e6766529c49fb99ca6e4467fa858e88495412f5cfcaea0fc",
    ),
    "isolated": (
        102,
        "records/sensitivity.json",
        "b1b17f8b66df0e9983ec72fb5cd0e055425052d3b7a93c700fb9f46a9b4cd04b",
    ),
    "frameCheck": (
        102,
        "records/geometry.json",
        "159a6031194557b078c0ef2ceb2c3a21fff3f717a245daffa5bbbfbf65a883d6",
    ),
    "projection": (
        103,
        "release/manifest.json",
        "7065e7c020ca93b5f3503596d5ce1bf7665bb9827b71ed04669e4d6df20afd45",
    ),
    "deviation": (
        103,
        "records/evaluation.json",
        "868b0cf50501c648850415c6837dcca588eec36c4f12e0280bace51a5a331422",
    ),
    "nativeProjection": (
        103,
        "records/native.json",
        "8eb614ba0762a11fe936fdd61cde9cde6c5cfbbfb862f607a1f4a7e33e6d95cf",
    ),
    "directions": (
        104,
        "records/validation.json",
        "72de7d9e07ea8eca2cec5b7a0b535e21abb4cd44418323a13ec62838b6e71de7",
    ),
    "newsites": (
        104,
        "records/triples.json",
        "a986feb99da0dd42556f2652cc59b6acc27b78cc64134fc81f36cd77c3c2ebde",
    ),
    "bounds5": (
        104,
        "records/capacity.json",
        "8a47d3ddf900dbff8eb8a8385ecaf85f5821ae219f474a3f07244002a224a2b9",
    ),
    "gauge": (
        105,
        "records/results.json",
        "808337d263a35eebbce9185a3b302dbf05e140556c1fb89f706466c897c98480",
    ),
    "learned": (
        106,
        "records/table.json",
        "f6d4d16864e0bf7ebf5a1120d7d76d103410a098a3c9e64db1f33ec22b24bbcc",
    ),
    "held": (
        106,
        "records/review.json",
        "9d50ddc8d738cd5f78551d3c1bcab840ecc16a54c9b3763d7eb0f05821b2a0a1",
    ),
}
ARMS = ("B", "Q", "O", "H", "C", "U", "T")


def add(sources, independent):
    sources.update(INPUTS)
    if independent:
        sources["independent"] = (107, "records/results.json", independent)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def radial(s, files):
    out = {}
    csv = [
        [
            "split",
            "range",
            "model",
            "energy_mae",
            "fragment_force_mae",
            "remainder_energy_mae",
            "remainder_force_mae",
            "mse_cross_energy",
            "mse_cross_force",
        ]
    ]
    for phase, tag in (("dev", "Dev"), ("confirm", "Retro")):
        a, b = s["split" + tag], s["radial" + tag]
        check(
            s["joinedDev"]["reference"] == s["pins"]["fieldDev"]
            and a["labels"]
            == b["label"]
            == s["pins"]["joinedDev" if phase == "dev" else "fieldRetro"]
            and a["frames"] == b["frames"] == 3 * a["pairs"]
            and b["split"] == a["split"] == phase
            and s["isolated"]["scores"][phase] == s["pins"]["split" + tag],
            "Mismatched component examples",
        )
        out[phase] = dict(pairs=a["pairs"], groups={})
        for scope in ("all", "near", "mid", "far"):
            g = b["groups"][scope]
            values = {k: g["metrics"][k]["mae"] for k in ("j1", "j72", "j88")}
            variants = {}
            for k, term in g["terms"].items():
                v = [*g["metrics"][k]["mae"], *g["metrics"]["r" + k]["mae"], *term["cross"]]
                variants[k] = v
                csv.append([phase, scope, k, *v])
            out[phase]["groups"][scope] = dict(fields=values, variants=variants)
        d = s["isolated"]["results"][phase]["filtered"]["groups"]["all"]["metrics"]
        out[phase]["clean"] = {k: d[k]["mae"] for k in ("j88", "s88", "p88")}
    files["components"] = csv
    return out


def native(s, files):
    B = s["compiled"]["summary"]
    coverage = s["census"]["summary"]
    check(
        s["replay"]["prior"] == s["pins"]["compiled"]
        and s["replay"]["rejected"] == s["pins"]["rejected"]
        and s["replay"]["passed"]
        and s["cluster"]["passed"]
        and s["compiled"]["passed"]
        and B["cases"] == B["exact"] + B["rigid"] == len(s["replay"]["inputs"])
        and s["isolated"]["geometry"] == s["pins"]["frameCheck"],
        "Mixed export versions",
    )
    classes = {
        "cluster": [sum(len(v) for v in s["cluster"]["records"].values()), s["cluster"]["maxima"]],
        "remap": [len(s["remap"]["results"]), s["remap"]["maxima"]],
        "rank2": [B["cases"], B["maximum"]],
        "rank1": [s["first"]["summary"]["count"], s["first"]["summary"]["maximum"]],
        "projected": [
            s["nativeProjection"]["summary"]["cases"],
            s["nativeProjection"]["summary"]["native"],
        ],
    }
    rows = [[label, n, stats["energy"], stats["force"]] for label, (n, stats) in classes.items()]
    files["native-controls"] = [["branch", "cases", "native_max_energy", "native_max_force"], *rows]
    qm = s["deviation"]["summary"]
    shifts = {}
    csv = [
        [
            "split",
            "variant",
            "frames",
            "energy_mae",
            "force_mae",
            "delta_energy",
            "delta_force",
            "near_delta_force",
            "peak_p95",
            "peak_max",
        ]
    ]
    for split, v in qm.items():
        stats = {}
        for name, q in v["methods"].items():
            stats[name] = [
                *q["error"]["mae"],
                *q["change"]["mae"],
                q["by_distance"][0]["change"]["mae"][1],
                q["atom_peak_p95"],
                q["atom_max"],
            ]
            csv.append([split, name, v["frames"], *stats[name]])
        shifts[split] = dict(frames=v["frames"], effects=stats)
    files["quadrupole-projection"] = csv
    return dict(
        rows=rows,
        exact=B["exact"],
        rigid=B["rigid"],
        peak=B["maximum"]["projection_gap"],
        rank1=sum(z["checked_graphs"] for z in coverage.values()),
        graphs=sum(z["graphs"] for z in coverage.values()),
        files=s["replay"]["native_files"],
        invalid=len(s["rejected"]["failures"]),
        shifts=shifts,
        retired=s["isolated"]["fit"]["selection"]["removed_frames"],
    )


def source(s, files):
    check(
        s["control"]["parent"] == s["pins"]["strain"]
        and s["strain"]["frames"] == s["control"]["frames"] == 48
        and s["gauge"]["count"] == 448
        and s["learned"]["source"] == s["pins"]["gauge"]
        and s["held"]["table"] == s["pins"]["learned"]
        and s["held"]["labels"] == s["pins"]["directions"],
        "Incompatible strain or field studies",
    )
    pressures = {}
    csv = [
        [
            "seed",
            "assignment",
            "induction_atm",
            "permanent_change_atm",
            "induction_energy",
            "permanent_energy",
        ]
    ]
    for tag, b in (s["gauge"]["source"] | s["gauge"]["seed"]).items():
        pressures[tag] = {}
        for name, q in b.items():
            record = [
                q[a]["mean"] for a in ("pressure", "perm_pressure_shift", "induction", "permanent")
            ]
            pressures[tag][name] = record
            csv.append([tag, name, *record])
    files["source-placement"] = csv
    fd = s["strain"]["summary"] | s["strain"]["seeds"]
    strain = {
        k: {
            f: [v["extrap"]["mean"], v["energy"]["mean"], v["error"]["absolute"]]
            for f, v in b.items()
        }
        for k, b in fd.items()
    }
    files["volume-derivatives"] = [
        ["sample", "field", "pressure_atm", "energy_kcal_mol", "max_pressure_error_atm"],
        *[[k, f, *v] for k, b in strain.items() for f, v in b.items()],
    ]
    native = {
        k: [v["before"]["absolute"], v["after"]["absolute"], v["force"]["absolute"]]
        for k, v in s["control"]["checks"]["fields"].items()
    }
    inputs = s["held"]["summary"]
    review = {
        name: [
            [q["all"], *q["by_distance"]]
            for q in [inputs[name][k] for k in ("U", "T", "response", "coulomb")]
        ]
        for name in ARMS
    }
    files["source-fields"] = [
        ["arm", "shell_A", "point_error", "damped_error", "response_error", "permanent_mae"],
        *[
            [k, x, *(q[i] for q in values)]
            for k, values in review.items()
            for i, x in enumerate(["mean", *s["held"]["radii"]])
        ],
    ]
    five = {}
    for k in ("base", "joint", "virtual"):
        v = s["directions"]["summary"][k]["all"]
        energy = s["newsites"]["scores"][k]
        five[k] = [v["mean"], *v["by_distance"], *energy["mae"], energy["p95"][1]]
    files["offsite"] = [
        [
            "arm",
            "mean_response",
            "r285",
            "r315",
            "r365",
            "r550",
            "leading_mae",
            "full_mae",
            "full_p95",
        ],
        *[[k, *v] for k, v in five.items()],
    ]
    return dict(
        pressure=pressures,
        strain=strain,
        native=native,
        review=review,
        five=five,
        radii=s["held"]["radii"],
        bound=s["bounds5"]["groups"]["virtual"]["limits"]["near"]["positive"]["rms"],
        maxerr=s["gauge"]["max_error"],
    )


def diagnostics(s, files):
    out = dict(
        radial=radial(s, files), native=native(s, files), source=source(s, files), trials=None
    )
    if "independent" in s:
        evidence = s["independent"]
        results = {}
        rows = [
            [
                "sampling",
                "model",
                "field",
                "damped",
                "leading_mae",
                "full_mae",
                "leading_p95",
                "full_p95",
            ]
        ]
        for ensemble, values in evidence["summary"].items():
            check(
                len(values["keys"]) == 48 and set(values["scores"]) == set(ARMS),
                "Bad trimer evaluation",
            )
            scores = {}
            for k in ARMS:
                r = values["scores"][k]
                point = values["fields"][k]
                a = [point["U"]["mean"], point["T"]["mean"], *r["mae"], *r["p95"]]
                scores[k] = a
                rows.append([ensemble, k, *a])
            results[ensemble] = dict(
                scores=scores, contrasts=values["contrasts"], passed=values["passed"]
            )
        out["trials"] = dict(summary=results, passed=evidence["passed"])
        files["liquid-triples"] = rows
    return out
