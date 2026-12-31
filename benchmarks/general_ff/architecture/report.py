"""Offline report. Publish scans and aggregate errors, never the medium contact records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

if __package__:
    from . import diagnostics, inversion, isolation, nearfield
else:
    import diagnostics
    import inversion
    import isolation
    import nearfield

BASE = Path(__file__).resolve().parent
FIXED = {
    "torsion": (
        82,
        "records/scores.json",
        "593cef75c2cbda2b2f8ea6f5f155d57db54652ccf9d5c2b670a200004dbe8a86",
    ),
    "one_four": (
        81,
        "records/scores.json",
        "2e82858d1cc2350a51e7373989f28bcb199217b8f55bb74248a391eef0833b31",
    ),
    "constant": (
        82,
        "records/fit.json",
        "964bb8d3ffbdde43ebb905d774e9b71bbc9b46ca9c521b96817a124af4e453ea",
    ),
    "periodic": (
        82,
        "records/periodic.json",
        "b3193d8c6d1883c18372ac523c01d7f0aa77d1b31ed19982d7139a74d20f1d96",
    ),
    "audit": (
        82,
        "evidence/predictions.json",
        "78d9358998ed641beb25f1c7b3b9ab99291348bc80f547baf682c7784c3e6138",
    ),
    "static": (
        72,
        "evaluation/confirm.json",
        "1ef98f20e583f0f6a37c5e62fbd3c6e73874caeb9f9ee8256d373d9b9911955f",
    ),
    "uniform": (
        83,
        "evaluation/scores.json",
        "4662c5882bbcca11b17044bd7689cf26cd26395431a3b9b0ee155e84a563a8ac",
    ),
    "trimer": (
        83,
        "evaluation/transfer.json",
        "d3a7395d888523be951d93b673d202e76ed15046653f485d849600b6c2fb4c17",
    ),
    "switches": (
        83,
        "records/switches.json",
        "4557cb5c4193695070c209535b757fd5b2845d4d39be2a5af335750496a115a4",
    ),
    "capacity": (
        85,
        "records/response.json",
        "a9aff67ee47752ab87ca87d58de655d14ca6e10cc6e8899224af562705c05f62",
    ),
    "stationary": (
        85,
        "records/stationary.json",
        "a76b3277768cb492acbf7ccab38ed74c55f9a5332147723b30882ea4cc051115",
    ),
}
MODEL = {
    "base": "60A P2",
    "fit": "只调 1–4",
    "control": "仅三重项",
    "multiple": "多谐波",
    "ff": "ByteFF-26",
    "pol": "ByteFF-Pol-25",
}
NAMES = {
    "dme": "二甲醚",
    "ethane": "乙烷",
    "ethanol": "乙醇",
    "methanol": "甲醇",
    "propane": "丙烷",
    "isopropanol": "异丙醇",
    "tertbutanol": "叔丁醇",
}
METHODS = ("reference", *MODEL)
STRATA = (
    "all",
    "near",
    "mid",
    "far",
    "category_P",
    "category_S",
    "category_halogen",
    "category_light",
    "face_False",
    "face_True",
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encoded(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def tables(out, files):
    for name, rows in files.items():
        f = io.StringIO(newline="")
        w = csv.writer(f)
        w.writerows(rows)
        (out / (name + ".csv")).write_bytes(f.getvalue().encode("utf-8-sig"))


def scans(s, files):
    names = {}
    curves = {}
    rows = [
        [
            "case",
            "cc_or_first_deg",
            "co_second_deg",
            "arm",
            "centered_kcal_mol",
            "torque1_kcal_mol_rad",
            "torque2_kcal_mol_rad",
        ]
    ]
    for k, values in s["curves"].items():
        mol, axis = k.split("-")
        multi = axis == "map"
        count = 96 if multi else 24
        names[k] = NAMES[mol] + " · " + ({"CC": "C–C", "CO": "C–O", "map": "C–C × C–O"}[axis])
        curves[k] = {}
        for m in METHODS:
            energy = values[m]["energy"]
            torque = values[m]["torque"]
            p = s["profiles"][k][m]
            require(
                len(energy) == len(torque) == count
                and abs(sum(energy) / count) < 1e-8
                and all(len(v) == 1 + multi for v in torque),
                "Unaligned scans",
            )
            curves[k][m] = dict(
                e=energy,
                f=torque,
                min=p["minimum"]["deg"],
                mae=[p["energy_mae"], p["torque_mae"]],
                barrier=p["barrier"],
            )
            for i, (e, t) in enumerate(zip(energy, torque, strict=True)):
                a, b = (7.5 + 30 * (i // 8), 7.5 + 45 * (i % 8)) if multi else (7.5 + 15 * i, "")
                rows.append([k, a, b, m, e, t[0], t[1] if multi else ""])
    require(len(names) == 11 and len(rows) == 1 + len(METHODS) * 336, "Incomplete profiles")
    files["torsion"] = rows
    return dict(names=names, models=MODEL, curves=curves, groups=s["groups"], bounds=s["bounds"])


def electrostatic(s, files):
    require(s["accepted"] and s["primary"] == ["r2_joint", "r2"], "Unaccepted static control")
    data = {}
    rows = [["subset", "pairs", "frames", "model", "mae", "bias", "p95", "rmse", "units"]]
    for k in STRATA:
        g = s["groups"][k]
        metrics = {
            m: g["metrics"][m] for m in ("r0", "r0_joint", "r1", "r1_joint", "r2", "r2_joint")
        }
        data[k] = dict(
            pairs=g["pairs"],
            frames=g["frames"],
            metrics=metrics,
            difference=g["contrasts"]["r2_joint-r2"],
        )
        for m, r in metrics.items():
            rows.append(
                [
                    k,
                    g["pairs"],
                    g["frames"],
                    m,
                    *(r[key] for key in ("mae", "bias", "p95", "rmse")),
                    "kcal/mol",
                ]
            )
    files["permanent"] = rows
    return data


def joint(s, files):
    g, h, d = s["sixfive"], s["refit"], s["cancel"]
    require(
        d["baseline"] == s["pins"]["sixfive"]
        and d["refit"] == s["pins"]["refit"]
        and d["electrostatic"] == s["pins"]["static"]
        and max(d["maxima"].values()) < 4e-5
        and h["shared_with"] == g["predictions"],
        "Incomparable releases",
    )
    groups = {}
    rows = [
        [
            "subset",
            "n",
            "model",
            "energy_mae",
            "fragment_force_mae",
            "energy_p95",
            "force_p95",
            "total_rmse",
            "permanent_rmse",
            "other_rmse",
            "cross_mse",
            "opposite_sign",
        ]
    ]
    for k in STRATA:
        z = h["groups"][k]
        parts = d["groups"][k]
        require(
            parts["frames"] == z["frames"] == s["static"]["groups"][k]["frames"],
            "Missing comparisons",
        )
        for m, v in parts["methods"].items():
            r = z["metrics"][m]
            require(
                math.isclose(v["total"]["mae"], r["mean"][0], abs_tol=1e-9),
                "Inconsistent aggregate",
            )
            rows.append(
                [
                    k,
                    z["frames"],
                    m,
                    *r["mean"],
                    *r["p95"],
                    *(v[t]["rmse"] for t in ("total", "permanent", "remainder")),
                    v["cross"],
                    v["different_sign"],
                ]
            )
        groups[k] = dict(
            m={k: v["mean"] for k, v in z["metrics"].items()},
            branches=parts["branches"],
            terms=parts["methods"],
        )
    files["interaction"] = rows
    return dict(
        groups=groups,
        first=g["passed"],
        second=h["recommend"],
        checks=d["maxima"],
        contrasts=[g["primary"], h["primary"]],
    )


def transfer(s, files):
    data = s.get("field", s["trimer"])
    variants = ["element", "r1"]
    if "field" in s:
        require(
            data["controls"] == s["pins"]["trimer"]
            and data["checks"]["cases"] == 1104
            and data["solutions"] == s["pins"]["fits"],
            "Unknown field solutions",
        )
        variants.extend(["element_iso", "r1_iso", "dipole", "gradient"])
    variants.append("pol")
    values = data["values"]
    require(len(values) == 69, "Incomplete trimer panel")
    files["trimers"] = [
        ["case", "reference", *variants],
        *([k, r["reference"], *(r[m] for m in variants)] for k, r in sorted(values.items())),
    ]
    uniform = {
        k: dict(n=r["molecules"], metrics={m: q["mean"] for m, q in r["scores"].items()})
        for k, r in s["uniform"]["groups"].items()
    }
    v = s["switches"]["cases"]
    require(len(v) == 12, "Missing physical switch")
    switches = {}
    for name, t in v.items():
        p = t["plan"]
        switches[name] = [
            p["retained_r1_parameters"],
            p.get("response_parameters", 0),
            len(p["files"]),
            t["physical"]["maximum"]["energy"],
            t["physical"]["maximum"]["force"],
        ]
    files["switches"] = [
        ["case", "parameters_r1", "head", "shards_including_manifest", "delta_e", "delta_force"],
        *([k, *z] for k, z in switches.items()),
    ]
    field = None
    if "field" in s:
        water = s["fits"]["records"][0]
        field = dict(
            stats=data["response"],
            target=sum(water["target"][i][i] for i in range(3)) / 3,
            molecule={
                k: dict(alpha=v["alpha"], iso=v["isotropic"]) for k, v in water["values"].items()
            },
        )
        files["response"] = [
            [
                "system",
                "arm",
                "iso_A3",
                "target_A3",
                "uniform_A3",
                "mixed_A3",
                "gradient_A3",
                "relative",
            ],
            *(
                [
                    r["index"],
                    m,
                    v["isotropic"],
                    sum(r["target"][i][i] for i in range(3)) / 3,
                    v["uniform"],
                    v["mixed"],
                    v["gradient"],
                    v["relative"],
                ]
                for r in s["fits"]["records"]
                for m, v in r["values"].items()
            ),
        ]
    limits = []
    for uid, r in s["capacity"]["records"].items():
        scalar = s["stationary"]["records"].get(uid, r["scalar"])
        limits.append(
            dict(
                system=uid,
                atoms=r["atoms"],
                method=r["method"],
                family=r["family"],
                carbon=r["carbon"],
                target=r["reference"][-1],
                r1=r["r1"]["eigenvalues"][-1],
                best=scalar["eigenvalues"][-1],
                residual=scalar["relative"],
            )
        )
    return dict(
        uniform=uniform,
        variants=variants,
        values=values,
        scores={k: v["scores"] for k, v in data["groups"].items()},
        field=field,
        limits=limits,
        switches=switches,
    )


def pack(a):
    sources = dict(FIXED)
    if a.total:
        sources.update(
            sixfive=(65, "evaluation/results.json", a.total[0]),
            refit=(78, "evaluation/results.json", a.total[1]),
            cancel=(78, "evaluation/decomposition.json", a.total[2]),
        )
    if a.fields:
        sources.update(
            field=(84, "records/results.json", a.fields[0]),
            fits=(84, "records/fits.json", a.fields[1]),
        )
    if a.water:
        sources.update(
            water=(86, "records/results.json", a.water[0]),
            terms=(86, "records/terms.json", a.water[1]),
        )
    require(not a.near or a.fields, "Near-field attribution requires 84")
    require(not a.triples or a.near, "Scores require the same native predictions")
    nearfield.add(sources, a.near, a.triples)
    require(not a.independent or a.diagnose, "Missing local source control")
    if a.diagnose:
        require(a.water and a.triples, "Use complete matched studies")
        diagnostics.add(sources, a.independent)
    if a.branches:
        require(a.diagnose and a.independent, "Missing earlier switch diagnostics")
        isolation.add(sources, a.branches)
    pins = {}
    s = {"pins": pins}
    provenance = {}
    roots = {
        int(next(k for k in p.parts[::-1] if k.startswith("general-ff-")).split("-")[2]): p
        for p in a.runs
    }
    use_inversion = any(117 <= i <= 122 for i in roots)
    if use_inversion:
        require(a.branches and set(range(117, 123)).issubset(roots), "Incomplete inversion studies")
        sources.update(inversion.INPUTS)
    if 123 in roots:
        require(use_inversion, "Paired response requires inversion coverage")
        sources.update(inversion.PAIRED)
    if a.near:
        ref = roots[91] / sources["ref91"][1]
        require(checksum(ref) == sources["ref91"][2], "Unknown supervision")
        for i, h in enumerate(json.loads(ref.read_bytes())["shells"]):
            sources["shell" + str(i)] = (91, f"records/set-{i}.json", h)
    for name, (version, rel, token) in sources.items():
        p = roots[version] / rel
        require(len(token) == 64 and checksum(p) == token, "Changed source " + name)
        pins[name] = token
        s[name] = json.loads(p.read_bytes())
        provenance[name] = dict(
            run="/".join(roots[version].parts[-2:]) if version == 65 else roots[version].name,
            file=rel,
            sha256=token,
        )
    require(
        s["torsion"]["predictions"] == pins["audit"] == s["periodic"]["predictions"]
        and s["audit"]["head"] == pins["constant"]
        and s["one_four"]["decision"]["passed"]
        and s["uniform"]["groups"]["test"]["passed"]
        and s["stationary"]["previous"] == pins["capacity"],
        "Mismatched static inputs",
    )
    files = {}
    data = dict(
        scans=scans(s["torsion"], files),
        static=electrostatic(s["static"], files),
        transfer=transfer(s, files),
        total=joint(s, files) if a.total else None,
        audit=s["audit"]["maxima"],
        periodic=s["periodic"]["cases"],
        liquid=None,
        diagnose=diagnostics.diagnostics(s, files) if a.diagnose else None,
        inversion=inversion.collect(s, files) if use_inversion else None,
        branches=isolation.collect(s, files) if a.branches else None,
        near=nearfield.matrix(s, files) if a.near else None,
        triples=nearfield.scores(s, files) if a.triples else None,
        pins=pins,
    )
    if a.water:
        w = s["water"]
        require(
            s["terms"]["parent"] == pins["water"] and len(w["trials"]) == 6, "Missing water matches"
        )
        data["liquid"] = dict(
            summary={k: r["all"] for k, r in w["summary"].items()},
            sd=w["seed_sd"],
            terms=s["terms"]["results"],
            worst=s["terms"]["worst"],
        )
        cols = (
            "temperature_K",
            "pressure_atm",
            "potential_kcal_mol",
            "hvap_kcal_mol",
            "peak_A",
            "height",
            "neighbors_3_3",
            "Smin",
            "oxygen_msd_4ps_A2",
        )
        files["water"] = [
            ["arm_seed", *cols],
            *([m, *(v["all"][k] for k in cols)] for m, v in w["individual"].items()),
        ]
    a.out.mkdir(parents=True)
    template = (BASE / "viewer.html").read_text()
    script = (
        (BASE / "viewer.js")
        .read_text()
        .replace("/* @DIAGNOSTICS@ */", (BASE / "diagnostics.js").read_text())
        .replace("/* @ISOLATION@ */", (BASE / "isolation.js").read_text())
        .replace("/* @INVERSION@ */", (BASE / "inversion.js").read_text())
    )
    require(template.count("@DATA@") == template.count("@SCRIPT@") == 1, "Ambiguous template")
    page = template.replace("@DATA@", encoded(data).replace("<", "\\u003c")).replace(
        "@SCRIPT@", script
    )
    (a.out / "index.html").write_text(page)
    (a.out / "metrics.json").write_text(encoded(data) + "\n")
    (a.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    tables(a.out, files)
    if 123 in roots:
        plan, separator, _ = (BASE.parent / "ROADMAP.md").read_text().partition("## 相关记录")
        require(separator, "Missing roadmap source boundary")
        (a.out / "ROADMAP.md").write_text(
            plan + "## 离线查看\n\n[架构验收](index.html#verdict)"
            " · [穿面响应](index.html#inversion)"
            " · [水盒压力](index.html#pressure)\n"
        )
    if a.roadmap:
        require(
            123 in roots
            and checksum(a.roadmap)
            == "25e4cc85dcfdaabdc4a94d4533e18e49453ad814902ada3f70c58a3baf4096db",
            "Unverified roadmap PDF",
        )
        (a.out / "general-ff-roadmap.pdf").write_bytes(a.roadmap.read_bytes())
    sums = {f.name: checksum(f) for f in sorted(a.out.iterdir())}
    (a.out / "SHA256SUMS").write_text("".join(f"{v}  {n}\n" for n, v in sums.items()))
    with zipfile.ZipFile(a.out.with_suffix(".zip"), "x") as z:
        for k in (*sums, "SHA256SUMS"):
            z.writestr(
                zipfile.ZipInfo(k, date_time=(2026, 12, 15, 0, 0, 0)),
                (a.out / k).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    print(sums["index.html"], checksum(a.out.with_suffix(".zip")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--total", nargs=3)
    p.add_argument("--fields", nargs=2)
    p.add_argument("--water", nargs=2)
    p.add_argument("--roadmap", type=Path, help="Include the verified one-page PDF with study 123")
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--independent")
    p.add_argument("--branches")
    p.add_argument("--near", nargs=len(nearfield.FILES))
    p.add_argument("--triples", nargs=len(nearfield.SCORES))
    pack(p.parse_args())
