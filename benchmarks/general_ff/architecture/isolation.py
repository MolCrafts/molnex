"""Publish aggregate-only paired diagnostics for work on switches and the source field."""

from __future__ import annotations

INPUTS = {
    "moments108": (
        108,
        "records/evaluation.json",
        "6848e114f8736d26520aa6069743cb5432dd769a81406a504d9e80dcf24ac35c",
    ),
    "regularized109": (
        109,
        "records/stability.json",
        "392900ee568c711c7861be2cb892148551f2d3026fe574d436af6e2ed27a34ba",
    ),
    "fields110": (
        110,
        "records/evaluation.json",
        "70a1bd20437b94208cd894dd0e026b1395ccb05882068d667d017ca4b90b7bcc",
    ),
    "isolated111": (
        111,
        "records/sources.json",
        "faf79792e01ebc41b009a8410eb79028227382865ea6ce1b653fe46e286632ee",
    ),
    "twoBody111": (
        111,
        "records/evaluation.json",
        "8f6d2ce68c42e438b990e5eb126caac05aeebc26277ddb34b59f24625c3d0a3c",
    ),
    "directions112": (
        112,
        "records/results.json",
        "48a453c84f3c79ecac3af45345e3ab3df0c0b80b88a64ceff9e5fa5ac1a18f59",
    ),
    "operator113": (
        113,
        "records/lock.json",
        "8c52dfa5a4f8e5bac633fb446f5a5ee54384c0e4bed08a4ed09aad8b517b1fbc",
    ),
    "evaluation113": (
        113,
        "records/evaluation.json",
        "71b73f06543767563c4b8a0a3ddab2a9f9138caba59e8df7262d5bf1fe9cc598",
    ),
    "engine113": (
        113,
        "records/native.json",
        "cb043b9efde54b3036d6a942454a32a8494724db697f8edecbe12efbeae26a70",
    ),
    "wall113": (
        113,
        "records/wall.json",
        "540d4c3f5ed047cb5b393e64e48935dcf5b8f2bb02663ada92f8ca38bae5be2c",
    ),
    "release114": (
        114,
        "records/release.json",
        "38c270a525e60555f3cabf01091bae36f09c55a3f97e6b958b7823664232d217",
    ),
    "sign114": (
        114,
        "records/directions.json",
        "8ea2caedf92249b69663a49dc9b15a32dea0c0d8f5e7dc580710e426a1f1eb60",
    ),
    "isolated114": (
        114,
        "records/all.json",
        "8a9d4448f128d570bd533d1358ef7be7c21ca3d8dad16b4cf7a95ed71b81ded7",
    ),
    "mapped114": (
        114,
        "records/geometry.json",
        "633487c12b367b4691a23bb3303349e2bcaf1da0fcce00a8af3cc9369fc02eaa",
    ),
    "guards114": (
        114,
        "records/rejection.json",
        "1f63cf9fe60a64661dd3a02fa804d0f407c381a632da8489c9d92b8a08f1c1b8",
    ),
    "bound114": (
        114,
        "records/bound_decks.json",
        "9782aeebeef9397bf056e40b41f04b24cc5a0878d954ca7a8fbb41b440ef26af",
    ),
    "registered114": (
        114,
        "records/registered.json",
        "6e779cdaa6c46e546d4a819b099d7b39573d89d81926a76d62a9b6173df0e2cf",
    ),
    "addon114": (
        114,
        "records/distribution.json",
        "cd03a7629232e54efedbf7490d808362556920e67462552b314a67340d3a4ce0",
    ),
    "axes115": (
        115,
        "records/kernel.json",
        "2876f1e0b16b2f0e2be30d5b117bc9286d7cf361e38c6b9d325159d396230740",
    ),
    "forces115": (
        115,
        "records/compare.json",
        "9b19148425495969d7ab80f7a061bd527448e6a94382376a31c26d4d83035b79",
    ),
    "work115": (
        115,
        "records/work.json",
        "eea2e4e9a12e53a950cdfeaed84141f45c81a6f5eb0a8a0be1e603661b41d1b6",
    ),
    "rules115": (
        115,
        "records/rules.json",
        "123916148a73ae7e7be4a377eb1fe089051f2e0cc2951bec11da382cbc3dcf0a",
    ),
    "reader115": (
        115,
        "records/engine.json",
        "ec5cdf3110c18d4f3db20b73af8738b7485acd6c7b8a84fa7263136daf57cb86",
    ),
    "replay115": (
        115,
        "records/parity.json",
        "8936ffe1f0fed4405c3e61766a45d8fabd6c3a1ae16e2783fbd60d1aa61df1f3",
    ),
    "lock116": (
        116,
        "records/lock.json",
        "a78614839df625ea49a5ff28adaab316c851cdecf64e83d1109c2aa75aab5a95",
    ),
    "score116": (
        116,
        "records/score.json",
        "0820e90606feb8dc4cfd23fb88ece96ee67f0c8f2b56495ac52a7398d2c37bbe",
    ),
    "decks116": (
        116,
        "records/decks.json",
        "08d19ed538bc6153f0ac6252756af8b52f1bc08bab2b48ab38ec774e69747fea",
    ),
    "physical116": (
        116,
        "records/physical.json",
        "3f3ea4729ab8468e8165dac9dbd38670618adc5694fbb60bd4e146d33cb0e50c",
    ),
    "native116": (
        116,
        "records/native.json",
        "0947ffe1f1340e72e8963ebf3bbbad14b174e68b994947b50fc8da18db3b5424",
    ),
    "measureTrain116": (
        116,
        "records/measure1.json",
        "4c6182d671fe8fef9c10089dc1f7fa24b5f2435b4eff51e1fec9c607088b3fe0",
    ),
    "measureTest116": (
        116,
        "records/measure2.json",
        "398114fc574df5a016c9edeff12da56bb7804a864137ad0ba542df3a1a89e7cc",
    ),
}
LEVELS = ("all", "near", "middle", "far", "heavy", "hydrogen")
PARENT = dict(j="j72", s="s78", p="p78")


def check(ok):
    if not ok:
        raise ValueError("Inconsistent switch verification")


def add(sources, pin):
    check(len(pin) == 64)
    sources.update(INPUTS, engine114=(114, "records/native.json", pin))


def planar_readout(s, files):
    p = s["pins"]
    main, lock, probe = s["score116"], s["lock116"], s["physical116"]
    decks, engine = s["decks116"], s["native116"]
    tr, te = s["measureTrain116"], s["measureTest116"]
    check(
        main["lock"] == p["lock116"]
        and not lock["scored_held"]
        and not main["production"]
        and probe["score"] == decks["source"] == p["score116"]
        and probe["post_score"]
        and not probe["effective"]
        and engine["source"] == p["decks116"]
        and engine["steps"] == 0
        and engine["groups"] == len(decks["sets"]) == len(decks["cases"])
        and engine["cases"] == 3 * engine["groups"]
        and max(engine["maximum"].values()) < 1.0e-9
        and max(decks["maximum"].values()) < 1.0e-9
        and all(r["engine"] for r in decks["sets"])
        and not decks["unsupported"]
        and not decks["perturbed_rejected"]
    )
    summaries = {}
    gap = [
        [
            "family",
            "eligible_scaffolds",
            "hydrogen_pairs",
            "base_half_gap_mae_e",
            "Q_half_gap_mae_e",
            "delta_low",
            "delta_high",
            "strong",
            "correct",
            "same_sign_Q_E",
        ]
    ]
    atom = [["family", "readout", *probe["columns"]]]
    eff = [["family", "readout", "esp16", "dipole_D", "esp20"]]
    for key, g in main["metrics"].items():
        q = g["charges"]
        e = g["point"]
        d = probe["by_family"][key]
        train = lock["records"][key]["n"]
        decision = main["decisions"][key]
        check(
            train == tr["groups"][key]
            and d["n"] == g["groups"] == te["groups"][key]
            and decision["signal"]
            and not decision["effective"]
            and not g["replace"]
        )
        interval = q["paired"]
        gap.append(
            [
                key,
                g["groups"],
                g["centers"],
                *q["scaffold"][:2],
                interval["low"],
                interval["high"],
                q["above"],
                q["correct"],
                q["q_vs_e_sign"],
            ]
        )
        for k, row in zip(probe["methods"], d["mean"], strict=True):
            atom.append([key, k, *row])
        for k, v in e.items():
            eff.append([key, k, *v["mean"]])
        summaries[key] = dict(
            train=train,
            groups=g["groups"],
            sites=g["centers"],
            gap=q["scaffold"][:2],
            ci=interval,
            strong=q["above"],
            right=q["correct"],
            same=q["q_vs_e_sign"],
            atom=[a[0] for a in d["mean"]],
            point=[e[k]["mean"] for k in ("R1", "E")],
        )
    check(sum(r["groups"] for r in summaries.values()) == decks["graphs"])
    files["planar-contrast"] = gap
    files["planar-physical"] = atom
    files["planar-effective"] = eff
    return dict(
        families=summaries,
        sets=engine["groups"],
        cases=engine["cases"],
        graphs=decks["graphs"],
        force=engine["maximum"]["force"],
        declined=sum(te["rejected"].values()),
    )


def graph_readback(s, files):
    ref, cases = s["forces115"], s["reader115"]
    guards, geometry, source = s["guards114"], s["mapped114"], s["registered114"]
    work, rules, kernel = s["work115"], s["rules115"], s["axes115"]
    p = s["pins"]
    check(
        ref["stock"] == p["engine114"]
        and ref["exact"] == p["reader115"]
        and ref["work"] == p["work115"]
        and ref["rules"] == p["rules115"]
        and ref["parity"] == p["replay115"]
        and s["replay115"]["source"] == p["reader115"]
        and cases["signature"]["kernel"] == p["axes115"]
        and source["errors"] == s["isolated114"]["errors"]
        and s["bound114"]["extension"] == source["extension"]
        and geometry["atlas"] == guards["template"]
        and geometry["templates"] == kernel["graphs"] == 511
        and guards["disabled_reads"] == 0
        and len(guards["rejected"]) == 50
        and s["addon114"]["graph"]["compare"] == p["forces115"]
        and s["addon114"]["observable"]["bound_decks"] == p["bound114"]
        and ref["passed"] == len(cases["records"]) == 116
    )
    for key, row in s["engine114"]["records"].items():
        check(
            row["inference"]
            == s["bound114"]["records"][key]["info"]
            == cases["records"][key]["source"]
            and row["engine"]["dump"] == s["replay115"]["records"][key]["engine"]["dump"]
        )
    targets = {}
    columns = ["n", "corrected", "before", "after", "worst", "energy_delta", "force_delta"]
    files["graph-frame-replay"] = [["mode", *columns]]
    for mode, stats in ref["summary"].items():
        control = s["engine114"]["modes"][mode]
        check(
            control["count"] == stats["n"]
            and control["rigid"] == stats["corrected"]
            and cases["summary"][mode]["worst"]["force"] == stats["worst"] < 1.0e-4
        )
        targets[mode] = {k: stats[k] for k in columns}
        files["graph-frame-replay"].append([mode, *targets[mode].values()])
    maxima = {
        k: max(work["maximum"][k], rules["maximum"][k])
        for k in ("force", "energy", "fd_atom", "fd_strain", "virial")
    }
    check(max(maxima.values()) < 1.0e-4 and work["frames"] + rules["frames"] == ref["frames"])
    return dict(
        cases=targets,
        frames=ref["frames"],
        worst=maxima,
        controls=ref["passed"],
        molecules=kernel["graphs"],
        special=len(kernel["actual"]),
        rejected=len(rules["rejected"]),
        failures=len(guards["rejected"]),
        orders=geometry["swaps_rejected"],
        legal=geometry["rotations"],
    )


def collect(s, files):
    observed = s["evaluation113"]
    selected = s["release114"]
    current = s["engine114"]
    tech = s["isolated114"]
    native = s["engine113"]
    mask = s["operator113"]["selection"]
    check(
        not observed["deploy"]
        and not selected["production"]
        and selected["subsets"] == 255
        and observed["pin"]
        == selected["previous"]
        == native["pin"]
        == s["pins"]["operator113"]
        == s["wall113"]["pin"]
        and s["sign114"]["evaluation"] == s["pins"]["evaluation113"]
        and mask["used_frames"] == 7245
        and not current["per_frame"]
        and tech["rows"] == 2112
        and tech["maximum"] < 1.0e-8
    )
    modes = current["modes"]
    check(set(modes) == set("JSP") and native["frames"] == 144)
    result = {}
    rows = [
        [
            "cohort",
            "level",
            "mode",
            "variant",
            "pairs",
            "energy_mae",
            "force_norm_mean",
            "energy_tail5",
            "force_tail5",
            "energy_max",
            "force_max",
        ]
    ]
    wrong = [["cohort", "level", "variant", "axis", "baseline_wrong", "wrong", "new", "resolved"]]
    source = [
        ["cohort", "name", "field_1.30", "near_energy", "near_force", "far_energy", "far_force"]
    ]
    for phase, n in (("dev", 320), ("confirm", 384)):
        prior = s["moments108"]["molecular"][phase]
        bounded = s["regularized109"]["summary"][phase]
        density = s["fields110"]["source"][phase]
        pair = s["twoBody111"]["summary"][phase]
        labels = s["isolated111"]["summary"][phase]
        field = {}
        for key in ("parent", "F", "JF", "T"):
            estimate = density["methods"]["teacher" if key == "T" else key]["middle_e"]["mean"]
            check(abs(estimate - labels["methods"]["k_" + key][5]) < 1.0e-7)
            method = pair["metrics"]["k_" + key + "_J"]["qm"]
            field[key] = [estimate, *method["near"]["mae"], *method["far"]["mae"]]
            source.append([phase, key, *field[key]])
        stable = {
            k: [bounded[u][k]["maximum"] for u in ("previous", "bounded")]
            for k in ("spread", "geometry_large")
        }
        eff = [density["observability"][p]["effective"]["median"] for p in ("M", "VE")]
        contact = s["directions112"]["splits"][phase]["results"]["near"]["methods"]["j72"]
        stats = observed["splits"][phase]
        signs = s["sign114"]["splits"][phase]
        levels = {}
        flips = {}
        for level in LEVELS:
            g = stats["groups"][level]
            mode = {}
            check(0 < g["pairs"] <= n and g["frames"] == g["pairs"] * (3 if level == "all" else 1))
            for k, ref in PARENT.items():
                order = [ref, k + "_absolute", k + "_contact"]
                if k != "j":
                    order += [k + "_move_contact"]
                detail = []
                for name in order:
                    summary = g["metrics"][name]
                    data = [*summary["mae"], *summary["tail5"], *summary["maximum"]]
                    detail.append(data)
                    rows.append([phase, level, k, name, g["pairs"], *data])
                mode[k] = dict(reports=detail, test=g["paired"][k + "_contact-" + ref])
            levels[level] = dict(pairs=g["pairs"], frames=g["frames"], modes=mode)
            if level not in signs:
                continue
            flips[level] = {}
            for name, book in signs[level]["direction"].items():
                changed = {}
                for key, row in book.items():
                    item = [row["baseline"], row["wrong"], len(row["new"]), len(row["resolved"])]
                    check(item[0] + item[2] - item[3] == item[1])
                    changed[key] = item
                    wrong.append([phase, level, name, key, *item])
                flips[level][name] = changed
        check(
            abs(field["parent"][2] - contact["force"]) < 1.0e-10
            # 112 decomposes the stored 111 predictions. The 113 table is an independent export.
            and abs(levels["near"]["modes"]["j"]["reports"][0][1] - field["parent"][2]) < 1.0e-7
            and levels["heavy"]["pairs"] + levels["hydrogen"]["pairs"] == n
        )
        result[phase] = dict(
            stability=stable,
            ill=prior["ill_conditioned"],
            count=prior["graphs"],
            effective=eff,
            field=field,
            direction=contact["component"],
            exams=levels,
            flips=flips,
        )
    files["contact-equivalence"] = rows
    files["direction-reversals"] = wrong
    files["isolated-fields"] = source
    return dict(
        splits=result,
        graph=graph_readback(s, files),
        roles=planar_readout(s, files),
        weights=mask["used_graphs"],
        fit=mask["used_frames"],
        subsets=selected["subsets"],
        coverage=tech["sets"],
        maximum=tech["maximum"],
        modes=modes,
        prior=native["frames"],
        perFrame=current["per_frame"],
    )
