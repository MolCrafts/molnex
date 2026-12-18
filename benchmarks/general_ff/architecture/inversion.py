"""Public summary of graph-preserving inversions. No private graphs or weights in output."""

from __future__ import annotations

PAIRED = {
    "pose123": (
        123,
        "records/results.json",
        "e95a20ccf550ac147ca2a91d3939b974b83b557ea63dd0a5cb8a119eb725b146",
    )
}

INPUTS = {
    "nhRepeat118": (
        118,
        "records/repeat.json",
        "1396b5df068eee2761e04e13000e7304917beedf4e364cf2bde451a3839a5158",
    ),
    "threeCoverage": (
        122,
        "records/coverage.json",
        "5fa6d6dd84ba4771a6242f7f7a2e80cd68168931d77a98974a17a49202bf876e",
    ),
    "threeImpact": (
        122,
        "records/impact.json",
        "588d2d09371789c8952c03edaabdaf6652ce12faa7e88112a2ce87adaf9dbf05",
    ),
    "nhFit117": (
        117,
        "records/lock.json",
        "6ba725bf322b07c1358c2cd60a4298aaa8118c9a94da2067d231df8dd9107361",
    ),
    "nhHold117": (
        117,
        "records/results.json",
        "66e9133e59739dbbb032ae86c09e42a0f4e3b1c6f702a3318bf276efa87f9f44",
    ),
    "nhBase118": (
        118,
        "records/lock.json",
        "96d2e7e7cc4b6ef761205b858d19dba9536424d5a81db570cc4a97af65d02025",
    ),
    "nhQM118": (
        118,
        "records/results.json",
        "47748ef0cc7d2173b436c6d7f1bad71c1616d0a867cb9bbf383222867e8c757a",
    ),
    "nhResp118": (
        118,
        "records/response.json",
        "473cf26420841f5808043308f887c8b951d57d53df22ce9beda810249e741ca0",
    ),
    "nhWork119": (
        119,
        "records/work.json",
        "b21107e7d2abd2ef3a1eef0e9c11b0e70d12f0b0f31826d77fd61de9394d4f6f",
    ),
    "nhBundle120": (
        120,
        "records/validation.json",
        "1b4b0297a4a38c9cc0d5df5317e7be9db8458c94cb733b1b6b8c0c78061a7396",
    ),
    "nhScreen121": (
        121,
        "records/scan.json",
        "01450e0fe906200e1bb029a3c9d028fd8b8b4e8dc247452c8e32337cf7da5a85",
    ),
    "nhControl121": (
        121,
        "records/sensitivity.json",
        "e369e9a6c1a38be3e505fc90a275c2b02f357bc4ecc8bfe61e3354e160297dc1",
    ),
    "threeScan122": (
        122,
        "records/results.json",
        "097c6787dc0a595b4f803eef566f97b7d97878f36d03dd2812760bdbdf2421b3",
    ),
    "threeControl122": (
        122,
        "records/attainable.json",
        "86bef18caa192dfdbfa9850b0b425bbacfc849272bbe6bf6f7f1cb4de211f70c",
    ),
    "threeNative122": (
        122,
        "records/work.json",
        "7126cc7f24100d383e8ce3ede8620c8eaadc6f10c0547282394a41e44fb7d497",
    ),
    "threeFresh122": (
        122,
        "records/regression.json",
        "70c74816a29e31c0ac242c17633bbef96858ba52875b92b944280603d75159be",
    ),
    "threeBundle122": (
        122,
        "records/validation.json",
        "42d009cebcb768ef456e8acfc5d176e40e88c19f9e3ef1eb309307e659451a97",
    ),
    "threeReplay122": (
        122,
        "records/final.json",
        "71166ba059a9641c82265e4527e392aef8f8d99d4d868f399e434cbea4c81f53",
    ),
}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def collect(s, files):
    pins = s["pins"]
    fit, held, base, evaluation, parts = (
        s[k] for k in ("nhFit117", "nhHold117", "nhBase118", "nhQM118", "nhResp118")
    )
    scan, control, work, fresh, package, replay = (
        s[k]
        for k in (
            "threeScan122",
            "threeControl122",
            "threeNative122",
            "threeFresh122",
            "threeBundle122",
            "threeReplay122",
        )
    )
    require(
        fit["chosen"] == held["selected"] == "C"
        and held["lock"] == pins["nhFit117"]
        and base["study"] == pins["nhHold117"]
        and evaluation["lock"] == pins["nhBase118"]
        and len(evaluation["labels"]) == base["cases"] == 134
        and parts["source"] == pins["nhQM118"]
        and parts["post_hoc"]
        and not parts["trained"]
        and not evaluation["production"]
        and s["nhControl121"]["source"] == pins["nhScreen121"]
        and s["nhScreen121"]["direct"]["n"] == 134
        and not s["nhControl121"]["decision_changes"],
        "NH2 model, geometry or prediction mismatch",
    )
    require(
        scan["synthetic"]
        and not scan["trained"]
        and not control["training"]
        and scan["order"] == ["R1", "C2", "PBE0"]
        and control["baseline"] == pins["threeScan122"]
        and fresh["source"] == package["proofs"]["work"] == pins["threeNative122"]
        and package["proofs"]["attain"] == pins["threeControl122"]
        and package["proofs"]["strict"] == control["parent"]
        and package["proofs"]["regression"] == pins["threeFresh122"]
        and package["parent"] == s["nhBundle120"]
        and replay["source"] == package["proofs"]["cli"]
        and package["example_energies_kcal_mol"]
        == {k: v["energy"] for k, v in replay["records"].items()}
        and not package["deployed"]
        and package["network_calls_per_step"] == 0,
        "Inconsistent release or control convention",
    )
    files["nh2_response"] = rows = [
        [
            "geometry",
            "family",
            "graphs",
            "eligible",
            "passes_group",
            "metric",
            "R1_mean",
            "NH2_mean",
            "change",
            "CI025",
            "CI975",
            "improved",
            "worsened",
            "ties",
            "pooled_R1_P95",
            "pooled_NH2_P95",
        ]
    ]
    for key in ["original", "reversal"]:
        for group, item in evaluation[key].items():
            for kind, d in item["metrics"].items():
                rows.append(
                    [
                        key,
                        group,
                        item["n"],
                        item["eligible"],
                        item["passed"],
                        kind,
                        *d["mean"],
                        d["delta"],
                        *d["interval"],
                        d["improved"],
                        d["worsened"],
                        d["ties"],
                        *d["pooled_p95"],
                    ]
                )
    require(
        len(rows) == 21
        and parts["summary"]["all"]["n"] == evaluation["reversal"]["macro"]["n"] == 36,
        "Missing response",
    )
    files["inversion_dipoles"] = curves = [
        [
            "probe",
            "dimensionless_height",
            "R1_z_D",
            "C2_z_D",
            "PBE0_DF_z_D",
            "PBE0_strict_z_D",
            "R1_vector_error_D",
            "R1_esp16",
            "R1_esp20",
            "C2_vector_error_D",
            "C2_esp16",
            "C2_esp20",
        ]
    ]
    files["inversion_bounds"] = limits = [
        [
            "probe",
            "K_D",
            "B_D",
            "fixed_K_bound_D",
            "h1",
            "h2",
            "free_K_bound_D",
            "h1_joint",
            "h2_joint",
            "h3_joint",
        ]
    ]
    panels = {}
    for name, d in scan["summary"].items():
        ctr = control["controls"][name]
        bound = ctr["bound"]
        strict = {r[0]: r[4] for r in ctr["positive"]}
        series = []
        for p in d["points"]:
            h = p["height"]
            row = [h, *(v[2] for v in p["dipole_D"]), strict.get(h)]
            curves.append([name, *row, *p["errors"][0], *p["errors"][1]])
            series.append(row)
        limits.append(
            [
                name,
                ctr["K_D"],
                ctr["B_D"],
                bound["fixed"]["worst_at_least_D"],
                *bound["fixed"]["heights"],
                bound["joint"]["worst_at_least_D"],
                *bound["joint"]["heights"],
            ]
        )
        panels[name] = dict(
            series=series,
            jump=d["two_sided_delta_D"],
            mean=d["mean"],
            k=ctr["K_D"],
            b=ctr["B_D"],
            fixed=bound["fixed"],
            joint=bound["joint"],
            disagree=ctr["reversal_heights"],
        )
    require(
        len(curves) == 53 and len(limits) == 5 and sum(r[5] is not None for r in curves[1:]) == 28,
        "Missing symmetry probes",
    )
    require(
        work["frames"] == sum(d["n"] for d in fresh["results"].values()) == 5166,
        "Incomplete native audit",
    )
    native = dict(
        frames=work["frames"],
        maxima=work["maximum"],
        builds=len(fresh["results"]),
        prior=len(fresh["old"]),
        ordinary=fresh["ordinary"],
        graph=fresh["graph"],
        rejected=len(fresh["rejected"]),
        reproduced=package["unchanged_exports"],
        energy=package["example_energies_kcal_mol"],
        nh2=s["nhWork119"]["maximum"],
        archive="c48f7cfe91fe3cee17b4e60dabbc3a32a536e949dca2cce0fb6f3a76790a2599",
    )
    training = dict(
        train=fit["graphs"],
        test=held["graphs"],
        parameters=len(fit["weights"]["C"]),
        local=sum(int(d["all"]["signal"]) for d in held["results"].values()),
        transfer=sum(int(d["all"]["transfer"]) for d in held["results"].values()),
        flags=s["nhScreen121"]["direct"]["flagged"],
        slice_error=base["slice_error"],
    )
    repeat = s["nhRepeat118"]
    require(
        repeat["source"] == pins["nhQM118"]
        and repeat["plan"] == parts["plan"]
        and parts["exception"]["category"] == repeat["repeat"]["category"] == "wrong"
        and set(repeat["change_in_qm_D"]) == {"original", "inverted"}
        and evaluation["models"] == ["R1", "R1+C"],
        "Unmatched NH2 repeat",
    )
    files["nh2_strict"] = [
        ["model", "original_signed_D", "strict_signed_D", "strict_vector_error_D"],
        *[
            [
                model,
                parts["exception"]["signed_D"][i],
                repeat["repeat"]["signed_D"][i],
                repeat["vector_error_D"][i],
            ]
            for i, model in enumerate(evaluation["models"])
        ],
    ]
    scope = s["threeCoverage"]
    impact = s["threeImpact"]
    require(
        impact["source"] == pins["threeCoverage"]
        and impact["model"] == base["model"]
        and not impact["trained"]
        and scope["train"]["THREE"]["graphs"] == impact["summaries"]["train"]["graph_D"]["n"],
        "Cohort or training model changed",
    )
    cohorts = {
        k: dict(n=scope[k]["rows"], **scope[k]["THREE"])
        for k in ("train", "monitor", "independent", "alternate")
    }
    files["inversion_coverage"] = [
        [
            "cohort",
            "graphs",
            "graphs_with_THREE",
            "THREE_sites",
            "abs_h_le_0025",
            "inactive",
            "degenerate",
        ],
        *[
            [k, r["n"], r["graphs"], r["sites"], r["near"], r["singular"], r["degenerate"]]
            for k, r in cohorts.items()
        ],
    ]
    files["inversion_motifs"] = [
        ["cohort", "center_Z", "neighbor_Z", "sites", "net_neutral_sites"],
        *[
            [k, *pair.split("-"), n, r["neutral_pairs"].get(pair, 0)]
            for k, r in cohorts.items()
            for pair, n in r["pairs"].items()
        ],
    ]
    files["inversion_replay"] = [
        [
            "cohort",
            "metric",
            "n",
            "R1_mean",
            "C2_mean",
            "R1_P95",
            "C2_P95",
            "improved",
            "worsened",
            "max_increase",
        ],
        *[
            [k, m, v["n"], *v["mean"], *v["p95"], v["better"], v["worse"], v["worst_delta"]]
            for k, g in impact["summaries"].items()
            for m, v in g.items()
        ],
    ]
    return dict(
        scope=cohorts,
        impact=impact["summaries"]["train"]["graph_D"],
        paired=paired(s, files) if "pose123" in s else None,
        strict_pair=dict(signed=repeat["repeat"]["signed_D"], difference=repeat["change_in_qm_D"]),
        training=training,
        native=native,
        panels=panels,
        nh2={k: evaluation[k] for k in ("original", "reversal", "seed", "resamples", "supported")},
        signed=parts["summary"]["all"],
    )


def paired(s, files):
    d = s["pose123"]
    require(
        d["coverage"] == s["pins"]["threeCoverage"]
        and not d["production"]
        and d["post_hoc"]
        and d["stats"]["heavy"]["pooled"]["n"] == s["threeCoverage"]["alternate"]["rows"] == 288
        and d["original_max_gap_D"] < 1e-8,
        "Incomplete paired review",
    )
    fields = (
        "first_D",
        "second_D",
        "shared_rms_D",
        "response_D",
        "response_rms_D",
        "two_rms_D",
        "floor_D",
        "fraction",
        "predicted_change_D",
        "second_worse",
    )
    files["conformation_response"] = rows = [
        [
            "alignment",
            "group",
            "n",
            "model",
            *fields,
            "fraction_CI025",
            "fraction_CI975",
            "reference_change_D",
        ]
    ]
    files["conformation_contrasts"] = diff = [
        [
            "alignment",
            "group",
            "n",
            "contrast",
            "quantity",
            "mean_D",
            "CI025",
            "CI975",
            "improved",
            "worsened",
        ]
    ]
    for mode, sets in d["stats"].items():
        for label, g in sets.items():
            for name, r in g["methods"].items():
                rows.append(
                    [mode, label, g["n"], name, *(r[k] for k in fields), *r["ci"], g["reference_D"]]
                )
            for name, test in g["difference"].items():
                for metric, result in test.items():
                    diff.append(
                        [
                            mode,
                            label,
                            g["n"],
                            name,
                            metric,
                            result["mean"],
                            *result["ci"],
                            result["improved"],
                            result["worsened"],
                        ]
                    )
    require(len(rows) == 61 and len(diff) == 101, "Incomplete contrast table")
    return {
        k: d[k]
        for k in (
            "stats",
            "models",
            "seed",
            "resamples",
            "nh2",
            "sites_changed",
            "geometry_flags",
            "original_max_gap_D",
        )
    }
