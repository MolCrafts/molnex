"""Validate both directory builds against fresh MolPy and LAMMPS receipts.

Record an index after running the checks. Supply that index digest to publish.
A second independent run can then compare the numerical receipts with the first
while keeping the published manifests outside their own input digests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acceptance import molpy_release as build
from acceptance.molpy_release import BINARY, CLASSICAL, COMPACT, PROGRAM, RUNTIME, check_payload
from acceptance.release import ENGINE, sync
from compact_delivery.release import encode
from field_response.common import digest, read, require, save

TESTS = build.BENCH.parents[1] / "interface/tests/general_ff"
DEMO = "effective-0-off"
LOCK = "eebd5fb7b1aad24e9f144a732cc36c93f1727f28f4e8498819a84ea1a95561cb"
ENGINES = {
    "stock": "404aa95a56f27f2a9a862a7ba17cf555828dc0b35d2525eb11f24b0d2bc742ca",
    "extended": "d4fbcb68786df88ce67614cc9aa769381316d7a5f04532ecc8d898dc59f82e67",
}
CHECKS = {
    "native": ("native/summary.json", TESTS / "native_recovered.py"),
    "compact": ("compact/proof.json", build.BENCH / "effective_point/isolated.py"),
    "compatibility": (
        "compact/compatibility/proof.json",
        build.BENCH / "compact_delivery/isolation.py",
    ),
    "basic": ("basic.json", TESTS / "native_classical_delivery.py"),
    "recheck": ("recheck.json", TESTS / "native_classical_delivery.py"),
    "bonded": ("bonded_profiles.json", TESTS / "native_bonded_profiles.py"),
    "moments": ("moment_tables.json", TESTS / "native_moment_tables.py"),
    "separated": ("separated.json", TESTS / "native_separated.py"),
    "iso_moments": ("moments.json", TESTS / "isolated_moment_tables.py"),
    "iso_separated": ("iso_separated.json", TESTS / "isolated_separated.py"),
    "balanced": ("156/records/isolated.json", TESTS / "isolated_balanced.py"),
}
REPORTS = {
    COMPACT: {"validation.json", "validation-physical.json"},
    CLASSICAL: {"validation.json"},
}


def inputs(root, receipts):
    """Bind the actual files, isolated harnesses and every tested receipt."""
    payloads = {key: check_payload(root / key) for key in (*PROGRAM, RUNTIME)}
    index = {
        "checks": {k: digest(receipts / path) for k, (path, _) in CHECKS.items()},
        "files": {k: digest(root / k / "SHA256SUMS") for k in payloads},
        "manifests": {k: digest(root / k / "manifest.json") for k in payloads},
        "program": digest(__file__),
        "builder": digest(build.__file__),
        "roster": build.ROSTER,
    }
    proofs = {}
    for k, (path, program) in CHECKS.items():
        result = read(receipts / path, index["checks"][k])
        require(result["program"] == digest(program), f"Wrong checker for {k}")
        proofs[k] = result
    roster = read(build.HERE / "molpy_files.json", build.ROSTER)
    for name in PROGRAM:
        expected = build.sources(
            name, roster[name], root, root / CLASSICAL / "models/separated.json"
        )
        require(
            all(payloads[name].get(k) == build.sha(v) for k, v in expected.items()),
            f"Different compiler or input in {name}",
        )
        other = payloads[name].keys() - expected.keys() - REPORTS[name]
        require(
            not other or (name == COMPACT and all(k.startswith("examples/") for k in other)),
            "Unverified payload",
        )
    import molpy as mp

    live = Path(mp.__file__).resolve().parent.parent
    require(
        BINARY in payloads[RUNTIME]
        and all(digest(live / k) == stamp for k, stamp in payloads[RUNTIME].items()),
        "Validation needs the exact tested MolPy runtime",
    )
    return payloads, index, proofs


def compact_checks(payload, index, p):
    native, iso, physical = (p[k] for k in ("native", "compact", "compatibility"))
    require(
        native["original"] == index["manifests"][COMPACT]
        and native["engines"] == ENGINES
        and iso["entry"] == physical["entry"] == payload["compact_ff.py"]
        and iso["physical"] == index["checks"]["compatibility"],
        "Wrong compact inputs",
    )
    steps = iso["steps"]
    previous = physical["steps"]
    require(
        steps.keys() == previous.keys() == {"infer", "slice", "render"}
        and steps["infer"]["read"] == ["model/subset.pt"]
        and steps["infer"]["output"] == payload[f"examples/{DEMO}/table/parameters.json"]
        and not steps["render"]["read"]
        and {k: len(v["failures"]) for k, v in steps.items()}
        == {"infer": 2, "slice": 3, "render": 2}
        and {k: len(v["failures"]) for k, v in previous.items()}
        == {"infer": 2, "slice": 1, "render": 2},
        "Missing compact isolation checks",
    )
    examples = {
        k.split("/")[1]
        for k in payload
        if k.startswith("examples/") and k.endswith("/topology.json")
    }
    require(
        DEMO in examples
        and len(examples) == 12
        and all(s["results"].keys() == examples - {DEMO} for s in previous.values()),
        "Incomplete physical profiles",
    )
    cases = native["cases"]
    require(
        len(cases) == 20
        and sum(row["frames"] for row in cases.values()) == 4892
        and cases[DEMO + "-off"]["frames"] == 229,
        "Wrong number of native examples",
    )
    outputs = {f"examples/{DEMO}/off": json.loads(steps["render"]["output"])}
    for name, result in previous["infer"]["results"].items():
        require(result["read"] == ["subset.pt"], "Unexpected load in inference")
        outputs[f"examples/{name}/table"] = result["files"]
        for switch, record in previous["render"]["results"][name].items():
            require(not record["read"], "Render read the model")
            outputs[f"examples/{name}/{switch}"] = record["files"]
    for folder, files in outputs.items():
        require(
            files
            == {
                k.removeprefix(folder + "/"): v
                for k, v in payload.items()
                if k.startswith(folder + "/")
            }
            and files,
            "Different example " + folder,
        )
    require(
        cases.keys()
        == {
            k.removeprefix("examples/").replace("/", "-")
            for k in outputs
            if not k.endswith("/table")
        },
        "Changed deck roster",
    )
    return dict(
        isolation=index["checks"]["compact"],
        physical_isolation=index["checks"]["compatibility"],
        native_receipt=index["checks"]["native"],
        engine_binaries=ENGINES,
        lammps_source=ENGINE,
        units=native["units"],
        scope="Nonperiodic intermolecular permanent electrostatics only",
        tests=native["program"],
    )


def classical_checks(payload, index, p):
    base, mom, sep = (p[k] for k in ("bonded", "moments", "separated"))
    basic, im, isep, balanced = (
        p[k] for k in ("basic", "iso_moments", "iso_separated", "balanced")
    )
    files = index["files"][CLASSICAL]
    models = {k.removeprefix("models/"): v for k, v in payload.items() if k.startswith("models/")}
    code = {
        k.removeprefix("src/bonded_profiles/"): v
        for k, v in payload.items()
        if k.startswith("src/bonded_profiles/")
    }
    require(
        all(
            row["engine"] == ENGINES["stock"] for row in (base, mom, sep, basic, im, isep, balanced)
        )
        and basic["files"] == im["files"] == isep["files"] == balanced["delivery"] == files
        and p["recheck"] == basic
        and index["checks"]["basic"] == index["checks"]["recheck"] == im["baseline"] == im["legacy"]
        and basic["program"] == isep["harness"] == balanced["harness"],
        "Classical isolation and replay disagree",
    )
    require(
        base["compiler"] == mom["base"] == sep["base"] == code["tabulate.py"]
        and base["mixture"] == code["mixture.py"]
        and base["renderer"] == mom["renderer"] == sep["renderer"] == code["render.py"]
        and mom["native"] == sep["native"] == base["program"]
        and mom["compiler"] == sep["parent"] == code["moment_export.py"]
        and mom["feature"] == code["bond_moments.py"]
        and mom["projection"] == code["moment_projection.py"]
        and sep["compiler"] == code["separated_export.py"]
        and sep["projection"] == code["separated.py"]
        and sep["frames"] == mom["program"]
        and base["models"] == models["settings.json"]
        and mom["models"] == sep["models"] == models
        and isep["source"] == models["separated.json"],
        "Different classical programs or model weights",
    )
    require(
        len(base["inputs"]) == 18
        and base["inputs"] == mom["inputs"] == sep["inputs"]
        and len(base["results"]) == 3
        and len(mom["results"]) == 8
        and len(sep["results"]) == 4
        and im["results"].keys() == mom["results"].keys()
        and isep["results"].keys() == sep["results"].keys()
        and len(basic["readouts"]) == 7
        and basic["negative"] == im["negatives"] == isep["negatives"] == 4
        and basic["subtraction_cases"] == 4
        and basic["pair_energy_error"] < 1.0e-8
        and mom["negative_calibration"] == 7
        and sep["negative_calibration"] == 9
        and balanced["lock"] == LOCK
        and balanced["admitted"] is False
        and balanced["missing_model_rejected"] is True
        and balanced["results"].keys() == base["results"].keys(),
        "Incomplete classical coverage",
    )
    rows = [r for method in (base, mom, sep) for r in method["results"].values()]
    require(
        all(
            r["cases"] == 18
            and r["instances"] == 219
            and r["rejected"] >= 12
            and 0 <= r["max_E"] < 1.0e-7
            and 0 <= r["max_F"] < 1.0e-7
            and r["nve"].keys() == {"phenol", "nitrile", "mixture"}
            and all(
                run["steps"] == 512 and 0 <= run["relative_to_peak_ke"] < 0.005
                for run in r["nve"].values()
            )
            for r in rows
        ),
        "Changed classical engine coverage or accuracy",
    )
    return dict(
        network_calls_per_md_step=0,
        default=dict(readout="spice", projection="standard"),
        units=dict(energy="kcal/mol", force="kcal/(mol angstrom)"),
        engine=ENGINES["stock"],
        totals=dict(
            single_points=sum(r["cases"] for r in rows),
            nve=sum(len(r["nve"]) for r in rows),
            max_E=max(r["max_E"] for r in rows),
            max_F=max(r["max_F"] for r in rows),
        ),
        tests={
            k: p[k]
            for k in ("basic", "bonded", "moments", "separated", "iso_moments", "iso_separated")
        },
        research_only=dict(projections=["moments", "separated"], balanced=balanced),
    )


def reports(payload, index, p):
    common = dict(
        production=False,
        preprocessing="MolPy",
        abi=build.ABI,
        molpy_binary=payload[RUNTIME][BINARY],
        verified_staging=index,
    )
    about = dict(**common, name=COMPACT, **compact_checks(payload[COMPACT], index, p))
    classical = dict(**common, name=CLASSICAL, **classical_checks(payload[CLASSICAL], index, p))
    cases = dict(p["native"]["cases"])
    point = cases.pop(DEMO + "-off")
    core = dict(
        **about,
        profile=DEMO,
        total_decks=20,
        total_frames=4892,
        checks=p["compact"]["steps"],
        native=point,
        physical="validation-physical.json",
    )
    other = dict(**about, checks=p["compatibility"]["steps"], native=cases)
    return {
        COMPACT: {"validation.json": core, "validation-physical.json": other},
        CLASSICAL: {"validation.json": classical},
    }


def register(root, receipts):
    payload, index, proof = inputs(root, receipts)
    reports(payload, index, proof)
    print(save(receipts / "index.json", index))


def verified(root, receipts, token):
    index = read(receipts / "index.json", token)
    payload, current, proof = inputs(root, receipts)
    require(index == current, "Checks or inputs changed after registration")
    return payload, reports(payload, index, proof)


def publish(root, receipts, token, out):
    """Keep the exact checked inputs. Add only the new validation records."""
    payload, results = verified(root, receipts, token)
    require(
        not any((out / k).exists() or (out / k).is_symlink() for k in payload),
        "Use a new output directory",
    )
    require(
        all(not REPORTS[k].intersection(payload[k]) for k in PROGRAM),
        "Use the pre-validation staging tree",
    )
    out.mkdir(parents=True, exist_ok=True)
    build.runtime(root / RUNTIME, out / RUNTIME, verified=payload[RUNTIME])
    require(check_payload(out / RUNTIME) == payload[RUNTIME], "Different runtime after delivery")
    for name in PROGRAM:
        files = {k: build.read_verified(root / name / k, v) for k, v in payload[name].items()}
        files.update({k: encode(v) for k, v in results[name].items()})
        sync(files, name, out)
        check_payload(out / name)


def compare(root, receipts, token, final, after):
    """Check the finished directories and all numerical results a second time."""
    initial, expected = verified(root, receipts, token)
    payload, index, proof = inputs(final, after)
    reports(payload, index, proof)
    for name, stamps in initial.items():
        changes = {k: build.sha(encode(v)) for k, v in expected.get(name, {}).items()}
        require(payload[name] == {**stamps, **changes}, f"Unverified difference in {name}")
    # The added validation files change the parent digests and CLI file counts.
    # Derive the expected bindings here. Compare all remaining fields exactly.
    manifest = (
        f"Verified {len(payload[CLASSICAL])} classical files "
        f"and {len(payload[COMPACT])} compact files"
    )
    updated = {
        "native": dict(original=index["manifests"][COMPACT]),
        "iso_moments": dict(
            files=index["files"][CLASSICAL],
            legacy=index["checks"]["recheck"],
            baseline=index["checks"]["basic"],
        ),
        "balanced": dict(delivery=index["files"][CLASSICAL], manifest=manifest),
    }
    for key in ("basic", "recheck", "iso_separated"):
        updated[key] = dict(files=index["files"][CLASSICAL], manifest=manifest)
    old = read(receipts / "index.json", token)
    for key, (path, _) in CHECKS.items():
        previous = read(receipts / path, old["checks"][key])
        require(proof[key] == {**previous, **updated.get(key, {})}, "Replay differs for " + key)
    print(
        save(
            after / "comparison.json",
            dict(verified_staging=token, verified_delivery=index, matches=sorted(CHECKS)),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for func, paths in [(register, ()), (publish, ("out",)), (compare, ("final", "after"))]:
        task = modes.add_parser(func.__name__, help=func.__doc__)
        task.add_argument("root", type=Path)
        task.add_argument("receipts", type=Path)
        if func is not register:
            task.add_argument("token")
        for name in paths:
            task.add_argument(name, type=Path)
        task.set_defaults(func=func)
    args = vars(parser.parse_args())
    func = args.pop("func")
    func(**args)


if __name__ == "__main__":
    main()
