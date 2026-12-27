"""Synchronize the validated classical tables beside the compact weight directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from acceptance import release
from bonded_profiles import assessment, mixture, render, tabulate
from field_response.common import digest, read, require

HERE = Path(__file__).resolve().parent
NAME = "general-ff-classical"
CODE = (
    "models",
    "readout",
    "graph",
    "vdw",
    "physics",
    "charges",
    "projection",
    "tabulate",
    "render",
    "mixture",
    "contacts",
)


def append(files, root, key, proof):
    native = read(root / "records/native-readout.json")
    folder = root / "models"
    require(
        native["models"] == digest(folder / "settings.json")
        and native["renderer"] == digest(render.__file__)
        and native["compiler"] == digest(tabulate.__file__)
        and native["mixture"] == digest(mixture.__file__)
        and native["program"]
        == digest(HERE.parents[2] / "interface/tests/general_ff/native_bonded_profiles.py")
        and set(native["results"]) == set(render.CONVENTIONS)
        and all(
            k["max_F"] < 2e-7 and k["max_E"] < 1e-8 and k["cases"] == 18
            for k in native["results"].values()
        ),
        "Unvalidated native renderer",
    )
    main = key == "spice"
    cfg = read(folder / "settings.json", native["models"])
    fields = ("models", "settings") if main else ("models", "settings", "fractions")
    require(cfg == {k: proof[k] for k in fields}, "Changed settings")
    mixture.networks(folder, cfg)
    for name, token in {
        **proof["models"],
        "contact.json": proof["lj"],
        "settings.json": native["models"],
    }.items():
        require(Path(name).name == name and digest(folder / name) == token, "Damaged " + name)
        dest = "models/" + ("joint.json" if not main and name == "settings.json" else name)
        buf = (folder / name).read_bytes()
        require(files.setdefault(dest, buf) == buf, "Conflicting model files")
    return dict(engine=native["engine"], inputs=native["inputs"], results=native["results"], **cfg)


def verified_contacts(folder):
    base = folder / "records"
    token = digest(base / "lock.json")
    native = read(base / "native.json")
    results = read(base / "assessment.json")
    require(
        native["lock"] == token == results["lock"]
        and native["evaluation"] == digest(HERE / "contacts.py")
        and native["program"]
        == digest(HERE.parents[2] / "interface/tests/general_ff/native_inner_wall.py")
        and results["program"] == digest(HERE / "inner_check.py")
        and all(
            set(results["results"][k]["tests"]) == {"all", "contact", "repulsive"}
            and all(results["results"][k]["tests"].values())
            for k in ("test", "fig")
        )
        and all(results["results"]["atlas"]["tests"].values())
        and native["results"]["147"]["cases"] == 8,
        "Unverified contact option",
    )
    return dict(
        results=native["results"]["147"],
        fields=native["fields"],
        engine=native["engine"],
        rules=read(base / "lock.json")["rules"],
        intermolecular_only=True,
    )


def add_moments(files, root, joint, moments):
    from bonded_profiles import bond_moments, moment_export

    lock = moment_export.SELECTION
    d = moments / "records"
    source = read(d / "lock.json", lock)["source"]
    native = read(
        d / "native.json", "5f483b341b79cee4766aec6379e89f670e828b604436759bc9cc217eed32d8bd"
    )
    tests = HERE.parents[2] / "interface/tests/general_ff"
    fit = read(d / "fit.json", source["source"])
    require(
        joint is not None
        and source["models"]
        == {"140": digest(root / "records/lock.json"), "144": digest(joint / "records/lock.json")}
        and source["weights"] == fit["weights"]
        and native["compiler"] == digest(HERE / "moment_export.py")
        and native["projection"] == source["method"] == digest(HERE / "moment_projection.py")
        and native["feature"] == fit["identity"]["features"] == digest(HERE / "bond_moments.py")
        and native["program"] == digest(tests / "native_moment_tables.py")
        and native["native"] == digest(tests / "native_bonded_profiles.py")
        and native["base"] == digest(tabulate.__file__)
        and native["renderer"] == digest(render.__file__)
        and native["negative_calibration"] == 7
        and len(native["results"]) == 8
        and all(
            v["cases"] == 18 and v["max_E"] < 1e-8 and v["max_F"] < 2e-7 and len(v["nve"]) == 3
            for v in native["results"].values()
        ),
        "Unverified harmonic projection",
    )
    bond_moments.restore(moments / "models/moments.pt", source["weights"])
    files["models/moments.pt"] = (moments / "models/moments.pt").read_bytes()
    files["models/moments.json"] = (d / "lock.json").read_bytes()
    for name, stamp in native["models"].items():
        require(release.sha(files["models/" + name]) == stamp, "Changed native input " + name)
    for mod in ("moment_export", "moment_projection", "bond_moments"):
        files["src/bonded_profiles/" + mod + ".py"] = (HERE / (mod + ".py")).read_bytes()
    physical, conversion = {}, {}
    for version in ("140", "144"):
        for mode, n in (("spice", 2818), ("scan", 1024)):
            key = mode + "-" + version
            result = read(d / (key + ".json"))
            require(
                result["lock"] == lock
                and result["program"] == digest(HERE / "moment_assess.py")
                and result["graphs"] == n
                and result["readout"] == version,
                "Missing measurements",
            )
            physical[key] = {k: v["mean"] for k, v in result["metrics"].items()}
        for name in ("gaff2", "opls-aa"):
            key = version + "-" + name
            score = read(d / ("loss-" + key + ".json"))
            require(
                score["lock"] == lock
                and score["program"] == digest(HERE / "moment_assess.py")
                and score["graphs"] == 256
                and score["profile"] == name
                and score["readout"] == version,
                "Missing conversion test",
            )
            conversion[key] = score["ratio"]
    return dict(
        selection=lock,
        experimental=True,
        ratios_to_in_sample_bound=conversion,
        threshold=1.25,
        graph_physical_E_F_range=physical,
        engine=native["engine"],
        native=native["results"],
        calibration_negative=native["negative_calibration"],
    )


def payload(root, kit, contacts, joint=None, moments=None):
    proof = read(root / "records/lock.json")
    require(all(proof[k] == v for k, v in assessment.signature(root).items()), "Changed source")
    files = {"src/bonded_profiles/" + k + ".py": (HERE / (k + ".py")).read_bytes() for k in CODE}
    files.update({k: (HERE / k).read_bytes() for k in ("classical_ff.py", "README.md")})
    files.update(
        {k: (kit / k).read_bytes() for k in ("LICENSE", "requirements.txt", "examples/poses.json")}
    )
    files["examples/topology.json"] = render.encode(
        dict(templates=read(kit / "examples/effective-0-off/topology.json")["templates"])
    )
    checked = {"spice": append(files, root, "spice", proof)}
    if joint is not None:
        newer = read(joint / "records/lock.json")
        choice = read(joint / "records/selection.json", newer["selection"])
        require(
            newer["parent"] == digest(root / "records/lock.json")
            and newer["program"] == digest(HERE / "select_joint.py")
            and newer["lj"] == proof["lj"]
            and newer["mixture"] == digest(mixture.__file__)
            and newer["table"] == digest(joint / "models/settings.json")
            and choice["choice"]["accepted"],
            "Unverified joint model",
        )
        checked["joint"] = append(files, joint, "joint", newer)
    options = {}
    if moments is not None:
        options["moments"] = add_moments(files, root, joint, moments)
    files["validation.json"] = render.encode(
        dict(
            readouts=checked,
            contacts=verified_contacts(contacts),
            network_calls_per_md_step=0,
            production=False,
            **options,
        )
    )
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--moments", type=Path)
    a = parser.parse_args()
    release.sync(
        payload(a.root, a.dest / release.NAME, a.contacts, a.joint, a.moments), NAME, a.dest
    )
