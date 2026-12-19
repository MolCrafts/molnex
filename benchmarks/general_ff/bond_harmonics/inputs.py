"""Load only sealed coordinates and original P2 predictions. No test labels or test scores."""

from __future__ import annotations

from pathlib import Path

from bond_harmonics import head
from intra_scale import plan
from torsion_scan import common as c

SPEC = "d519cbbcdfff12fbe9689d6fba7b5586472ff9d7f72451319aa3dab82e6e306c"
TEST = "3dfcac579d0558264927fd6f2c4acb12f9c2fae2c25c5c61f0da0ab13e7e5fc5"
PRED = "92eff14ca442d480aeb61bc0789db57f1ca54a8eb0e044755dd8784eda778de8"
OBS = {
    "fit": "0938cf4d87807168297c3d6ee8e92020fb2f0c6f4091c25f7adfd1c9fc82602a",
    "test": "13273ca889c70817df4ae17b5ab608bc6e865cd5ac249a0face11ecc9e2ed56e",
}
FILES = {"system.in", "system.key", "system.data", "system.table", "system.prm", "poses.dump"}


def verify(root):
    c.require(c.digest(root / "evidence/spec.md") == SPEC, "Protocol changed")


def bundle(previous, existing, staged, fit):
    role = "fit" if fit else "test"
    design = plan.PREVIOUS if fit else TEST
    src = staged / (role + "driver1")
    if fit:
        systems, _ = plan.load_dev(previous)
    else:
        systems = plan.test_data(existing, TEST)
        lock = c.read(existing / "evidence/predictions.json", PRED)
        c.require(
            lock["native"] == OBS["test"] and lock["design"] == TEST, "Unrecognized prediction lock"
        )
    log = c.read(existing / ("records/native-" + role + ".json"), OBS[role])
    runs = c.read(src / "summary.json", log["run"])
    c.require(
        log["design"] == runs["design"] == design
        and log["spec"] == runs["spec"] == plan.SPEC
        and runs["fit"] is fit,
        "Changed parent run",
    )
    rows = {}
    for name in sorted({k.split("-")[0] for k in systems}):
        code = name + "-base"
        folder = src / code
        engine = c.read(folder / "engine/status.json", runs["records"][code])
        path = folder / "input"
        meta = c.read(path / "case.json", engine["case"])
        params = c.read(path / "parameters.json", meta["parameters"])
        labels = log["records"][code]
        scans = [k for k in plan.groups(fit) if k.split("-")[0] == name]
        c.require(
            meta["design"] == design
            and meta["fit"] is fit
            and meta["spec"] == plan.SPEC
            and meta["scans"] == scans
            and meta["frames"] == sum(len(systems[k]["xyz"]) for k in scans)
            and set(labels["cases"]) == set(scans)
            and labels["parent"] == meta["parent"]
            and meta["scale"] == labels["scale"] == plan.BASE
            and meta["profile"] == "base"
            and not meta["network_calls_per_frame"]
            and set(meta["files"]) == FILES
            and all(c.digest(path / k) == s for k, s in meta["files"].items())
            and params["base"] == head.R1
            and params["frozen"] == head.BASE
            and params["permanent_rank"] == 2
            and params["polarization"] is True
            and params["penetration"] is True
            and set(params["templates"]) == {name}
            and params["scale14"]
            == dict(permanent_and_penetration=plan.BASE, repulsion_and_dispersion=0.5),
            "Unmatched bond or nonbonded settings",
        )
        terms = params["harmonic"][name]["dihedrals"]
        row = params["templates"][name]
        spec = head.paths(row, terms)
        for k in scans:
            g = systems[k]["molecule"]
            c.require(
                row["z"] == g["z"]
                and row["smiles"] == g["smiles"]
                and params["harmonic"][name] == systems[k]["harmonic"],
                "Changed host or map",
            )
        rows[name] = dict(
            spec=spec,
            source=path,
            base=labels["cases"],
            meta=meta,
            params=params,
            ticket=engine["case"],
        )
    return systems, rows


def sources():
    return dict(
        design=TEST,
        train=plan.PREVIOUS,
        training_scores=plan.SCORES,
        spec=SPEC,
        inputs=c.digest(__file__),
        head=c.digest(Path(head.__file__)),
        observations=OBS,
    )
