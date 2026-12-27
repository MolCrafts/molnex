"""Build the standalone C2 renderer and carry the original reference examples."""

from __future__ import annotations

import argparse
from pathlib import Path

from field_response import common as c
from isolated_contact.distribute import archive
from three_axis import roundtrip

PINS = dict(
    previous="1474345a032cc8a50fd1c9abfffde852054d780e7554d114d114fcf8cf311fed",
    stage=roundtrip.STAGE,
    cli="e3ab6a890004d11cd83c651216b45b6c90363aa863cd8e8dd5bfba48b7ec79d9",
    native="f9f1a4d90b2bc84a5b2fa04d636a65ffe89761b14d97eeaa2a63d9380193c675",
    work="7126cc7f24100d383e8ce3ede8620c8eaadc6f10c0547282394a41e44fb7d497",
    regression="70c74816a29e31c0ac242c17633bbef96858ba52875b92b944280603d75159be",
    qm="097c6787dc0a595b4f803eef566f97b7d97878f36d03dd2812760bdbdf2421b3",
    strict="10c34dd0a167e22f2b33daba4778bf6805099947511b427833970a4848be93b1",
    attain="86bef18caa192dfdbfa9850b0b425bbacfc849272bbe6bf6f7f1cb4de211f70c",
)


def assemble(a):
    prev = a.previous / "SHA256SUMS"
    c.require(c.digest(prev) == PINS["previous"], "Unexpected parent release")
    files = {}
    parent = {}
    for line in prev.read_text().splitlines():
        sha, name = line.split("  ", 1)
        src = a.previous / name
        c.require(c.digest(src) == sha, "Changed parent file")
        if name == "validation.json":
            parent = c.read(src, sha)
        if name.startswith(("ready/", "saved/")):
            files[name] = src
    c.require(parent and not parent["deployed"], "Missing parent validation")
    source = a.stage / "sources.json"
    meta = c.read(source, PINS["stage"])
    files["sources.json"] = source
    for name, sha in meta["files"].items():
        src = a.stage / name
        c.require(c.digest(src) == sha and name not in files, "Changed or shadowed module")
        files[name] = src
    docs = a.output.with_name("README.md")
    old = (a.previous / "README.md").read_text()
    old = old.replace("python -m nitrogen_axis.overlay", "python -m three_axis.overlay").replace(
        'overlay/mnx_nh2.h "$L', 'overlay/mnx_nh2.h overlay/mnx_three.h "$L'
    )
    c.require(
        "three_axis.overlay" in old and "overlay/mnx_three.h" in old, "Missing build instruction"
    )
    docs.write_text(Path(__file__).with_name("README.md").read_text() + "\n" + old)
    files["README.md"] = docs

    cli, native, work, regression = [
        c.read(getattr(a, key) / "record.json", PINS[key])
        for key in ("cli", "native", "work", "regression")
    ]
    proof = c.read(a.records / "attainable.json", PINS["attain"])
    qm = c.read(a.records / "results.json", PINS["qm"])
    strict = c.read(a.records / "strict.json", PINS["strict"])
    c.require(
        cli["source"] == PINS["stage"]
        and cli["unchanged"] == 40
        and native["source"] == PINS["cli"]
        and cli["records"].keys() == native["records"].keys()
        and len(cli["records"]) == 8
        and work["frames"] == 5166
        and max(work["maximum"].values()) < 1.0e-5
        and regression["source"] == PINS["work"]
        and len(regression["rejected"]) == 9
        and proof["baseline"] == PINS["qm"]
        and proof["parent"] == PINS["strict"]
        and len(strict["files"]) == 28
        and not proof["training"]
        and sum(len(d["points"]) for d in qm["summary"].values()) == 52,
        "Validation incomplete",
    )

    def add_table(src, dest):
        table = src / "parameters.json"
        stamp = src / "parameters.sha256"
        c.require(
            c.digest(table) == cli["parameters"]
            and stamp.read_text().split() == [cli["parameters"], "parameters.json"],
            "Unexpected table",
        )
        for path in (table, stamp):
            files[dest + "/" + path.name] = path

    add_table(a.cli / "table", "inversion/saved")
    for engine in ("stock", "graph"):
        name = engine + "-plane"
        src = a.cli / name
        dest = "inversion/" + name
        add_table(src, dest)
        deck = c.read(src / "deck.json", cli["records"][name]["deck"])
        files[dest + "/deck.json"] = src / "deck.json"
        for key, sha in deck["files"].items():
            c.require(c.digest(src / key) == sha, "Modified engine input")
            files[dest + "/" + key] = src / key

    validation = dict(
        deployed=False,
        scope="nonperiodic permanent intermolecular electrostatics, serial real-space zero-step",
        limitations=(
            "Synthetic inversions only. NF3 and PF3 show dipole sign errors. "
            "No transfer or production claim."
        ),
        source_program=c.digest(__file__),
        proofs=PINS,
        network_calls_per_step=0,
        parent=parent,
        example_energies_kcal_mol={k: v["energy"] for k, v in native["records"].items()},
        frames=work["frames"],
        maximum_real_units=work["maximum"],
        unchanged_exports=cli["unchanged"],
        inversion_table=cli["parameters"],
        strict_positive_controls=proof["controls"],
        scans={k: v["two_sided_delta_D"] for k, v in qm["summary"].items()},
    )
    return archive(a.output, files, validation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "stage", "cli", "native", "work", "regression", "records", "output"):
        p.add_argument(key, type=Path)
    print(assemble(p.parse_args()))
