"""Build reproducible inference-only and MD-only archives for the sealed 26A readers."""

from __future__ import annotations

import argparse
from pathlib import Path

from medium.bundle import Bundle
from native_tables.inference import inspect
from nonbonded.identity import digest, read
from nonbonded.pair_export import MASS

LOCAL = Path(__file__).resolve().parent
PROOF = {
    "evidence/failures.json": "c18f013ac546cbb7a9b392d22a5d5cb837dde21e4ac783d369d167feaa54de54",
    "accurate/report.json": "783c163217e6c5b9694820a880a9e5ae59130acac33ab22a6f48352fb0c0d613",
    "timing/accurate.json": "1c2ff2a2cfadce4470137b80a054e223be637213560b28c87218ecb9f4652169",
    "evidence/parity.json": "d8bd516a2882af2c3f178d0027f042729b869875fc095d0f62b36daf52f5a002",
    "evidence/pair.json": "49dcc4db79d017796bd880c4df20626f74aef6f08f1b09347cf2c7ff22718696",
    "dimer/report.json": "afa913103febeaa4077eb64c62508175c8dca80485e5104625ae7e8583f1f66e",
    "boxes/report.json": "96003d0f88c9ebe580bf18550faaf11256cfbf4058a8efad7ebb6f07b27e84c1",
    "evidence/real_space.json": "8dd6407d5aa49b9c499c0e9f99e42cc1dbe8b99c4186faa70ecfe69c78334a1c",
}
R1 = (
    "reference",
    "penetration/spherical",
    "chemistry",
    "network",
    "axes",
    "packed",
    "permanent",
    "routed/message",
    "medium/model",
    "verification",
    "train",
    "routed/shards",
    "medium/shards",
    "ion_model",
    "predict",
    "amoeba/native_moments",
)
NEW = {
    "nonbonded": ("identity", "descriptors", "induction", "selection", "sealed", "pair_export"),
    "cross_domain": ("freeze", "context"),
    "native_tables": ("inference", "schema", "export", "periodic", "molecular"),
}


def records(args):
    for file, key in PROOF.items():
        if digest(args.study / file) != key:
            raise ValueError(file)
    current = read(args.study / "accurate/report.json")
    dimer = read(args.study / "evidence/pair.json")
    if len(current["cases"]) != 8 or not all(v["passed"] for v in current["cases"].values()):
        raise ValueError("Missing verification")
    for k, v in current["cases"].items():
        yield k, args.study / "accurate" / k, v["deck"]
    for k, v in dimer["cases"].items():
        yield k, args.pairs / k, v["deck"]
    yield (
        "overlay",
        args.study / "boxes/mix",
        read(args.study / "boxes/report.json")["profiles"]["mix"]["deck"],
    )


def bundle(args, engine):
    b = Bundle()
    b.add("LICENSE", LOCAL.parents[2] / "LICENSE")
    b.add("README.md", LOCAL / ("NATIVE.md" if engine else "README.md"))
    b.add("RESULTS.md", LOCAL / "RESULTS.md")
    for k, v in PROOF.items():
        b.add("proof/" + k, args.study / k, v)
    for label, folder, expected in records(args):
        deck = read(folder / "deck.json", expected)
        entry = read(folder / "inference.json")
        if entry["deck"] != expected or deck["network_calls_per_step"] != 0:
            raise ValueError("Different run")
        if engine:
            if label not in ("mix", "ethanol", "water", "pair", "polar"):
                continue
            files = {
                **deck["files"],
                "request.json": entry["request"],
                "inference.json": None,
                "deck.json": expected,
                "parameters.json": deck["parameters"],
            }
            if "charges" in deck:
                files["charges.tsv"] = deck["charges"]
            for name, key in files.items():
                b.add(label + "/" + name, folder / name, key)
        else:
            b.add("requests/" + label + ".json", folder / "request.json", entry["request"])
    if engine:
        return b
    b.add("NATIVE.md", LOCAL / "NATIVE.md")
    b.add("tables.py", LOCAL / "standalone.py")
    manifest = {line[66:]: line[:64] for line in (args.r1 / "SHA256SUMS").read_text().splitlines()}
    for k in R1:
        path = "src/" + k + ".py"
        b.add(path, args.r1 / path, manifest[path])
    for package, names in NEW.items():
        for item in names:
            rel = f"{package}/{item}.py"
            b.add("src/" + rel, LOCAL.parent / rel)
    weights = args.r1 / "weights"
    files = {}
    for mode in ("static", "mutual"):
        files.update(inspect(weights, sorted(MASS), mode)["files"])
    for k, key in files.items():
        if k.startswith("b8m/") and key != manifest["weights/" + k]:
            raise ValueError("Different R1 file")
        b.add("weights/" + k, weights / k, key)
    return b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "r1", "pairs", "out"):
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    bundle(opt, True).write(opt.out / "general-ff-28-native.zip")
    bundle(opt, False).write(opt.out / "general-ff-28-tables.zip")
