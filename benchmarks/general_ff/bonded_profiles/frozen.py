"""Verify immutable pre-MolPy declarations without loading old software.

The published SHA-256 values bind each file to its original graph identifiers
and program. A new computation reports its own MolPy provenance separately.
An old program digest is never accepted on a substituted input file.
"""

from pathlib import Path

import molpy as mp

import chemistry
from field_response.common import digest, read, require

HISTORICAL_VERSION = "2026.09.2"
SCAN_LOCK = "424791a171a9911bc65aee873f5e6bb079e087e6c4c45c1abcdb3bbeb54c0774"
SCAN_PANELS = {
    42: "29b6923da2ecf7077a4e0b06744828fdf7862de19f137b2cee73590d94034feb",
    46: "ea735ac0c52af419856c6df25654c738d3759c0c9c183a7918891a3bd931001d",
}
TARGETS = {
    "scan/confirmation": "cd252aa41f71b409095a7585da17a0b53923f418ee7fd0941f45e369f4ff2e81",
    "scan/dev": "6178308e21311b217fe6d4e05139924299cc03e9b918cb83f9473b0b52108ae0",
    "scan/fit": "e4003ce89a1bc06cfa84e03b4db9cbd651ae3c334d1b384318f01cfe0a75a777",
    "spice/confirmation": "a8bf6a32f7164e515d0b58f742a9a49056d3204ff3c989d882ce5e6753cbf647",
    "spice/dev": "27dbe6acd9b1dd8b4b62c240d246d937fb31d96189af6a7f9b814c5740bc538b",
    "spice/fit": "dce829d971dc807db5801a905b8abde73ce95651713446a7207d88c741459f4d",
}
PROGRAM = {
    "physics.py": "66bd86e2156ca7801aaa7c5b68b9e43333881eb9e2e792128e7fe0d24463a243",
    "assessment.py": "32ddf06c4763d5d7f419a94c4e317bf961b18e492a13fcf9bd6ddb4ab459e65c",
    "balanced_panel.py": "1effcc5ad54154779bfc804c930936d23cc25415c355b46788415da002e8431c",
    "census.py": "0e839329b1638caf29723273e79c231e2604e6e9645565d8f8b9ddfab1ee9162",
    "charges.py": "354c7690c93dc3afc9470b31f0c01fac9b695d10f6b897928925d0709221fa9b",
    "comparison.py": "fefbffa7e53f0dcdee0372e388ca5e7b2d167aaf7da88d32e39ecbba9ff1ef70",
    "force_panel.py": "b56fd603d70596c31b874d1e052455ae61cce8fff1308b773eef7bc82904b330",
    "graph.py": "cbc45b0d3684cd1c2a5807df4abcb5fdbf6c2d0b542414eb3da39a0c79d462b0",
    "models.py": "9992d332e275d68f660b74d02a926f2b0b94f1274fe866f2a169b6cb8fc0ec7a",
    "scans.py": "921adfa3ce6f51913a76d21e523aa6b37d7f39440d58e4efe03b48aa61cbab41",
    "targets.py": "5a6caabd8bf30841b6868d67abd615e0a708a6d5ff80f8b904da848b2ba6061a",
    "vdw.py": "8f4b21ef018feeff533d5c87fb644a78b83a9e82ab1a54c83c0f4d3e1f421eb2",
}


def native():
    """Identify the implementation that produces current graph descriptors."""
    return dict(
        molpy=mp.__version__,
        extension=digest(mp._core.__file__),
        scaffold=chemistry.SCAFFOLD_VERSION,
        chemistry=digest(chemistry.__file__),
        programs={
            name: digest(Path(__file__).with_name(name))
            for name in ("models.py", "charges.py", "graph.py", "vdw.py")
        },
    )


def historical(doc, program):
    """Validate the origin fields of a document already read by its pinned digest."""
    return (
        doc.get("rdkit") == HISTORICAL_VERSION
        and "molpy" not in doc
        and doc.get("program") == PROGRAM[program]
    )


def target_record(path, domain, split, current):
    """Allow a new extraction or the exact registered target manifest."""
    token = TARGETS[domain + "/" + split]
    if digest(path) == token:
        record = read(path, token)
        key = PROGRAM["targets.py" if domain == "spice" else "scans.py"]
    else:
        record, key = read(path), digest(current)
    require(record.get("program") == key, "Changed target producer")
    return record


def verify_parent(parent, current):
    """Check #140 metadata against the archived producer and each unchanged live kernel."""
    require(
        parent["assessment"] == PROGRAM["assessment.py"]
        and parent["rdkit"] == HISTORICAL_VERSION
        and "molpy" not in parent,
        "Unexpected parent provenance",
    )
    require(parent["targets"] == PROGRAM["targets.py"], "Unexpected target producer")
    for name in ("census", "lj", "protocols"):
        require(parent[name] == current[name], "Wrong parent " + name)
    programs = current["programs"]
    require(
        parent["programs"] == {name: PROGRAM.get(name, value) for name, value in programs.items()},
        "Changed model, projection or physics program",
    )
