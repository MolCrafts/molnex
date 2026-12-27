"""Offline plots and a projection of each measured conformation."""

from __future__ import annotations

import json
from pathlib import Path

from torsion_scan import common as c
from torsion_scan import score

HERE = Path(__file__).resolve().parent
NAMES = {
    "P2": "60A P2",
    "S2": "60A S2",
    "P1": "30A P1",
    "S1": "30A S1",
    "P0": "30A P0",
    "off14": "P2 关闭 1–4",
    "host": "仅宿主键合项",
    "ff": "ByteFF-26",
    "pol": "ByteFF-Pol-25",
    "host_ff": "宿主 + FF26 非键",
    "host_pol": "宿主 + Pol25 非键",
    "qm": "QM 参照",
}
SCANS = {
    "methanol-CO": "甲醇 C–O",
    "ethane-CC": "乙烷 C–C",
    "dme-CO": "二甲醚 C–O",
    "ethanol-CC": "乙醇 C–C",
    "ethanol-CO": "乙醇 C–O",
}


def render(path, h, systems):
    c.require(
        set(systems) == set(h["profiles"]) == set(SCANS) and set(h["macro"]) == set(score.METHODS),
        "Incomplete torque panel",
    )
    inputs = {}
    for k, item in systems.items():
        mol = item["molecule"]
        inputs[k] = dict(
            name=SCANS[k],
            path=item["path"],
            move=item["moving"],
            z=mol["z"],
            bonds=mol["bonds"],
            xyz=item["xyz"][:24],
        )
    data = dict(
        systems=inputs,
        names=NAMES,
        profiles=h["profiles"],
        macro=h["macro"],
        native=h["native_checks"],
        qc=h["quantum_checks"],
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    text = (HERE / "viewer.html.in").read_text()
    for token, body in [("DOC", payload), ("DRAW", (HERE / "viewer.js").read_text())]:
        pattern = "{{" + token + "}}"
        c.require(text.count(pattern) == 1, "Missing viewer component")
        text = text.replace(pattern, body)
    path.write_text(text)
