"""Self-contained native decks and individual timing rows for the complete repeat."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

from medium.bundle import Bundle
from nonbonded.identity import digest, read
from rank_speed import comparison, series

EVIDENCE = {
    "comparison.json": "4aace19d5593ace7669eed195fed22846bbbbd5dc650368d2207c7abeec6db0f",
    "repeat.json": "41e4725757d27ec80d364f16b111bb575b26a02cce55ec2ab79f6f45e1686d64",
    "fault1.json": "89f0fcafd1d3c011bcc832467a40b2f6dacab19a209d670197651d472624fefc",
    "fixed1.json": "6aa0f885593d443f4a9b01b32a46936062990ea9d74d2c1737ce290779c15d53",
    "recovery.md": "f421c937f075878afea983fb6ff8d442286a68897807a2e65a94a0de151e7e04",
    "spec.md": series.SPEC,
    "time1.json": comparison.ROUNDS[0],
    "time2.json": comparison.ROUNDS[1],
}


def run(root, store, output):
    data = root / "evidence"
    first = read(data / "comparison.json", EVIDENCE["comparison.json"])
    main = read(data / "time2.json", EVIDENCE["time2.json"])
    src = store / "time2"
    runs = read(src / "index.json", main["index"])
    if not (
        main["passed"]
        and main["cpu"]
        and main["numerical"]
        and main["choice"] == {"r0-S": "strict", "r2-S": "36-default", "r2-P": "36-default"}
        and len(first["records"]) == 21
        and first["source"] == digest(Path(comparison.__file__))
        and all(
            t["equal_dump"] and max(t["errors"].values()) == t["thermo"] == 0
            for t in first["records"].values()
        )
        and len(runs["records"]) == len(main["records"]) == 24
    ):
        raise ValueError("Ineligible run")
    out = Bundle()
    out.add("LICENSE", Path(__file__).resolve().parents[3] / "LICENSE")
    out.add("README.md", Path(__file__).with_name("RESULTS.md"))
    for f, sha in {**EVIDENCE, "cpu.md": main["cpu_spec"]}.items():
        out.add("evidence/" + f, data / f, sha)
    out.add("evidence/inputs.json", src / "index.json", main["index"])
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(
        [
            "directory",
            "mode",
            "seed",
            "processes",
            "settings",
            "ms_per_step",
            "elapsed_s",
            "cpu_percent",
            "energy_drift",
            "force_max",
            "position_max",
        ]
    )
    for k, r in runs["records"].items():
        m = main["records"][k]
        d = src / k
        t = r["trial"]
        if (
            t != m["trial"]
            or not r["passed"]
            or not m["passed"]
            or m["cpu"] < 90
            or digest(d / "frames.dump") != r["dump"]
            or t != series.trial(t["mode"], t["config"], t["seed"], t["ranks"])
        ):
            raise ValueError(k)
        table.writerow(
            [
                k,
                t["mode"],
                t["seed"],
                t["ranks"],
                t["config"],
                m["ms"],
                m["elapsed"],
                m["cpu"],
                m["drift"],
                m["errors"]["force"],
                m["errors"]["position"],
            ]
        )
        for f, h in r["inputs"].items():
            out.add(k + "/" + f, d / f, h)
        out.add(k + "/reference.log", d / "log.lammps", r["log"])
    out.add("timings.csv", buf.getvalue().encode())
    out.write(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("root", "store", "output"):
        p.add_argument(a, type=Path)
    run(**vars(p.parse_args()))
