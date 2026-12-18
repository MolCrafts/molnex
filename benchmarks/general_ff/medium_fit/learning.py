"""Aggregate development curves and runtime evidence without exporting monomers or labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RADIAL = ("des", "organic", "force", "medium", "medium_force")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file, token=None):
    if token is not None:
        check(len(token) == 64 and digest(file) == token, str(file))
    return json.loads(file.read_bytes())


def measure(row, elec):
    if elec:
        x = [a[0] for a in row["errors"]] + list(row["moment"])
        score = row["normalized"]
        active = row["eligible"]
    else:
        x = [row[q][0] for q in RADIAL]
        score = row["score"]
        active = True
    check(len(x) == 5 and all(math.isfinite(v) and v >= 0 for v in [*x, score]), "Invalid metric")
    return [score, *x, int(active)]


def summarize(root, seal, runtime):
    root = Path(root)
    perf = read(root / "records/runtime.json", runtime)
    name = perf["name"]
    elec = name == "72A"
    m = read(root / "release/manifest.json", seal)
    h = read(root / "results/replay.json", m["replay"])
    s = h["sources"]
    hist = read(root / "results/history.json", s["history"])["history"]
    ev = root / "evidence"
    auth = read(ev / "approval.json", s["approval"])
    calibration = read(ev / "calibration.json")
    check(
        name in ("65A", "72A", "78A")
        and name == m["task"]
        and h["protocol"] == m["protocol"]
        and auth["decision"] == "GO"
        and auth["config"] == calibration["config"]
        and perf["steps"] == 8192
        and perf["run_history"] == s["history"]
        and perf["inputs"] == s["data"]
        and perf["batch"] == auth["config"]["capacity"]
        and m["freeze"] == digest(ev / "freeze.md")
        and h["choice"] == m["choice"]
        and s["selection"] == m["selection"] == digest(root / "results/selected.json")
        and [r["step"] for r in hist] == list(range(256, 8193, 256))
        and set(h["scores"]) == set(perf["arms"])
        and len(perf["arms"]) == (12 if elec else 8),
        "Mismatched training run",
    )
    for part in ("calibration", "formal"):
        for file, sha in perf[part]["receipts"].items():
            check(digest(root / "jobs" / file) == sha, "Changed utilization samples")
    data = {}
    init = calibration["initial"]
    for arm in perf["arms"]:
        record = h["scores"][arm]
        i = record["step"]
        rows = [v["validation"][arm] for v in hist]
        j = min(range(32), key=lambda p: rows[p]["score"])
        test = measure(record["metrics"] if elec else record, elec)
        values = [measure(q, elec) for q in rows]
        check(
            256 * (j + 1) == i
            and all(math.isclose(x, y, abs_tol=1e-8) for x, y in zip(values[j], test, strict=True)),
            ("Unverified checkpoint", arm, i),
        )
        label = next((k for k, v in m["choice"].items() if v == arm), None)
        if label:
            check(
                test[-1]
                and m["tables"][arm]["step"] == i
                and digest(root / "release" / (arm + ".npy")) == m["tables"][arm]["sha256"],
                "Unsealed choice",
            )
        data[arm] = dict(best=i, choice=label, curve=[measure(init[arm], elec), *values])
    return dict(
        version=name,
        arms=data,
        seal=seal,
        runtime=runtime,
        replay=m["replay"],
        spec=m["protocol"],
        speed=perf["median_units_s"],
        batch=perf["batch"],
        step=perf["median_step_ms"],
        steps=perf["steps"],
        count=perf["models"],
        tiny=perf["tiny"],
        formal=perf["formal"],
        cal=perf["calibration"],
        eligible=h.get("eligible", {}),
        choices=m["choice"],
    )


def write_csv(profiles):
    buff = io.StringIO(newline="")
    w = csv.writer(buff)
    w.writerow(
        [
            "model",
            "arm",
            "step",
            "best_step",
            "export_key",
            "dev_score",
            "eligible",
            "DES_energy",
            "small_energy",
            "small_force",
            "medium_energy",
            "medium_force",
            "small_dipole",
            "medium_dipole",
        ]
    )
    for key, p in profiles.items():
        for arm, r in p["arms"].items():
            for j, (score, a, b, c, d, e, ok) in enumerate(r["curve"]):
                vals = (a, b, "", c, "", d, e) if key == "72A" else (a, b, c, d, e, "", "")
                w.writerow([key, arm, 256 * j, r["best"], r["choice"], score, ok, *vals])
    return buff.getvalue().encode("utf-8-sig")


def document(profiles):
    body = (HERE / "learning.html.in").read_text()
    script = (HERE / "learning.js").read_text()
    check(body.count("@@DATA@@") == body.count("@@JS@@") == 1, "Invalid template")
    return body.replace(
        "@@DATA@@",
        json.dumps(profiles, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    ).replace("@@JS@@", script)


def build(out, rows):
    items = [summarize(*r) for r in rows]
    p = {d["version"]: d for d in items}
    check(len(items) == len(p) and "65A" in p, "Duplicate/missing model")
    page = document(p)
    out.mkdir(parents=True, exist_ok=False)
    files = {
        "index.html": page.encode(),
        "training.csv": write_csv(p),
        "summary.json": json.dumps(p, ensure_ascii=False, indent=2, allow_nan=False).encode(),
    }
    checks = "".join(hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in files.items())
    files["SHA256SUMS"] = checks.encode()
    with zipfile.ZipFile(out / "training.zip", "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, raw in files.items():
            z.writestr(name, raw)
            (out / name).write_bytes(raw)
    with zipfile.ZipFile(out / "training.zip") as z:
        check(
            z.testzip() is None and all(z.read(k) == v for k, v in files.items()), "Damaged archive"
        )
    print(list(p), digest(out / "index.html"), digest(out / "training.zip"))


if __name__ == "__main__":
    x = argparse.ArgumentParser(description=__doc__)
    x.add_argument("out", type=Path)
    x.add_argument(
        "--run", nargs=3, action="append", required=True, metavar=("ROOT", "RELEASE", "TIMING")
    )
    args = x.parse_args()
    build(args.out, args.run)
