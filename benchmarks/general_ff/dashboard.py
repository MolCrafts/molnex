"""Generate a portable, local-only viewer of the registered evaluations."""

import argparse
import json
from pathlib import Path

HTML = Path(__file__).with_name("viewer.html.in").read_text()


def make(root, destination):
    def read(k):
        return json.loads((root / k).read_text())

    def groups(table):
        return {g: table[g] for g in ("all", "neutral", "positive", "negative") if g in table}

    qm = read("qm_report.json")
    unseen = read("unseen.json")
    body = read("orientation.json")
    ions = read("ion_held.json")
    external = read("ion_report.json")
    transfer = read("transfer_report.json")
    matched = read("matched.json")
    curves = []
    for arm in ("b5", "b5x"):
        logs = (root / "runs" / arm / "metrics.jsonl").read_text().splitlines()
        by_epoch = {r["epoch"]: r["val"][:2] for r in map(json.loads, logs) if "epoch" in r}
        curves.append([by_epoch[k] for k in range(1, 33)])
    data = dict(
        qm=groups(qm["base"]),
        alt=groups(qm["alt"]),
        body=groups(body["base"]),
        body_alt=groups(body["alt"]),
        unseen={k: v for k, v in unseen.items() if isinstance(v, dict) and "metrics" in v},
        curves=curves,
        new_ions=groups(ions["new_held"]),
        known_ions=groups(ions["known_held"]),
        all_ions=groups(ions["total"]),
        independent=groups(external),
        matched=groups(matched["matched"]),
        other=groups(matched["other"]),
        source_geometry=groups(transfer["base"]),
        mmff_geometry=groups(transfer["mmff"]),
        correction=[
            [
                r["val"][:2]
                for r in map(json.loads, (root / "runs/b6/metrics.jsonl").read_text().splitlines())
            ]
        ],
        passed=external["primary_pass"],
        nve=read("examples/nve/checks.json")["results"]
        if (root / "examples/nve/checks.json").exists()
        else None,
        proj=groups(read("projection-b5-b5x.json")),
        legacy=groups(read("comparison.json")),
    )
    destination.write_text(HTML.replace("__VALUES__", json.dumps(data, allow_nan=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    make(args.root, args.destination)
