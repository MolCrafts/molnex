"""Audit the offline size estimator with the shipping exporter's file selection.

File plans are independent of chemical validity. Construct a meta model at every
width and readout. Check each nonempty element combination against the manifest.
This never claims that every combination is supported by an MD interface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

MODES = ("effective", "reference", "point", "cloud", "dipole", "quadrupole", "response")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def generate(root, payload):
    weights = root / "weights"
    sys.path.insert(0, str(root / "src"))
    import export_system as api

    with api.scripts():
        from conditioned.registry import RELEASE
        from conditioned.table import ADDED
        from medium.shards import counts, names
        from reference import ELEMENTS

        folder = api.checkpoint(weights, "b8m")
        data = read(folder / "manifest.json")
        table = read(payload)["partition"]
        files = data["files"]
        if table["elements"] != data["elements"] or data["elements"] != list(ELEMENTS):
            raise ValueError("Wrong atomic numbers or order")
        if table["parameters"] != data["parameters"] or set(files) != set(table["files"]):
            raise ValueError("Incorrect full inventory")
        for label, r in files.items():
            if (
                r["bytes"] != (folder / label).stat().st_size
                or digest(folder / label) != r["sha256"]
                or table["files"][label] != {k: r[k] for k in ("parameters", "bytes")}
            ):
                raise ValueError("Payload and model differ for " + label)
        extra = read(root / "proof/response.json")["subnetwork"]["response_parameters"]
        stats = {k: table["files"][k] for k in files}
        for field, key, num, stamp in (
            ("extra", "response.pt", extra, api.ALPHA),
            ("reference", "reference.pt", ADDED, RELEASE[0]),
        ):
            stats[key] = dict(parameters=num, bytes=(weights / key).stat().st_size)
            if digest(weights / key) != stamp or stats[key] != table[field]:
                raise ValueError("Unexpected optional weights")
        result = []
        shapes = {}
        for width in range(1, len(ELEMENTS) + 1):
            for elements in combinations(ELEMENTS, width):
                for label in MODES:
                    mode = "effective" if label == "reference" else label
                    keys = names(elements, mode)
                    shape = (width, mode)
                    if shape not in shapes:
                        shapes[shape] = counts(elements, mode)
                    if shapes[shape] != sum(stats[k]["parameters"] for k in keys):
                        raise ValueError("Inconsistent model shapes")
                    if label in ("reference", "response"):
                        keys.append(label + ".pt")
                    result.append(
                        [
                            elements,
                            label,
                            keys,
                            sum(stats[k]["parameters"] for k in keys),
                            sum(stats[k]["bytes"] for k in keys),
                        ]
                    )
        return result, len(shapes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    rows, metas = generate(a.kit.resolve(), a.report)
    raw = (json.dumps(rows, separators=(",", ":")) + "\n").encode()
    if a.save:
        with a.save.open("xb") as f:
            f.write(raw)
    print(
        json.dumps(
            dict(
                width_profiles=metas,
                plans=len(rows),
                sets=len(rows) // len(MODES),
                modes=MODES,
                sha256=hashlib.sha256(raw).hexdigest(),
            ),
            indent=2,
        )
    )
