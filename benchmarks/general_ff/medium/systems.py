"""Emit native-only periodic examples plus a separate, auditable offline record."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import export_system
from medium.validate_reference import checked, digest, read
from native_tables import frames
from train import save_json

CASES = {
    "effective": ("b8m", False, False),
    "point": ("b8m-physical", False, False),
    "cloud": ("b8m", True, False),
    "compact": ("b8m", True, True),
}


def create(root, examples, weights, *, cases=CASES):
    out = root / "periodic"
    frozen = read(root / "analysis/frozen.json")
    if not export_system.B8M or frozen["manifest"] != export_system.B8M:
        raise ValueError("Update the pinned export hash before generating final decks")
    result = {}
    for kind, (name, cloud, compact) in cases.items():
        request = examples / ("box-cloud.json" if cloud else "box.json")
        dest = out / "exports" / kind
        begin = time.perf_counter()
        if dest.exists():
            record = read(dest / "export.json")
            elapsed = None
        else:
            record = export_system.build_system(
                request, weights, name, dest, source=examples / "box", compact=compact
            )
            elapsed = time.perf_counter() - begin
        sub = record["subnetwork"]
        if (
            record["model"] != name
            or record["request"] != digest(request)
            or record["molecules"] != 1000
            or record["inferences"] != 4
            or record["inference_batches"] != 1
            or record["compact"] != compact
            or record["weight_manifest"] != frozen["manifest"]
            or sub["elements"] != [1, 6, 7, 8]
            or sub["profile"] != ("cloud" if cloud else kind)
            or sub["source"] != frozen["source"]
            or sub["manifest"] != frozen["manifest"]
        ):
            raise ValueError("Unexpected exported subnetwork")
        deck = out / "decks" / kind
        if not deck.exists():
            deck.mkdir(parents=True)
        for family in ("native", "records"):
            for key, h in record[family].items():
                path = checked(dest / family / key, h)
                target = deck / key
                if target.exists():
                    checked(target, h)
                else:
                    target.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(path, target)
        spec = read(deck / "manifest.json")
        if (
            spec["engine_files"] != record["native"]
            or spec["atoms"] != 7800
            or spec["penetration"] != cloud
            or spec["spline_bins"] != (2049 if compact else 16385 if cloud else None)
            or abs(spec["charge_sum"]) > 1e-9
            or spec["source"] != digest(examples / "box/system.data")
        ):
            raise ValueError("Mismatched deck files")
        dynamics = examples / ("in.dynamics-cloud" if cloud else "in.dynamics-point")
        shutil.copyfile(dynamics, deck / "in.dynamics")
        result[kind] = dict(
            export=digest(dest / "export.json"),
            native=record["native"],
            native_bytes=sum((deck / p).stat().st_size for p in record["native"]),
            charge=spec["charge_sum"],
            subnetwork=sub,
            inferences=record["inferences"],
            inference_batches=record["inference_batches"],
            atoms=spec["atoms"],
            molecules=spec["molecules"],
            templates=spec["templates"],
            types=spec["exported_types"],
            seconds=elapsed,
            dynamics=digest(dynamics),
        )
        print(
            kind,
            elapsed,
            sub["retained"],
            len(record["native"]),
            result[kind]["native_bytes"],
            flush=True,
        )
    if set(result) == set(CASES):
        if (
            result["compact"]["native"]["system.data"]
            != result["cloud"]["native"]["system.data"]
        ):
            raise ValueError("Spline settings changed the exported sites")
        values = {}
        for kind in CASES:
            rows = frames.sites(
                mp.io.read_lammps_data(out / "decks" / kind / "system.data", atom_style="full")
            )
            np.testing.assert_array_equal(rows[:, 0], np.arange(1, 7801))
            values[kind] = rows
        for kind in CASES:
            np.testing.assert_array_equal(
                values[kind][:, [0, 1, 4, 5, 6]], values["point"][:, [0, 1, 4, 5, 6]]
            )
        np.testing.assert_allclose(
            values["point"][:, 3], values["cloud"][:, 3], rtol=0, atol=1e-10
        )
        if np.max(abs(values["effective"][:, 3] - values["point"][:, 3])) <= 1e-6:
            raise ValueError("Readouts accidentally identical")
        marker = out / "exports.json"
        if marker.exists():
            existing = read(marker)
            for k, v in result.items():
                if {**v, "seconds": existing[k]["seconds"]} != existing[k]:
                    raise ValueError("Records changed")
        else:
            save_json(result, marker)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("examples", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    create(args.root, args.examples, args.root / "shards")
