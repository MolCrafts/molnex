"""One offline entry point for the validated MolNex static LAMMPS exports.

Use the explicit electrostatic flags in a request. Only native inputs go in
native/. The audit trail, mapping and parameters are separate. No engine is
started here and no model checkpoint is copied into either output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

FULL = "lammps-real-full-charge-v1"
TABLE = "lammps-real-fixed-table-v1"
BENT = "lammps-bent-xh2-electrostatics-v1"
RESPONSE = "molnex-neutral-response-1"
SPHERICAL = "molnex-neutral-penetration-1"
B5 = "dfb7eb9dba28ca47025874c2dea3e5cb7c5c18752d48ddbaafa2f462bd1e2659"
ALPHA = "5456421a81d8f0c69233416baa1fcc0ddec6d727914b761970150256ca5252ad"
MEDIUM = ("b8m", "b8m-physical")
B8M = "f66d19545377b842c7613506c39c506950915bcabb87c4c3d4615696128f3298"
MANIFEST = {
    "b7s": "c575f2d9cc6f210d27b3c02d9ed67e169740facaa4e7b8119961448a646c5b95",
    "b7e": "7298cc4c7514a45e2f31756ab5668b92c11362cf3aab37aac8b9891e5219b895",
}
BASE_FILES = ("system.in", "system.data", "system.in.init", "system.in.settings")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(items):
    data = {}
    for key, value in items:
        if key in data:
            raise ValueError(f"Duplicate key {key}")
        data[key] = value
    return data


def choose(spec, model, *, has_input=False, compact=False):
    """Determine the tested physical form. Do not silently coerce a request."""
    if not isinstance(spec, dict) or model not in ("b5all", "b7s", "b7e", *MEDIUM):
        raise ValueError("Expected a JSON object and a supported model")
    profile = spec.get("profile")
    flags = spec.get("electrostatics")
    if (
        not isinstance(flags, dict)
        or set(flags) != {"permanent_rank", "polarization", "penetration"}
        or type(flags["permanent_rank"]) is not int
        or flags["permanent_rank"] not in (0, 1, 2)
        or type(flags["polarization"]) is not bool
        or type(flags["penetration"]) is not bool
    ):
        raise ValueError(
            "Explicit integer permanent_rank and boolean polarization / penetration are required"
        )
    rank = flags["permanent_rank"]
    polar = flags["polarization"]
    cloud = flags["penetration"]
    if compact and (profile != FULL or not cloud):
        raise ValueError("--compact requires a periodic penetration request")
    if profile == TABLE:
        if model not in MEDIUM or has_input or rank or polar or cloud:
            raise ValueError("A standalone table takes mapped Medium monopoles only")
        return "charge_table"
    if model in MANIFEST and (profile != FULL or rank or polar or cloud):
        raise ValueError("B7 effective charges require an inherited system with advanced terms off")
    if model == "b8m" and profile != FULL:
        raise ValueError("Use b8m-physical for supported nonperiodic components")
    if profile == FULL:
        if not has_input:
            raise ValueError("Supply --input with the system.data and system.in files")
        if spec.get("mode") != "direct" or spec.get("interactions") != ["electrostatics"]:
            raise ValueError("Use direct electrostatics in this interface")
        if rank or polar:
            raise ValueError(
                "The periodic export supports rank zero with optional charge penetration"
            )
        return "periodic_cloud" if cloud else "fixed"
    if has_input:
        raise ValueError("Cluster requests contain their own coordinates. Do not supply --input")
    if profile == BENT and not cloud:
        return "bent"
    if profile == RESPONSE and rank == 0 and not cloud:
        return "response"
    if profile == SPHERICAL and rank == 0 and not polar:
        return "spherical"
    raise ValueError("Unsupported electrostatic profile or interaction combination")


@contextmanager
def scripts():
    root = Path(__file__).resolve().parent
    paths = [
        str(root / p)
        for p in ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")
    ]
    sys.path[:0] = paths
    try:
        yield
    finally:
        for path in paths:
            sys.path.remove(path)


def checkpoint(weights, model):
    if model in MEDIUM:
        folder = weights / "b8m"
        if digest(folder / "manifest.json") != B8M:
            raise ValueError("Unrecognized Medium manifest")
        return folder
    if model in MANIFEST:
        folder = weights / model
        if digest(folder / "manifest.json") != MANIFEST[model]:
            raise ValueError("Unrecognized B7 weight manifest")
        return folder
    if model != "b5all":
        raise ValueError("Unknown checkpoint")
    path = weights / model / "model.pt"
    if digest(path) != B5:
        raise ValueError("Unrecognized physical parent")
    return path


def render(variant, spec, request, parent, dest, source, weights, compact):
    if variant == "fixed":
        from parameterize import build

        return build(source, request, parent, dest)
    if variant == "periodic_cloud":
        from periodic_cloud import export

        return export(source, request, parent, dest, compact=compact)
    if variant == "bent":
        from native_moments import export

        return export(spec, parent, dest)
    if variant == "response":
        from response_native import export

        head = None
        if spec["electrostatics"]["polarization"]:
            head = weights / "response.pt"
            if digest(head) != ALPHA:
                raise ValueError("Unrecognized response head")
        return export(spec, parent, dest, optional=head)
    if variant == "spherical":
        from native_spherical import export

        return export(spec, parent, dest)
    raise ValueError("Unknown export")


def dependencies(record, variant):
    names = record["engine_files"] if variant != "fixed" else list(BASE_FILES)
    if not isinstance(names, (list, dict)) or len(set(names)) != len(names):
        raise ValueError("Invalid native dependency list")
    hashes = names if isinstance(names, dict) else record["files"]
    expected = (
        set(BASE_FILES) if variant in ("fixed", "periodic_cloud") else {"system.data", "system.in"}
    )
    if variant == "charge_table":
        expected = {"charges.in"}
    elif variant == "periodic_cloud":
        count = record["exported_types"]
        expected.update(
            f"tables/{i}-{j}.table" for i in range(1, count + 1) for j in range(i, count + 1)
        )
    elif variant != "fixed" and ("system.key" in names or "system.prm" in names):
        expected.update(("system.key", "system.prm"))
    if set(names) != expected or any(not re.fullmatch(r"[0-9a-f]{64}", hashes[n]) for n in names):
        raise ValueError("Incomplete or unexpected runtime dependencies")
    return {k: hashes[k] for k in sorted(names)}


def build_system(request, weights, model, out, *, source=None, compact=False):
    """Produce a clean native directory and its provenance as an atomic export."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    raw = request.read_bytes()
    spec = json.loads(raw, object_pairs_hook=unique)
    variant = choose(spec, model, has_input=source is not None, compact=compact)
    parent = checkpoint(weights, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "system"
        native = stage / "native"
        native.mkdir(parents=True)
        records = stage / "records"
        frozen = Path(tmp) / "input.json"
        frozen.write_bytes(raw)
        with scripts():
            if variant == "charge_table":
                from medium.charge_table import emit

                record = emit(frozen, spec, parent, records, model, B8M)
            elif model in MEDIUM:
                from medium.deploy import export

                record = export(
                    source,
                    frozen,
                    spec,
                    parent,
                    records,
                    model=model,
                    compact=compact,
                    expected_hash=B8M,
                )
            else:
                record = render(variant, spec, frozen, parent, records, source, weights, compact)
        files = dependencies(record, variant)
        for name, h in files.items():
            src = records / name
            if not src.is_file() or src.is_symlink() or digest(src) != h:
                raise ValueError(f"Invalid engine file {name}")
            target = native / name
            target.parent.mkdir(exist_ok=True, parents=True)
            src.rename(target)
        # Paths in the exporter manifest are relative to its original directory.
        # The native map below identifies each moved file unambiguously.
        subset = record.get("subnetwork")
        if model in MEDIUM and (not subset or subset["arm"] != "b8m" or subset["manifest"] != B8M):
            raise ValueError("Medium weights changed during export")
        if model in MANIFEST and (
            not subset or subset["manifest"] != MANIFEST[model] or subset["arm"] != model
        ):
            raise ValueError("Wrong element selection")
        report = dict(
            version=1,
            engine="LAMMPS 22 Jul 2025 Update 4",
            profile=spec["profile"],
            model=model,
            variant=variant,
            flags=spec["electrostatics"],
            compact=compact,
            scope={
                FULL: "inherited system",
                TABLE: "charge include for specified atom IDs only",
            }.get(spec["profile"], "nonperiodic electrostatics component only"),
            request=digest(frozen),
            weight_manifest=B8M if model in MEDIUM else MANIFEST.get(model),
            physical_parent=B5,
            learned_response=record.get("response"),
            subnetwork=subset,
            molecules=record.get("molecules", len(spec.get("components", []))),
            inferences=record.get("inferences", record.get("templates")),
            native=files,
            records={k.name: digest(k) for k in sorted(records.iterdir()) if k.is_file()},
        )
        if not report["inferences"] or not report["molecules"]:
            raise ValueError("Missing molecule counts")
        if model in MEDIUM:
            batches = record["inference_batches"]
            if not 1 <= batches <= report["inferences"]:
                raise ValueError("Invalid batch count")
            report["inference_batches"] = batches
        (stage / "export.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        os.rename(stage, out)
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", required=True, choices=["b5all", "b7s", "b7e", *MEDIUM])
    p.add_argument("--input", type=Path, help="Existing system directory, for a full system")
    p.add_argument(
        "--weights", type=Path, default=Path(__file__).resolve().parent.parent / "weights"
    )
    p.add_argument("--compact", action="store_true")
    args = p.parse_args()
    import torch

    torch.set_num_threads(1)
    try:
        report = build_system(
            args.request,
            args.weights,
            args.model,
            args.output,
            source=args.input,
            compact=args.compact,
        )
    except (ValueError, OSError) as e:
        p.error(str(e))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"subnetwork", "native", "records"}},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
