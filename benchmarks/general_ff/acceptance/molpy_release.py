"""Rebuild the directory distributions from immutable inputs and current MolPy code."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ROSTER = "928d2a9bc6654a608004a19e5b2eb07fead0b2b9b9f2dfe91ef390ee83a1baf0"
RUNTIME = "molpy-runtime"
BINARY = "molpy/_core.abi3.so"
ABI = "cp312-abi3-manylinux_2_35_x86_64"
COMPACT = "general-ff-compact-v2"
CLASSICAL = "general-ff-classical"
PROGRAM = {
    COMPACT: ("effective_point", "entry.py", "compact_ff.py"),
    CLASSICAL: ("bonded_profiles", "classical_ff.py", "classical_ff.py"),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_verified(path, expected):
    blob = path.read_bytes()
    require(sha(blob) == expected, f"Different registered input {path}")
    return blob


def safe_files(root):
    """Index regular files, rejecting symlinks and ambiguous checksum lines."""
    require(root.is_dir() and not root.is_symlink(), "Missing or linked directory")
    paths = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        require(
            not path.is_symlink() and not set(name).intersection("\\\n\r"),
            "Invalid path " + name,
        )
        if not path.is_dir():
            require(path.is_file(), "Unexpected file " + name)
            paths[name] = path
    return paths


def check_payload(root):
    """Require a complete, consistent manifest and checksum list."""
    from compact_delivery.release import encode

    files = safe_files(root)
    indices = {"manifest.json", "SHA256SUMS"}
    require(indices <= files.keys(), "Missing delivery checksums")
    stamps = {name: sha(p.read_bytes()) for name, p in files.items() if name not in indices}
    manifest = files["manifest.json"].read_bytes()
    require(stamps and manifest == encode({"files": stamps}), "Changed delivery payload")
    keys = {**stamps, "manifest.json": sha(manifest)}
    checks = "".join(f"{keys[k]}  {k}\n" for k in sorted(keys)).encode()
    require(checks == files["SHA256SUMS"].read_bytes(), "Changed checksum list")
    return stamps


def wheel_records(metadata):
    """Read the installed distribution's hashes before selecting any source files."""
    record = metadata / "RECORD"
    require(record.is_file() and not record.is_symlink(), "Missing wheel RECORD")
    entries = {}
    with record.open(encoding="utf8", newline="") as stream:
        for path, stamp, size in csv.reader(stream, strict=True):
            require(path not in entries, "Duplicate wheel entry " + path)
            entries[path] = (stamp, size)
    return entries


def runtime(site, dest, *, verified=None):
    """Stage MolPy alone, retaining its original license and Python metadata."""
    from compact_delivery.release import encode

    require(not site.is_symlink(), "Linked MolPy installation")
    site = site.resolve(strict=True)
    (metadata,) = site.glob("molcrafts_molpy-*.dist-info")
    require(
        not metadata.is_symlink() and not dest.exists() and not dest.is_symlink(),
        "Unsafe runtime path",
    )
    files = {
        "molpy/" + k: p
        for k, p in safe_files(site / "molpy").items()
        if "__pycache__" not in p.parts and p.suffix in {".py", ".pyi", ".typed", ".so", ".xml"}
    }
    for key in ("METADATA", "WHEEL", "licenses/LICENSE"):
        path = metadata / key
        require(path.resolve() == path and path.is_file(), "Missing MolPy distribution metadata")
        files[path.relative_to(site).as_posix()] = path
    require(
        {key for key in files if key.endswith(".so")} == {BINARY}
        and "molpy/py.typed" in files
        and "molpy/__init__.py" in files
        and "Tag: " + ABI in (metadata / "WHEEL").read_text().splitlines()
        and files[BINARY].read_bytes().startswith(b"\x7fELF"),
        "Expected the matching MolPy native build",
    )
    # An installed distribution is bound by RECORD. When copying the checked
    # staging tree, use the previously registered full payload instead.
    if verified is None:
        entries = wheel_records(metadata)
        required = {
            k
            for k in entries
            if k.startswith("molpy/")
            and "__pycache__" not in Path(k).parts
            and Path(k).suffix in {".py", ".pyi", ".typed", ".so", ".xml"}
        }
        require(
            required == {k for k in files if k.startswith("molpy/")},
            "MolPy files differ from wheel",
        )
    else:
        require(check_payload(site) == verified, "Changed staged MolPy")
    stamps = {}
    for k, p in files.items():
        data = p.read_bytes()
        require(
            not any(v in data for v in (b"/tmp/", b"/mdata/", b"/home/", b"/root/", b"/mnt/")),
            "Build path in " + k,
        )
        stamps[k] = sha(data)
        if verified is None:
            code = base64.urlsafe_b64encode(bytes.fromhex(stamps[k])).decode().rstrip("=")
            require(entries.get(k) == ("sha256=" + code, str(len(data))), "Changed wheel file " + k)
    if verified is not None:
        require(stamps == verified, "Unexpected runtime contents")
    dest.mkdir()
    subprocess.run(
        [
            "rsync",
            "-rcp",
            "--from0",
            "--files-from=-",
            "--chmod=D755,F644",
            "--",
            str(site) + "/",
            str(dest) + "/",
        ],
        input=b"".join(os.fsencode(k) + b"\0" for k in sorted(files)),
        check=True,
    )
    (dest / BINARY).chmod(0o755)
    body = encode(dict(files=stamps))
    (dest / "manifest.json").write_bytes(body)
    keys = {**stamps, "manifest.json": sha(body)}
    (dest / "SHA256SUMS").write_bytes("".join(f"{keys[k]}  {k}\n" for k in sorted(keys)).encode())
    require(check_payload(dest) == stamps, "Wrong MolPy replica")
    print(RUNTIME, len(stamps), sha(body), flush=True)


def sources(name, roster, origin, separated):
    """Only weights, example requests and the license may come from an old kit."""
    files = {
        key: read_verified(
            separated if key == "models/separated.json" else origin / name / key, token
        )
        for key, token in roster["frozen"].items()
    }
    for path in roster["sources"]:
        files["src/" + path] = (BENCH / path).read_bytes()
    folder, src, dest = PROGRAM[name]
    files[dest] = (BENCH / folder / src).read_bytes()
    files["README.md"] = (BENCH / folder / "README.md").read_bytes()
    files["requirements.txt"] = (BENCH / "compact_delivery/requirements.txt").read_bytes()
    return files


def generate(root, libs):
    """Run only the copied public compiler against its own tables and examples."""
    sys.path[:0] = [str(root), *map(str, libs)]
    for module in ("rdkit", "molnex"):
        require(importlib.util.find_spec(module) is None, "Not isolated from " + module)
    import compact_ff as cli
    import molpy as mp

    require(Path(cli.__file__).resolve().parent == root, "Wrong compiler")
    require(Path(mp.__file__).resolve().parent == libs[0] / "molpy", "Wrong MolPy")
    require(
        hasattr(mp.Box, "covalent_violations")
        and hasattr(mp.Box, "covalent_ratio_bounds")
        and hasattr(mp.Box, "pair_distance_bounds")
        and hasattr(mp.Atomistic, "covalent_radii")
        and hasattr(mp.Atomistic, "assign_connectivity")
        and hasattr(mp.core.AtomMap, "assign")
        and hasattr(mp.core.AtomPartition, "averaging_matrix")
        and hasattr(mp.Atomistic, "clear_atom_property")
        and hasattr(mp.perceive, "perceive_explicit_valences")
        and hasattr(mp.perceive, "perceive_symmetry_ranks")
        and hasattr(mp.perceive, "perceive_connectivity_by_count")
        and hasattr(mp.ff.typifier, "SmartsTypifier")
        and hasattr(mp.ff.charge.SlaterShells, "valence")
        and hasattr(mp.ff.charge.SlaterShells, "core_charges")
        and hasattr(mp.ff.charge, "molecular_dipoles")
        and hasattr(mp.ff.charge, "MultipoleFrames")
        and hasattr(mp.op, "center_points")
        and hasattr(mp.op, "radial_frames")
        and hasattr(mp.builder.SurfaceGrid, "shell"),
        "Missing MolPy geometry support",
    )
    require(hasattr(mp.core.keys, "TINKER_TYPE"), "MolPy needs Tinker Types support")
    examples = root / "examples"
    requests = sorted(examples.glob("*/topology.json"))
    require(len(requests) == 12, "Expected twelve topology requests")
    decks = 0
    with tempfile.TemporaryDirectory() as tmp:
        for source in requests:
            folder = source.parent
            variant, _, motion = folder.name.split("-")
            model = Path(tmp, folder.name)
            table = folder / "table"
            for command in ("slice", "infer"):
                cli.run(
                    argparse.Namespace(
                        command=command,
                        topology=source,
                        subset=model,
                        variant=variant,
                        motion=motion,
                        out=model if command == "slice" else table,
                    )
                )
            for switch in ["off"] if motion == "off" else ["off", "on"]:
                cli.run(
                    argparse.Namespace(
                        command="render",
                        geometry=examples / "poses.json",
                        table=table,
                        motion=switch,
                        out=folder / switch,
                    )
                )
                decks += 1
    require(decks == 20, "Incomplete example generation")
    require("rdkit" not in sys.modules and "molnex" not in sys.modules, "Undeclared dependency")


def stage(args):
    from acceptance.release import sync

    sources_spec = json.loads(read_verified(HERE / "molpy_files.json", ROSTER))
    require(sources_spec.keys() == PROGRAM.keys(), "Unregistered kit")
    require(not any((args.out / name).exists() for name in PROGRAM), "Stage in a new directory")
    args.out.mkdir(parents=True, exist_ok=True)
    runtime(args.libs[0], args.out / RUNTIME)
    libs = [args.out / RUNTIME, *args.libs[1:]]
    for name in PROGRAM:
        files = sources(name, sources_spec[name], args.origin, args.separated)
        if name == COMPACT:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp).resolve()
                for key, data in files.items():
                    target = path / key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                subprocess.run(
                    [
                        sys.executable,
                        "-ISBu",
                        str(Path(__file__).resolve()),
                        "examples",
                        str(path),
                        *[str(d.resolve(strict=True)) for d in libs],
                    ],
                    check=True,
                    cwd=tmp,
                    env={**os.environ, "PYTHONPATH": ""},
                )
                for target in sorted((path / "examples").rglob("*")):
                    if target.is_file():
                        key = target.relative_to(path).as_posix()
                        require(
                            key not in files or files[key] == target.read_bytes(),
                            "Request changed",
                        )
                        files[key] = target.read_bytes()
        print(name, "staging", flush=True)
        sync(files, name, args.out)
        check_payload(args.out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    child = sub.add_parser("examples")
    child.add_argument("root", type=Path)
    parent = sub.add_parser("stage")
    for key in ("origin", "separated", "out"):
        parent.add_argument(key, type=Path)
    for mode in (child, parent):
        mode.add_argument("libs", type=Path, nargs="+")
    a = parser.parse_args()
    if a.command == "examples":
        generate(a.root, a.libs)
    else:
        stage(a)


if __name__ == "__main__":
    main()
