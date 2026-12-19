"""Copy only the runtime, two frozen weight sets, examples and engineering source.

The pinned MolPy runtime must have been built and checked before staging.
A complete checksum list and a second rsync comparison guard publication.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import harness as h


def files(root, prefix=""):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Missing or linked directory {root}")
    paths = {}
    for p in sorted(root.rglob("*")):
        name = p.relative_to(root).as_posix()
        if p.is_symlink() or set(name) & set("\n\r\\"):
            raise ValueError(f"Unsupported path {p}")
        if p.is_file():
            paths[prefix + name] = p
    return paths


def sync(staging, dest, *, check=False):
    """Publish a complete tree by checksum. A dry pass must report no differences."""
    flags = ["--dry-run", "--itemize-changes"] if check else []
    result = subprocess.run(
        ["rsync", "-rltcp", *flags, "--", str(staging) + "/", str(dest) + "/"],
        capture_output=True,
        text=True,
        check=True,
    )
    if check and result.stdout:
        raise ValueError("Incomplete release copy " + result.stdout[:500])


def stage(args):
    # The benchmark setup verifies the entire r2 research kit including its
    # examples. It also authenticates the selected native runtime before import.
    h.setup(args)
    from molzoo.general_ff import assets
    from molzoo.general_ff.validation import publish, require

    require(
        h.sha(args.runtime / "SHA256SUMS") == assets.NATIVE_RUNTIME_LIST,
        "Expected the native engineering build of MolPy",
    )
    root = args.out
    require(not root.exists() and not root.is_symlink(), "Use a new directory")
    source = args.src / "molzoo"
    classical = args.kit / h.CLASSICAL
    compact = args.kit / h.COMPACT
    inputs = {
        "LICENSE": classical / "LICENSE",
        "README.md": h.HERE / "USAGE.md",
        "ff.py": h.HERE / "ff.py",
        "quickcheck.py": h.HERE / "quickcheck.py",
        "requirements.txt": h.HERE / "requirements.txt",
        "src/molzoo/__init__.py": source / "__init__.py",
    }
    for name, path in files(source / "general_ff", "src/molzoo/general_ff/").items():
        if path.suffix == ".py":
            inputs[name] = path
    inputs.update(files(classical / "models", h.CLASSICAL + "/models/"))
    inputs.update(files(classical / "examples", h.CLASSICAL + "/examples/"))
    inputs.update(files(compact / "weights", h.COMPACT + "/weights/"))
    runtime = files(args.runtime)
    expected = {s.split("  ", 1)[1] for s in (args.runtime / "SHA256SUMS").read_text().splitlines()}
    require(runtime.keys() == expected | {"SHA256SUMS"}, "Unexpected files in MolPy distribution")
    inputs.update({h.RUNTIME + "/" + k: p for k, p in runtime.items()})
    with publish(root) as dest:
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            tree = Path(work)
            for name, p in inputs.items():
                require(p.is_file() and not p.is_symlink(), f"Missing or linked input {p}")
                dst = tree / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(p.read_bytes())
                dst.chmod(0o755 if p.suffix == ".so" else 0o644)
            counts = assets.verify(tree)
            require(h.fingerprint(args) == args.fingerprint, "Source changed during staging")
            manifest = "".join(f"{h.sha(tree / name)}  {name}\n" for name in sorted(inputs))
            (tree / "SHA256SUMS").write_text(manifest)
            tree.chmod(0o755)
            sync(tree, dest)
            sync(tree, dest, check=True)
            require(
                files(dest).keys() == inputs.keys() | {"SHA256SUMS"}, "Unexpected release files"
            )
        subprocess.run(
            [sys.executable, "-ISB", dest / "ff.py", "verify"], check=True, capture_output=True
        )
        count = len(inputs) + 1
        size = sum(p.stat().st_size for p in files(dest).values())
        report = dict(
            files=count,
            bytes=size,
            assets=counts,
            sha256=h.sha(dest / "SHA256SUMS"),
            engineering_sha256=args.fingerprint["engineering_sha256"],
            runtime_sha256=args.fingerprint["runtime_manifest_sha256"],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--src", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out = Path(os.path.abspath(args.out))
    print(json.dumps(stage(args), sort_keys=True))


if __name__ == "__main__":
    main()
