"""Assemble portable, independently verifiable archives from an audited release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

PRIVATE = re.compile(
    rb"/(?:mdata|tmp|root|mnt/data)/|BEGIN [A-Z ]*PRIVATE KEY|Bearer [a-zA-Z0-9._-]{15,}"
)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Bundle:
    """Store relative paths only. All extraction names are checked before writing."""

    def __init__(self):
        self.items = {}

    def add(self, name, src, expected=None):
        name = str(name)
        path = PurePosixPath(name)
        if (
            not name
            or str(path) != name
            or path.is_absolute()
            or ".." in path.parts
            or not re.fullmatch(r"[A-Za-z0-9_+./-]+", name)
            or name in (".", "SHA256SUMS")
            or name in self.items
        ):
            raise ValueError(f"Invalid or duplicate entry {name}")
        if isinstance(src, Path):
            if not src.is_file() or src.is_symlink():
                raise ValueError(f"Expected a regular file for {name}")
        elif not isinstance(src, bytes):
            raise TypeError(name)
        self.items[name] = (src, expected)

    def tree(self, root, prefix="", extensions=None):
        if not root.is_dir() or root.is_symlink():
            raise ValueError(root)
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            if not p.is_file() or p.suffix == ".pyc" or (extensions and p.suffix not in extensions):
                continue
            self.add(PurePosixPath(prefix) / rel, p)

    @staticmethod
    def member(z, name, data):
        info = zipfile.ZipInfo(name, (2026, 12, 12, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        z.writestr(
            info,
            data,
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=2 if name.endswith(".pt") else 6,
        )

    def write(self, output):
        if not self.items:
            raise ValueError("Empty archive")
        output.parent.mkdir(parents=True, exist_ok=True)
        hashes = {}
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            f = Path(tmp) / "data.zip"
            with zipfile.ZipFile(f, "x") as z:
                for name, (src, h) in sorted(self.items.items()):
                    data = src if isinstance(src, bytes) else src.read_bytes()
                    if not name.endswith(".pt") and PRIVATE.search(data):
                        raise ValueError(f"Private path or credential in {name}")
                    hashes[name] = hashlib.sha256(data).hexdigest()
                    if h is not None and hashes[name] != h:
                        raise ValueError(f"Release mismatch for {name}")
                    self.member(z, name, data)
                checksum = "".join(f"{v}  {k}\n" for k, v in hashes.items()).encode()
                self.member(z, "SHA256SUMS", checksum)
            with zipfile.ZipFile(f) as z:
                if z.namelist() != [*hashes, "SHA256SUMS"] or z.read("SHA256SUMS") != checksum:
                    raise ValueError("Archive manifest mismatch")
                for k, v in hashes.items():
                    with z.open(k) as member:
                        if hashlib.file_digest(member, "sha256").hexdigest() != v:
                            raise ValueError(k)
            os.replace(f, output)
        print(output.name, len(self.items), output.stat().st_size, digest(output))


HCNO = Path(__file__).with_name("HCNO.md").read_text(encoding="utf-8")

NATIVE = Path(__file__).with_name("NATIVE.md").read_text(encoding="utf-8")


def check_release(study, kit):
    frozen = read(study / "analysis/frozen.json")
    manifest = kit / "weights/b8m/manifest.json"
    if (
        digest(manifest) != frozen["manifest"]
        or frozen["manifest"] not in (kit / "src/export_system.py").read_text()
    ):
        raise ValueError("Wrong manifest pin")
    files = read(manifest)["files"]
    if len(files) != 19 or any(
        digest(manifest.parent / k) != v["sha256"] for k, v in files.items()
    ):
        raise ValueError("Incomplete released shards")
    catalogue = read(kit / "proof/catalogue.json")
    engine = read(kit / "proof/engine.json")["results"]
    if len(catalogue) != 15 or len(engine) != 11:
        raise ValueError("Incomplete release")
    for name, meta in catalogue.items():
        proof = read(kit / "proof" / (name + ".json"))
        if proof["weight_manifest"] != frozen["manifest"] or (meta["kind"] == "table") != (
            name not in engine
        ):
            raise ValueError(name)
        if name in engine and engine[name]["inputs"] != proof["native"]:
            raise ValueError(f"Engine receipt mismatch for {name}")
    return catalogue


def native(study, kit, files):
    b = Bundle()
    b.add("README.md", NATIVE.encode())
    b.add("LICENSE", kit / "LICENSE")
    b.add("engine.json", kit / "proof/engine.json")
    for name, meta in check_release(study, kit).items():
        proof = kit / "proof" / (name + ".json")
        receipt = read(proof)
        if receipt != read(files / name / "export.json"):
            raise ValueError("Wrong example " + name)
        b.add(name + "/export.json", proof)
        for section in ("native", "records"):
            for f, h in receipt[section].items():
                b.add(f"{name}/{section}/{f}", files / name / section / f, h)
        if meta["kind"] == "system":
            deck = study / "periodic/decks" / name
            for f, h in receipt["native"].items():
                if digest(deck / f) != h:
                    raise ValueError(f"Different dynamics inputs in {name}/{f}")
            b.add(name + "/native/in.dynamics", deck / "in.dynamics")
        if name.startswith("box-table-"):
            mode = name.removeprefix("box-table-")
            results = study / "table/native-check"
            original = read(results / "verification.json")["parent"]
            ref = read(kit / "proof" / (mode + ".json"))["native"]
            for f in ("system.data", "system.in.init", "system.in.settings"):
                b.add(
                    name + "/native/" + f,
                    kit / "examples/box" / f,
                    original if f == "system.data" else ref[f],
                )
            b.add(name + "/native/in.compare", results / mode / "include/in.compare")
    b.add("table-verification.json", study / "table/native-check/verification.json")
    return b


def medium(study, kit):
    check_release(study, kit)
    b = Bundle()
    b.tree(kit)
    b.add("README.md", Path(__file__).with_name("README.md"))
    return b


def hcno(study, kit, selected):
    check_release(study, kit)
    b = Bundle()
    proof = read(kit / "proof/box-table-effective.json")
    plan = read(selected / "selection.json")
    if (
        plan["profile"] != "effective"
        or plan["elements"] != [1, 6, 7, 8]
        or plan["retained"] != 20445184
        or len(plan["selected"]) != 6
        or plan["selected"] != proof["subnetwork"]["used"]
    ):
        raise ValueError("Different element or profile selection")
    b.add("README.md", HCNO.encode())
    b.add("LICENSE", kit / "LICENSE")
    b.tree(kit / "src", "src", {".py"})
    b.add("weights/selection.json", selected / "selection.json")
    for f, h in plan["selected"].items():
        b.add("weights/b8m/" + f, selected / "b8m" / f, h)
    for f in ("manifest.json", "manifest.sha256"):
        b.add("weights/b8m/" + f, selected / "b8m" / f, digest(kit / "weights/b8m" / f))
    b.tree(kit / "examples/box", "examples/box")
    for name in (
        "examples/box-table.json",
        "examples/box.json",
        "proof/effective.json",
        "proof/box-table-effective.json",
    ):
        b.add(name, kit / name)
    return b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("medium", "hcno", "native"))
    for k in ("study", "kit", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--examples", type=Path)
    p.add_argument("--selected", type=Path)
    a = p.parse_args()
    if a.mode == "medium":
        b = medium(a.study, a.kit)
    elif a.mode == "hcno" and a.selected:
        b = hcno(a.study, a.kit, a.selected)
    elif a.mode == "native" and a.examples:
        b = native(a.study, a.kit, a.examples)
    else:
        p.error("Supply --examples for native or --selected for hcno")
    if a.mode != "native":
        b.add("RESULTS.md", Path(__file__).with_name("RESULTS.md"))
    b.write(a.output)


if __name__ == "__main__":
    main()
