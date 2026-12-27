"""Stage 27's ablation with literal signed protocol and data hashes."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

from cross_domain.stage import BASE, checked_patch
from generalization.joining import GEOMETRY
from nonbonded.identity import digest, read, save

PATCH = "161a6db35e75ebf0512d9b5b945fe58bdca22991ef63fd9175f1b72308b724cb"
PROTOCOL = "2de82a98a8fba8824034e605e7af6532defe206d0da9d709478d61e4035696bd"
SPEC = "175afcb5e357b61c51b75763f992e8b71fb086224191031d4ae4d5808166faa5"
QUANTUM = "f063851715cc05962a4ac92bb293f497cf2173d57ad43163dcffb69548b84ceb"


def compile_profile(folder, manifest):
    if not re.fullmatch("[0-9a-f]{64}", manifest):
        raise ValueError("Expected SHA-256")
    src = Path(__file__).resolve().parents[1] / "nonbonded"
    delta = Path(__file__).resolve().with_name("profile.patch")
    patch = checked_patch(delta, PATCH)
    if any(digest(src / (k + ".py")) != v for k, v in BASE.items()):
        raise ValueError("Changed solver source")
    folder.mkdir(parents=True, exist_ok=False)
    for k in BASE:
        shutil.copyfile(src / (k + ".py"), folder / (k + ".py"))
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        input=patch,
        cwd=folder,
        check=True,
    )
    path = folder / "packing.py"
    body = path.read_text()
    for token, pin in (("@PROTOCOL@", PROTOCOL), ("@MANIFEST@", manifest)):
        if body.count(token) != 1:
            raise ValueError("Ambiguous signature in solver")
        body = body.replace(token, pin)
    path.write_text(body)
    files = {p.stem: digest(p) for p in folder.iterdir()}
    if set(files) != set(BASE) or {k for k in files if files[k] == BASE[k]} != {"identity"}:
        raise ValueError("Incomplete patch")
    return dict(
        code=files,
        base=BASE,
        patch=PATCH,
        protocol=PROTOCOL,
        spec=SPEC,
        quantum=QUANTUM,
        data=manifest,
    )


def stage(root, manifest):
    ev = root / "evidence"
    for book, expected in (("training", PROTOCOL), ("acceptance", SPEC), ("quantum", QUANTUM)):
        if digest(ev / (book + ".md")) != expected:
            raise ValueError("Changed protocol " + book)
    m = read(root / "cache/fitting.json", manifest)
    if (
        m["inputs"] != GEOMETRY
        or digest(root / "cache/fitting.npz") != m["arrays"]
        or digest(root / "qm/manifest.json") != m["qm"]
        or set(m["parts"]) != {"fit", "dev"}
        or m["stats"]["fit"]["frames"] != 204122
        or m["stats"]["dev"]["frames"] != 22760
    ):
        raise ValueError("Wrong sample")
    path = root / "results"
    path.mkdir(exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("Cannot reuse a previous output")
    result = compile_profile(root / "src/nonbonded", manifest)
    print(save(ev / "profile.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manifest")
    a = p.parse_args()
    stage(a.root, a.manifest)
