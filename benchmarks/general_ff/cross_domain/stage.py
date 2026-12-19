"""Build the independent run tree from frozen v25 code and a reviewed v26 source diff."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

from nonbonded.identity import digest, save

BASE = {
    "kernel": "068a7ba9112e22514b06b60ae594736a4ee5fb1e612f3b8dbc411fa79e3355fd",
    "oracle": "e5ac43154c36feee0ea543427398ca04227bebf639591742e483b92bbf02b4dd",
    "packing": "f68112db30a3ed96cfcc915d3df0bbfe6ab3c71ad4e18890181a15fcad57007b",
    "identity": "88b0b2068945d46069a0737a6e14d779a3a8ad08bcca7b2ffb61bbe6a6771a0d",
    "preflight": "616d5cd3cb04b9126c36a9978d1b5dc5e9241d8c6f3a052e00535a1353e43e23",
    "fit": "62b669275c2a42a66e76b39d5ebf9d07bfa947c87f3d1fdeaa9df7ddcfa0aaa2",
    "launch": "186d6c349ba3d1558a2e5392a576b2e82f35c347adb70df9b515acb8daf012a0",
}
PATCH = "b9497e48835acdcb0e5e96fff8113672ab35c274a346c99f2046fead7a10a03c"


def checked_patch(path, expected):
    """Restore the unified diff context marker before verifying the signed bytes."""
    raw = b"".join(
        b" \n" if line == b"\n" else line for line in path.read_bytes().splitlines(keepends=True)
    )
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Changed profile patch")
    return raw


def compile_profile(folder):
    src = Path(__file__).resolve().parents[1] / "nonbonded"
    delta = Path(__file__).resolve().with_name("profile.patch")
    patch = checked_patch(delta, PATCH)
    if any(digest(src / (k + ".py")) != v for k, v in BASE.items()):
        raise ValueError("Changed profile or base")
    folder.mkdir(parents=True, exist_ok=False)
    for k in BASE:
        shutil.copyfile(src / (k + ".py"), folder / (k + ".py"))
    subprocess.run(
        ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
        input=patch,
        cwd=folder,
        check=True,
    )
    files = {p.stem: digest(p) for p in folder.iterdir()}
    if set(files) != set(BASE) or {k for k in files if files[k] != BASE[k]} != {
        "kernel",
        "packing",
        "oracle",
        "fit",
    }:
        raise ValueError("Incomplete patch")
    return dict(code=files, base=BASE, patch=PATCH)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    (root / "results").mkdir(parents=True, exist_ok=True)
    result = compile_profile(root / "src/nonbonded")
    print(save(root / "evidence/profile.json", result))
