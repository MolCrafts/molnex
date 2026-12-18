"""Update the checked 57 CPU distribution with a strictly rank-matched short-range readout."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from cluster_transfer import data
from native_rank import selection
from native_release import weights
from nonbonded.identity import digest, read, save
from rank_box import audit
from rank_cluster import panel
from rank_fit import data as fit

SPEC = "0c677361d8752cebefe6eb2996532f970fb52cd970534698c1591d7a4d59564c"
ARCHIVE = "04f0de66cd2b0ef6da17365600e1bc17a72ffce59632d99000523676771bebb8"
LEGACY = "e3fb28afefd4d372e961c8f8fa4ad110b495696eb2fd652d429a7299bd21d9c0"
HERE = Path(__file__).resolve().parent
MODIFIED = (
    "native_release/finite",
    "native_release/weights",
    "native_release/pins",
    "native_rank/selection",
    "native_rank/export",
    "native_rank/reference",
    "rank_box/export",
)
PERIODIC = ("mix", "water", "shifted", "reordered")
SUFFIXES = ("S", "P")


def hash_tree(path):
    return {
        p.relative_to(path).as_posix(): digest(p) for p in sorted(path.rglob("*")) if p.is_file()
    }


def archive(folder, path):
    if path.exists() or (folder / "SHA256SUMS").exists():
        raise FileExistsError(path)
    stamp = hash_tree(folder)
    (folder / "SHA256SUMS").write_text("".join(f"{h}  {k}\n" for k, h in stamp.items()))
    stamp["SHA256SUMS"] = digest(folder / "SHA256SUMS")
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for key in sorted(stamp):
            f = ZipInfo(key, (2026, 12, 14, 0, 0, 0))
            f.external_attr = 0o100644 << 16
            z.writestr(f, (folder / key).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(path) as z:
        if (
            len(z.namelist()) != len(stamp)
            or {s: hashlib.sha256(z.read(s)).hexdigest() for s in z.namelist()} != stamp
        ):
            raise ValueError("Corrupt distribution")
    return dict(
        manifest=stamp["SHA256SUMS"], files=stamp, archive=digest(path), bytes=path.stat().st_size
    )


def base(kit, src):
    known = src / "SHA256SUMS"
    if digest(known) != ARCHIVE:
        raise ValueError("Unexpected base kit")
    before = dict(line.split("  ", 1)[::-1] for line in known.read_text().splitlines())
    before["SHA256SUMS"] = ARCHIVE
    if hash_tree(src) != before:
        raise ValueError("Inconsistent legacy files")
    shutil.copytree(src, kit)
    (kit / "SHA256SUMS").unlink()
    (kit / "README.md").rename(kit / "README-57.md")
    (kit / "sources.json").rename(kit / "sources-57.json")
    for name in MODIFIED:
        path = kit / "src" / (name + ".py")
        if not path.is_file():
            raise FileNotFoundError(path)
        shutil.copyfile(HERE.parent / (name + ".py"), path)
    shutil.copyfile(HERE.parent / "offline/cli.py", kit / "ff.py")
    return kit


def install(kit, model):
    stamp = selection.READOUTS["60A"]
    head = read(model / "release/manifest.json", stamp)
    if head["protocol"] != fit.PROTOCOL or head["origin"]["permanent_rank"] != 2:
        raise ValueError("Incompatible rank-two weights")
    initial = {"manifest.json": stamp, "projection.npz": head["projection"]}
    for mode in weights.MODES:
        key, entry, _, width = weights.identify(head, "60A", mode)
        if width != 1024:
            raise ValueError("Incorrect readout width")
        initial[key + ".npy"] = entry["sha256"]
    if len(initial) != 4:
        raise ValueError("Need one static and one mutual readout")
    dst = kit / "weights/60A"
    dst.mkdir()
    for leaf, h in initial.items():
        shutil.copyfile(model / "release" / leaf, dst / leaf)
        if digest(dst / leaf) != h:
            raise ValueError("Changed selected matrix")
    return stamp


def requests(kit, base, period, version="60A"):
    if version not in ("30A", "60A"):
        raise ValueError("Unknown control or target")
    cases = {}
    far = fit.development(base)[446]
    if not 14.0 < far["farthest"] < 16.0:
        raise ValueError("Wrong extent test")
    old = read(period / "cases/test1/index.json", audit.TEST)
    for p in SUFFIXES:
        mode = "r2-" + p
        branch = p.lower() + version[:2] + "r2"
        cfg = data.setting(branch)
        cases["cluster-" + version + "-" + p] = dict(**cfg, steps=128, molecules=panel.sample())
        cases["far-" + version + "-" + p] = dict(data.request(far, branch, 2), profile="gas16")
        for label in PERIODIC:
            tag = label + "-" + mode
            src = period / "cases/test1" / tag
            table = read(src / "inference.json", old["cases"][tag])
            x = read(src / "request.json", table["request"])
            active = label in ("water", "mix")
            cases[label + "-" + version + "-" + p] = dict(
                x, **cfg, steps=128 if active else 0, save_every=8
            )
    for name, r in cases.items():
        save(kit / "requests" / (name + ".json"), r)
    return sorted(cases)


def build(
    root, source, kit, *, model=None, contacts=None, periodic=None, output=None, evidence=None
):
    if digest(root / "evidence/spec.md") != SPEC:
        raise ValueError("Incorrect validation protocol")
    base(kit, source)
    if model is None:
        if any(x is not None for x in (contacts, periodic, output, evidence)):
            raise ValueError("Incomplete request")
        return
    stamp = install(kit, model)
    tags = requests(kit, contacts, periodic)
    shutil.copyfile(HERE / "README.md", kit / "README.md")
    save(
        kit / "sources.json",
        dict(release=stamp, base=ARCHIVE, files=hash_tree(kit), requests=tags, spec=SPEC),
    )
    proof = archive(kit, output)
    print(
        save(
            evidence,
            dict(**proof, spec=SPEC, release=stamp, program=digest(Path(__file__)), requests=tags),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "kit"):
        p.add_argument(k, type=Path)
    for k in ("model", "contacts", "periodic", "output", "evidence"):
        p.add_argument("--" + k, type=Path)
    build(**vars(p.parse_args()))
