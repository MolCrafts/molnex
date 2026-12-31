"""Create a deterministic research kit with the independent #138 receipts."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from compact_delivery.release import encode, sha
from field_response.common import digest, read, require

RECOVERED = "3aa16f2825e482bd5b4b33dea2a44fea71780c2e0e4fc59872975356850c6912"
NATIVE = "d450735e03fef1c6a8643a7154f45ce0d6e486e384deddfaa9775a511c87dfc7"
NAME = "general-ff-compact-v2"
ENGINE = "56e6670161cc0e4c5a4816a95edc80c00c9507a98445d0756b9ad8b5eb29748e"
LICENSE = Path(__file__).resolve().parents[3] / "LICENSE"


def payload(kit, records):
    from effective_point import release, stage

    recovered = read(records / "recover.json", RECOVERED)
    native = read(records / "native.json", NATIVE)
    iso = read(records / "isolated.json", release.ISOLATION)
    compatibility = read(records / "compatibility.json", iso["physical"])
    require(
        recovered["historical"] == native["original"] == release.STAGING
        and recovered["payload"]["compact_ff.py"] == iso["entry"] == compatibility["entry"]
        and len(recovered["payload"]) == 268
        and len(compatibility["steps"]["slice"]["results"]) == 11
        and len(native["cases"]) == 20
        and sum(v["frames"] for v in native["cases"].values()) == 4892,
        "Incompatible payload or validation",
    )
    files = {}
    for k, stamp in recovered["payload"].items():
        p = kit / k
        require(p.resolve().is_relative_to(kit.resolve()) and digest(p) == stamp, "Damaged " + k)
        files[k] = p.read_bytes()
    about = dict(
        name=NAME,
        production=False,
        source=release.STAGING,
        recovery=RECOVERED,
        lammps_source=ENGINE,
        engine_binaries=native["engines"],
        tests=native["program"],
        scope="Nonperiodic intermolecular permanent electrostatics only",
        units=native["units"],
        native_receipt=NATIVE,
    )
    cases = dict(native["cases"])
    effective = cases.pop(stage.DEMO + "-off")
    files["validation-physical.json"] = encode(
        dict(
            **about,
            isolation=iso["physical"],
            checks=compatibility["steps"],
            native=cases,
        )
    )
    files["validation.json"] = encode(
        dict(
            **about,
            isolation=release.ISOLATION,
            checks=iso["steps"],
            native=effective,
            profile=stage.DEMO,
            comparison=recovered["comparison"],
            example=recovered["example"],
            physical="validation-physical.json",
            total_frames=4892,
            total_decks=20,
        )
    )
    files["LICENSE"] = LICENSE.read_bytes()
    files["README.md"] = (stage.HERE / "README.md").read_text().replace("解压后", "同步后").replace(
        "下载摘要", "目录清单摘要"
    ).encode() + (
        "\n## 复核记录\n\n本包采用第 138 轮重新编译和运行的验证记录。"
        "268 个程序、权重、表及示例文件逐一通过第 137 轮的摘要检查。"
        "引擎、训练集和量化标签未打包。原始构建和本机复建的二进制摘要各自独立。\n"
    ).encode()
    return files


def sync(files, name, out):
    """Send changed files to a local directory. Preserve additional user files."""
    files = dict(files)
    for k, blob in files.items():
        require(
            not Path(k).is_absolute()
            and ".." not in Path(k).parts
            and "\\" not in k
            and not any(
                t in blob
                for t in (b"/home/", b"/root/", b"/mnt/", b"/tmp/", b"/mdata/", b"/opt/", b"/usr/")
            ),
            "Path in " + k,
        )
    require(not (files.keys() & {"manifest.json", "SHA256SUMS"}), "Reserved names")
    files["manifest.json"] = encode(dict(files={k: sha(v) for k, v in files.items()}))
    files["SHA256SUMS"] = "".join(f"{sha(files[k])}  {k}\n" for k in sorted(files)).encode()
    target = out.resolve() / name
    require(name and name not in (".", "..") and Path(name).name == name, "Invalid directory name")
    target.mkdir(parents=True, exist_ok=True)
    require(
        not target.is_symlink() and all((target / k).resolve() == target / k for k in files),
        "Unexpected symlink in destination",
    )
    with tempfile.TemporaryDirectory(prefix="general-ff-") as work:
        for k, blob in files.items():
            path = Path(work, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        subprocess.run(
            ["rsync", "-rpc", "--delay-updates", "--stats", "--", work + "/", str(target) + "/"],
            check=True,
        )
    for k, data in files.items():
        require(digest(target / k) == sha(data), "Replica mismatch " + k)
    token = digest(target / "SHA256SUMS")
    print(len(files), sum(map(len, files.values())), token)
    return token


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "records", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    sync(payload(a.kit, a.records), NAME, a.out)
