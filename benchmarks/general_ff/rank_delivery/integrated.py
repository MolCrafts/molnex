"""Assemble the standalone CPU exporter from immutable prior distributions and selected heads."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from native_rank import selection
from nonbonded.identity import digest, read, save
from nonbonded.pair_export import MASS
from rank_coulomb import selection as static
from rank_delivery import stage

HERE = Path(__file__).resolve().parent
PARENTS = {
    79: "ceae96a501b673fd6152733a65233608cdc200c7ea7b5fbae3c53e95c6057060",
    61: "b44d0cac7fd20f03564f05334dfe82a19edd5203cee8a5416d54ca58bbbf7fc7",
    74: "18a2a57d1c253e44c6895efcdc9ad6f28adfaabb63b22fd86286697ad4110067",
    76: "8e965bdbfc07fef2b40a15a23e12f42944959eaa10ae1878b475fb5075a5f4db",
}
ADD = (
    "offline/outputs",
    "offline/graph_axes",
    "offline/matched",
    "native_sections/tables",
    "extended_box/export",
    "native_flexible/export",
    "native_torsion/export",
    "native_torsion/topology",
    "native_flexible/harmonic",
    "native_flexible/axes_native",
    "native_release/weights",
    "native_release/pins",
    "rank_coulomb/export",
    "rank_coulomb/selection",
)
EXAMPLES = {
    79: ("ethanol-P2-256", "methanol-P1-256", "ethane-S2-256", "dme-P2-512"),
    74: ("butane-S2", "butane-P2", "ether-P2", "benzene-P2-point", "dmso-P2-point"),
    76: (
        "chloromethane-P2-256",
        "chloromethane-S2-256",
        "methane-P0-256",
        "methane-P2-256",
        "methane-P2-512",
        "cf4-P2-point",
        "sulfide-P2-point",
    ),
}


def source(root, version):
    tree = root / "SHA256SUMS"
    if not tree.is_file() or digest(tree) != PARENTS[version]:
        raise ValueError("Unrecognized donor")
    expected = dict(line.split("  ", 1)[::-1] for line in tree.read_text().splitlines())
    expected["SHA256SUMS"] = PARENTS[version]
    if stage.hash_tree(root) != expected or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Donor is incomplete or changed")
    return root


def transfer(src, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, path)
    if digest(src) != digest(path):
        raise ValueError("Changed file while copying")


def candidate(kit, root, name):
    example = kit / "requests"
    finite = read(example / "cloud-energy.json")
    if name == "65A":
        options = []
        for key in ("S", "P"):
            cfg = dict(
                permanent_rank=2, penetration=True, polarization=key == "P", short_range=name
            )
            options.append(selection.plan(root, cfg, sorted(MASS)))
            save(example / ("cluster-65A-" + key + ".json"), dict(finite, **cfg, profile="gas16"))
    elif name == "72A":
        options = []
        for rank in range(3):
            options.append(static.plan(root, sorted(MASS), rank))
            graphs = read(example / "cloud.json")
            save(example / f"sites-72A-r{rank}.json", dict(graphs, permanent_rank=rank))
            save(
                example / f"energy-72A-r{rank}.json",
                dict(finite, permanent_rank=rank, profile="gas16"),
            )
    else:
        raise ValueError("Unknown model")
    chosen = {}
    for plan in options:
        for k, v in plan["files"].items():
            if Path(k).parts[0] == name:
                if len(Path(k).parts) != 2 or digest(root / k) != v:
                    raise ValueError("Unverified readout")
                transfer(root / k, kit / "weights" / k)
                chosen[k] = v
            elif digest(kit / "weights" / k) != v:
                raise ValueError("Mismatched foundation model")
    if len(chosen) != len(options) + 2:
        raise ValueError("One selected readout per branch is required")
    return dict(
        sha256=chosen,
        arms=[o["arm"] for o in options],
        development=[o.get("development_recommendation") for o in options],
    )


def paired(kit, path):
    from offline import matched

    templates = kit / "requests"
    cloud = read(templates / "energy-72A-r2.json")
    selected = {}
    for label, mode in (("S", "static"), ("P", "mutual")):
        selected.update(matched.chosen(path, mode))
        save(templates / f"cluster-78A-{label}.json", dict(cloud, **matched.settings(label == "P")))
    if set(selected) != {"78A/manifest.json", "78A/half_mutual.npy", "78A/half_static.npy"}:
        raise ValueError("Wrong paired subset")
    for name, pin in selected.items():
        source = path / Path(name).name
        if digest(source) != pin:
            raise ValueError("Wrong matched table")
        transfer(source, kit / "weights" / name)
    plans = [matched.plan(kit / "weights", sorted(MASS), polar) for polar in (False, True)]
    return dict(
        sha256=selected,
        parent=matched.PARENT,
        protocol=matched.SPEC,
        branches=[x["short_arm"] for x in plans],
        purpose="gas16 paired single points only",
    )


def assemble(kit, base, rigid, flexible, torsions, checks, models=None, enabled=(), matched=None):
    if matched is not None and "72A" not in enabled:
        raise ValueError("The 78A option requires --include 72A")
    if kit.exists() or kit.is_symlink():
        raise FileExistsError(kit)
    verified = {
        k: source(v, k)
        for k, v in zip((61, 74, 76, 79), (base, rigid, flexible, torsions), strict=True)
    }
    shutil.copytree(verified[61], kit)
    (kit / "SHA256SUMS").unlink()
    for k in ("README.md", "sources.json"):
        (kit / k).rename(kit / (Path(k).stem + "-61" + Path(k).suffix))
    for stem in ADD:
        transfer(HERE.parent / (stem + ".py"), kit / "src" / (stem + ".py"))
    transfer(HERE.parent / "offline/cli.py", kit / "ff.py")
    transfer(checks / "run_export.py", kit / "run_export.py")
    if digest(checks / "run_with_molpy.py") != digest(kit / "run_with_molpy.py"):
        raise ValueError("Wrong MolPy adapter")
    for version, keys in EXAMPLES.items():
        for k in keys:
            transfer(
                verified[version] / "requests" / (k + ".json"), kit / "requests" / (k + ".json")
            )
    point = read(kit / "requests/cluster-60A-P.json")
    save(kit / "requests/cluster-60A-point.json", dict(point, steps=0))
    notes = (verified[79] / "README.md").read_text().split("## 为另一个受支持的体系导表")[1]
    settings = notes[notes.index("- `templates`") : notes.index("`evidence/points.json`")]
    (kit / "TORSIONS.md").write_text(
        "# 多中心柔性体系的输入约定\n\n"
        "使用 `python ff.py flexible requests/ethanol-P2-256.json --quick --out ethanol`。"
        "重放命令见 [使用说明](README.md)。\n\n" + settings.strip() + "\n"
    )
    extra = {key: candidate(kit, models, key) for key in enabled}
    if matched is not None:
        extra["78A"] = paired(kit, matched)
    guide = (HERE / "INTEGRATED.md").read_text()
    section = "## 研究分支\n"
    if guide.count(section) != 1:
        raise ValueError("Missing optional model documentation")
    label = "、".join(extra) or "无"
    (kit / "README.md").write_text(
        guide.replace(section, section + f"\n本包额外提供的读出权重为 **{label}**。\n")
    )
    return save(
        kit / "sources.json",
        dict(
            donors={str(k): v for k, v in PARENTS.items()},
            additions=extra,
            program=digest(__file__),
            offline=digest(kit / "ff.py"),
            run=digest(kit / "run_export.py"),
            legacy=digest(kit / "sources-61.json"),
            neural_network_calls_per_step=0,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "rigid", "flexible", "torsions", "checks", "models"):
        p.add_argument(k, type=Path)
    p.add_argument("--include", nargs="+", choices=("65A", "72A"), default=[])
    p.add_argument("--matched", type=Path, help="Selected 78A release directory")
    p.add_argument("--zip", type=Path)
    p.add_argument("--record", type=Path)
    a = p.parse_args()
    if (a.zip is None) != (a.record is None) or len(set(a.include)) != len(a.include):
        p.error("Provide --zip and --record together, with no repeated model")
    print(
        assemble(
            a.kit, a.base, a.rigid, a.flexible, a.torsions, a.checks, a.models, a.include, a.matched
        )
    )
    if a.zip:
        print(save(a.record, stage.archive(a.kit, a.zip)))
