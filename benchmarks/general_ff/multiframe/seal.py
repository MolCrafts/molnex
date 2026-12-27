"""Lock the geometry and program that are allowed to produce PBE0 references."""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import challenge_qm

import chemistry
import qm_provenance
import scaffold_registry as registry
from medium.validate_reference import checked, digest, read
from multiframe.quantum_pairs import panels
from multiframe.samples import REGISTER, paired
from train import save_json


def check_scaffolds(rows, purpose):
    """Recheck the native partition at signing, before computing new labels."""
    role = {"confirm": registry.HELD, "train": registry.FIT}[purpose]
    used = set()
    for row in rows:
        group = registry.eligible(row["group"], role)
        if group is None or group in used:
            raise ValueError("Ineligible or duplicated MolPy scaffold")
        if chemistry.group_key(chemistry.mapped_mol(row["smiles"])) != group:
            raise ValueError("Panel molecule disagrees with its registered scaffold")
        used.add(group)


def seal(root, purpose):
    checked(root / "evidence/acceptance.md", REGISTER)
    d = {}
    size = {}
    selection = {}
    books = {}
    todo = []
    for name in ("independent", "alternate"):
        folder = root / name
        d[name] = (folder / "panel.sha256").read_text().split()[0]
        book = read(checked(folder / "panel.json", d[name]))
        books[name] = book["records"]
        selection[name] = read(checked(folder / "selection.json", book["selection"]))
        count = Counter(v["net"] for v in books[name])
        if set(count) != set((-1, 0, 1)) or len(set(count.values())) != 1:
            raise ValueError(count)
        size[name] = count[0]
        if purpose == "confirm" or name == "alternate":
            todo.extend(v["uid"] for v in books[name])
    check_scaffolds(books["independent"], purpose)
    if purpose == "confirm":
        if (
            selection["independent"]["overlap"]
            or selection["independent"]["scanned"] != 643430
            or selection["independent"]["blocked"] != 22686
            or paired(books["independent"], selection["alternate"]["results"], 192)
            != books["alternate"]
        ):
            raise ValueError("Replayed eligibility differs")
    elif len(set(todo)) != len(todo):
        raise ValueError("Training duplicates")
    target = root / "panels.json"
    save_json(
        dict(
            acceptance=REGISTER,
            calculator=qm_provenance.writer(challenge_qm),
            scaffold_index=registry.INDEX,
            panels=d,
            per_charge=size,
            purpose=purpose,
        ),
        target,
    )
    stamp = digest(target)
    panels(root, stamp)
    print(purpose, len(todo), size, stamp, flush=True)
    return stamp


def stage(root, rt, purpose, workers):
    name = "mnx24-confirm" if purpose == "confirm" else "mnx24-targets"
    key = name.removeprefix("mnx24-")
    source = Path(__file__).resolve().parents[1]
    cpu = root / "cpu"
    cpu.mkdir(exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    stamp = seal(root, purpose)
    files = [root / "panels.json", root / "evidence/acceptance.md"]
    for group in ("independent", "alternate"):
        files.extend(
            root / group / x for x in ("selection.json", "panel.json", "panel.sha256", "points.npz")
        )
    for rel in (
        "lavas_job.py",
        "transfer/challenge_qm.py",
        "qm_provenance.py",
        "reference.py",
        "surface_directions.json",
        "production/quantum.py",
        "production/recover_qm.py",
        "multiframe/quantum_pairs.py",
    ):
        dest = root / "src" / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / rel, dest)
        files.append(dest)
    if purpose == "confirm":
        spec = dict(
            Name=name,
            Framework="custom",
            ResourceGroup="c9965-1t-base",
            UserGroup="reproduction",
            Priority=5,
            TtlAfterSucceeded=1,
            TtlAfterFailed=1,
            HeadSpec=dict(
                Command=f"timeout 43200 bash {cpu}/{key}.sh",
                Image="harbor.will/docker.io/library/ubuntu:24.04",
                Resources=dict(Cpu=96, Memory=192),
                StorageSpec=dict(WithStorageTypes=["all-flash"]),
            ),
        )
        manifest = cpu / (key + ".yaml")
        save_json(spec, manifest)
        files.append(manifest)
    command = f'"$PY" -S -u -m multiframe.quantum_pairs "$PWD" {stamp} --workers {workers}'
    script = cpu / (key + ".sh")
    check = f'"$PY" -S src/lavas_job.py cpu/{key}.yaml' if purpose == "confirm" else ""
    script.write_text(f"""set -euo pipefail
cd "$(dirname "$0")"/..
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export RT="{rt}"
export PY="$RT/uv-python/cpython-3.12-linux-x86_64-gnu/bin/python"
MP="${{MOLPY_RUNTIME:-$RT/general-ff-delivery/molpy-runtime}}"
LIB="$RT/qm-venv/lib/python3.12/site-packages"
SITE="${{MOLPY_SITE:-$RT/../../molnex/.venv/lib/python3.12/site-packages}}"
export PYTHONPATH="$MP:$LIB:$PWD/src:$PWD/src/transfer:$SITE${{PYTHONPATH:+:$PYTHONPATH}}"
exec >cpu/{key}.log 2>&1
date -u
sha256sum --check --quiet cpu/{key}.sha256
(cd "$MP" && sha256sum -c --quiet SHA256SUMS)
{check}
work="$(mktemp -d)"
trap 'rmdir "$work" 2>/dev/null || true' EXIT
export TMPDIR="$work" PYSCF_TMPDIR="$work"
{command} "$@" > logs/{key}.log 2>&1 || {{ tail -n14 logs/{key}.log | cut -c1-180; exit 1; }}
tail -n4 logs/{key}.log
date -u
""")
    files.append(script)
    (cpu / (key + ".sha256")).write_text(
        "".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in files)
    )
    print(key, digest(cpu / (key + ".sha256")), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("rt", type=Path)
    cli.add_argument("purpose", choices=["confirm", "train"])
    cli.add_argument("--workers", type=int, default=20)
    opt = cli.parse_args()
    if not 1 <= opt.workers <= 20:
        raise ValueError("Invalid CPU budget")
    stage(opt.root.resolve(), opt.rt.resolve(), opt.purpose, opt.workers)
