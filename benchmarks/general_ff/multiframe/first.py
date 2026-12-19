"""Stage a training-only replay on the first pose with the exact same RKS code.

This creates the job description, never submits it. The sealed second-pose and
confirmation programs, signatures, ledgers and results stay untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nonbonded.identity import digest, read, save

TRAIN = "ca9e3d23febe9d650686c37524d4a5af0657f3103ff88520487f160a87f7675d"
SPEC = "c9f3ff2de3797f6f1d24142d8b34270bf497c3af78a59a34f8f51708e3b3f75e"
LOCK = "0fd68dd18ac4484437640ac595620796f8497366f7bd08b72a539d7f2adf90ec"
CPU = "90f5b565b7f60209843aae568263dfcd1b79152959f71f324261e85d36037d1d"


def once(text, pattern, replacement):
    if text.count(pattern) != 1:
        raise ValueError("Unrecognized source " + pattern)
    return text.replace(pattern, replacement)


def stage(root, spec):
    cpu = root / "cpu"
    signed = cpu / "targets.sha256"
    if (
        digest(signed) != LOCK
        or digest(spec) != SPEC
        or read(root / "panels.json", TRAIN)["purpose"] != "train"
    ):
        raise ValueError("Changed primary specification or data")
    files = []
    for line in signed.read_text().splitlines():
        stamp, name = line.split("  ", 1)
        path = root / name
        if digest(path) != stamp:
            raise ValueError("Changed data " + name)
        files.append(path)
    if (cpu / "first.job").exists():
        raise FileExistsError("Already submitted")
    code = root / "src/multiframe"
    program = (code / "quantum_pairs.py").read_text()
    program = once(
        program,
        'names = ["independent", "alternate"] if desc["purpose"] == "confirm" else ["alternate"]',
        f'if desc["purpose"] != "train" or digest(root / "panels.json") != "{TRAIN}":\n'
        '        raise ValueError("Training inputs only")\n    names = ["independent"]',
    )
    program = once(program, 'root / "cpu/references.json"', 'root / "cpu/first-references.json"')
    worker = code / "training_primary.py"
    worker.write_text(program)
    description = read(root.parent / "cpu/confirm.yaml", CPU)
    description["Name"] = "mnx24-first"
    sh = cpu / "first.sh"
    description["HeadSpec"]["Command"] = "timeout 43200 bash " + str(sh)
    manifest = cpu / "first.yaml"
    manifest.write_text(json.dumps(description, indent=2) + "\n")
    shell = (
        (cpu / "targets.sh")
        .read_text()
        .replace("cpu/targets", "cpu/first")
        .replace("logs/targets", "logs/first")
    )
    shell = once(shell, "--workers 18", "--workers 20")
    shell = once(shell, "-m multiframe.quantum_pairs", "-m multiframe.training_primary")
    shell = once(
        shell,
        'work="$(mktemp -d)"',
        '"$PY" -S src/lavas_job.py cpu/first.yaml\nwork="$(mktemp -d)"',
    )
    sh.write_text(shell)
    protocol = root / "evidence/primary.md"
    protocol.write_bytes(spec.read_bytes())
    source = root / "evidence/primary.json"
    save(
        source,
        dict(
            procedure=digest(Path(__file__)),
            input=TRAIN,
            spec=SPEC,
            ledger=LOCK,
            worker=digest(worker),
            baseline=digest(code / "quantum_pairs.py"),
            command=digest(sh),
            job=digest(manifest),
        ),
    )
    files.extend([sh, worker, manifest, signed, protocol, source])
    dst = cpu / "first.sha256"
    dst.write_text("".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in files))
    print(digest(dst))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("spec", type=Path)
    a = p.parse_args()
    stage(a.root.resolve(), a.spec)
