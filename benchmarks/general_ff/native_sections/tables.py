"""Lossless LAMMPS input conversion. Validate the typed system with MolPy."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import molpy as mp

from native_tables.frames import counts

MODES = ("split", "ranges", "both")
TABLE = "system.table"
PROGRAM = "system.in"
INPUT = {TABLE, PROGRAM, "system.data"}
OPTIONAL = {"system.key", "system.prm"}
TAG = r"(?:C[0-9]+|R[0-9]+_[0-9]+)"
PAIR = re.compile(
    r"pair_coeff (\d+(?:\*\d+)?) (\d+(?:\*\d+)?) table( [12])? "
    r"(system\.table|curve_[0-9]+\.table) (" + TAG + r")\n"
)


def require(check, error):
    if not check:
        raise ValueError(error)


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
        return h.hexdigest()


def source(path):
    meta = path / "deck.json"
    record = json.loads(meta.read_bytes())
    files = record["files"]
    require(
        set(files) in (INPUT, INPUT | OPTIONAL) and record["network_calls_per_step"] == 0,
        "Expect one standalone MolNex deck",
    )
    for k, h in files.items():
        require((path / k).is_file() and digest(path / k) == h, "Changed original " + k)
    frame = mp.io.read_lammps_data(
        path / "system.data", atom_style="amoeba" if OPTIONAL <= set(files) else "full"
    )
    n = counts(frame).get("atom_types", 0)
    require(n > 0, "Unknown atom type count")
    return record, digest(meta), n


def read_tables(path):
    tables = mp.io.lammps.LammpsPairTables.read(path)
    head = tables.header
    require(
        head.startswith(b"# UNITS: real ") and head.count(b"\n") == 1, "Invalid table header"
    )
    for tag in tables.names:
        require(re.fullmatch(TAG, tag), "Invalid curve label")
        require(tables[tag].fprime is not None, "Missing endpoint slopes")
        require(
            tables.section(tag).startswith(b"\n" + tag.encode() + b"\n"),
            "Invalid table framing",
        )
    return tables


def curves(path):
    tables = read_tables(path)
    return tables.header, {tag: tables.section(tag) for tag in tables.names}


def extent(s, n):
    a, _, b = s.partition("*")
    lo, hi = int(a), int(b or a)
    require(1 <= lo <= hi <= n, "Unexpected type range")
    return range(lo, hi + 1)


def parse(text, n, original=False):
    lines = text.splitlines(keepends=True)
    positions = []
    data = {}
    for j, line in enumerate(lines):
        if not re.search(r"\bpair_coeff\b.*\btable\b", line):
            require(
                "system.table" not in line and not re.search(r"curve_\d+\.table", line),
                "Unexpected table reference",
            )
            continue
        m = PAIR.fullmatch(line)
        require(m, "Unrecognized pair_coeff layout")
        x, y, style, file, tag = m.groups()
        if original:
            require(file == TABLE and "*" not in x + y, "Need original numeric coefficients")
        left, right = extent(x, n), extent(y, n)
        require(left[-1] <= right[0], "Unexpected lower-triangle types")
        for a in left:
            for b in right:
                require((a, b) not in data, "Repeated pair assignment")
                data[a, b] = (style or "", file, tag)
        positions.append(j)
    require(
        positions and positions == list(range(positions[0], positions[-1] + 1)),
        "Expected a contiguous table coefficient block",
    )
    return "".join(lines[: positions[0]]), data, "".join(lines[positions[-1] + 1 :])


def runs(v):
    start = end = v[0]
    for i in v[1:]:
        if i != end + 1:
            yield start, end
            start = i
        end = i
    yield start, end


def blocks(data, merge):
    if not merge:
        for (i, j), value in data.items():
            yield i, i, j, j, value
        return
    # First coalesce columns, then fuse vertically only where the complete interval
    # and table descriptor match. No lower-triangle or rectangular holes.
    rows = defaultdict(list)
    for i, j in sorted(data):
        rows[i, data[i, j]].append(j)
    columns = defaultdict(list)
    for (i, value), js in rows.items():
        for left, right in runs(js):
            columns[left, right, value].append(i)
    for (c, d, value), ids in columns.items():
        for a, b in runs(ids):
            yield a, b, c, d, value


def convert(text, n, names, mode):
    prefix, old, suffix = parse(text, n, True)
    require(set(names) == {v[2] for v in old.values()}, "Missing or unused section")

    def interval(a, b):
        return str(a) if a == b else f"{a}*{b}"

    lines = []
    for a, b, c, d, (instance, _, tag) in blocks(old, mode != "split"):
        lines.append(
            f"pair_coeff {interval(a, b)} {interval(c, d)} table{instance} {names[tag]} {tag}\n"
        )
    compiled = prefix + "".join(lines) + suffix
    validate(text, compiled, n, names)
    return compiled, len(old), len(lines)


def validate(gold, compiled, n, names):
    header, old, trailer = parse(gold, n, True)
    before, data, after = parse(compiled, n)
    require(before == header and after == trailer, "Changed unrelated engine commands")
    require(set(names) == {v[2] for v in old.values()}, "Unmatched curve")
    expected = {pair: (style, names[tag], tag) for pair, (style, _, tag) in old.items()}
    require(data == expected, "Type, table instance or label changed")


def reconstruct(dest, names, header):
    h = hashlib.sha256(header)
    require(len(set(names.values())) == len(names), "Repeated split filename")
    for tag, leaf in names.items():
        data = (dest / leaf).read_bytes()
        require(
            data.startswith(header + b"\n" + tag.encode() + b"\n"), "Incorrect table header"
        )
        h.update(memoryview(data)[len(header) :])
    return h.hexdigest()


def compile_deck(src, dst, mode="both"):
    require(mode in MODES, "Unknown mode")
    src, dst = Path(src), Path(dst)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    require(src.resolve() not in dst.resolve().parents, "Use a separate destination")
    deck, identity, n = source(src)
    raw = (src / PROGRAM).read_bytes().decode("ascii")
    header, sections = curves(src / TABLE)
    require(len(sections) == deck["curves"], "Curve count mismatch")
    split = mode != "ranges"
    names = {tag: f"curve_{i:04d}.table" if split else TABLE for i, tag in enumerate(sections)}
    program, pairs, lines = convert(raw, n, names, mode)
    require(pairs == deck.get("pairs", pairs), "Input pair mismatch")
    dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        root = Path(tmp) / "deck"
        root.mkdir()
        expected = {k: h for k, h in deck["files"].items() if k not in {PROGRAM, TABLE}}
        for k in expected:
            shutil.copyfile(src / k, root / k)
        (root / PROGRAM).write_bytes(program.encode("ascii"))
        if split:
            for tag, file in names.items():
                (root / file).write_bytes(header + sections[tag])
            require(
                reconstruct(root, names, header) == deck["files"][TABLE], "Non-lossless split"
            )
        else:
            shutil.copyfile(src / TABLE, root / TABLE)
            expected[TABLE] = deck["files"][TABLE]
        files = {p.name: digest(p) for p in sorted(root.iterdir())}
        require(
            all(files[k] == v for k, v in expected.items()), "Input changed during conversion"
        )
        stats = dict(
            mode=mode,
            parent=identity,
            original=deck["files"],
            files=files,
            network_calls_per_step=0,
            steps=deck["steps"],
            grid=deck["native_grid"],
            curves=len(sections),
            pairs=pairs,
            commands=lines,
            sections=[[tag, path] for tag, path in names.items()],
            original_bytes=sum((src / k).stat().st_size for k in deck["files"]),
            output_bytes=sum((root / k).stat().st_size for k in files),
        )
        (root / "sections.json").write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n")
        root.rename(dst)
    return stats


def verify(src, dst):
    src, dst = Path(src), Path(dst)
    receipt = json.loads((dst / "sections.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        reference = compile_deck(src, Path(tmp) / "replay", receipt["mode"])
    require(
        receipt == reference
        and all(digest(dst / k) == v for k, v in reference["files"].items()),
        "Changed transformed input",
    )
    return reference


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", choices=(*MODES, "verify"), default="both")
    args = p.parse_args()
    x = (
        verify(args.source, args.dest)
        if args.mode == "verify"
        else compile_deck(args.source, args.dest, args.mode)
    )
    print(
        f"{x['pairs']} type pairs, {x['commands']} table commands, {x['curves']} distinct curves"
    )
