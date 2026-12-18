"""Audit real LINE, constructed missing axes, and explicit failure behavior."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

import native_graph_frame as graph
import native_graph_work as work
from field_response import common as c
from graph_frame import convert
from native_rank import frames
from nonbonded.identity import save
from offline import graph_axes, outputs
from split_readout.kernel import checked

LINE = "c4600fc88615a9865a772e09b17d6209c198f7715f2d5a2ee40f96eb76eb8e8c"
REQUEST = "e10e1176247d256ee301084634778aaa7bebf2f151b8367aec6f30825a844bb2"
HELD = "eea2e4e9a12e53a950cdfeaed84141f45c81a6f5eb0a8a0be1e603661b41d1b6"


def fixture(original, dest, kind):
    """Install a constructed rule at a three-neighbor site. Never a model output."""
    shutil.copytree(original, dest)
    info, deck = outputs.readback(dest)
    params = c.read(dest / "parameters.json", deck["parameters"])
    row = params["molecules"]["right"]
    code = row["recipe"][1]
    checked(
        code == [4, 3, 0, 2] and row["tinker"][1] == 16 and kind in (5, 6),
        "Wrong synthetic site",
    )
    code[0] = kind
    x = np.array(params["initial"])
    for molecule in params["molecules"].values():
        molecule["frames"] = frames.project(molecule, x[np.array(molecule["tinker"]) - 1])
    audit = graph_axes.graph_table(params["molecules"], x, "auto")
    checked(
        audit["projected"] == [dict(atom_id=16, molecule="right", rule=kind)],
        "Expected a projected fixture",
    )
    old = params["axis_policy"]
    old.update(audit)
    info["axes"] = old
    params["constructed_rule"] = kind
    prm = dest / "system.prm"
    prm.write_text(graph_axes.native.parameters(params["molecules"]))
    deck["files"]["system.prm"] = c.digest(prm)
    deck["parameters"] = save(dest / "parameters.json", params)
    info["deck"] = save(dest / "deck.json", deck)
    save(dest / "inference.json", info)


def distorted(a, source, kind, label):
    with tempfile.TemporaryDirectory(dir=a.work) as temp:
        root = Path(temp)
        if kind != 7:
            fixture(source, root / "mock", kind)
            source = root / "mock"
        raw = root / "raw"
        token = convert.convert(source, raw)
        info = c.read(raw / "inference.json", token)
        checked(any(m["rule"] == kind for m in info["axes"]["recovered"]), "Absent graph axis")
        ready = root / "compact"
        outputs.compact(raw, ready)
        result = work.case(ready, a.binary, a.work / label)
        print(label, result["frames"], result["error"])
        for key, v in result["error"].items():
            if key != "change":
                checked(0 <= v < (1.0e-5 if key in ("energy", "terms") else 1.0e-4), (key, v))
        return dict(result, rule=kind, constructed=kind != 7, token=token)


def singular(text):
    lines = text.splitlines()
    first = lines.index("Atoms") + 2
    center = np.array(lines[first + 15].split()[4:], float)
    for idx, scale in ((17, 1.2), (16, -1.44), (14, 2.53)):
        row = lines[first + idx].split()
        checked(int(row[0]) == idx + 1, "Invalid data")
        lines[first + idx] = " ".join(
            row[:4] + [format(x, ".17g") for x in center + [scale, 0.0, 0.0]]
        )
    return "\n".join(lines) + "\n"


def reject(ready, binary, dest, why, *, change=None, data=False):
    _, deck = outputs.readback(ready)
    files = deck["files"].copy()
    name = "system.data" if data else "system.prm"
    target = ready / name
    body = target.read_text()
    if change is not None:
        new = change(body)
        checked(new != body, "Negative test is unchanged")
        target.write_text(new)
        files[name] = c.digest(target)
    try:
        graph.runner.engine_case(binary, ready, dest, files, 1)
    except Exception as exc:
        # Demand a specific LAMMPS diagnostic. A Python reader error is not evidence.
        log = dest / "log.lammps"
        text = log.read_text()
        lines = [s for s in text.splitlines() if s.startswith("ERROR")]
        print(dest.name, type(exc).__name__, lines[:1])
        checked(
            len(lines) == 1 and why in lines[0] and "Loop time" not in text, (dest, lines, why)
        )
        return dict(
            message=lines[0], engine=c.digest(binary), input=files[name], log=c.digest(log)
        )
    finally:
        if change is not None:
            target.write_text(body)
            checked(c.digest(target) == deck["files"][name], "Fixture not restored")
    raise ValueError("Negative test unexpectedly accepted")


def refusals(a):
    with tempfile.TemporaryDirectory(dir=a.work) as temp:
        root = Path(temp)
        raw = root / "raw"
        ready = root / "compact"
        convert.convert(a.suite / "J-dev-2599", raw)
        outputs.compact(raw, ready)
        prefix = "multipole-mnx-pair 16 18 15 17"
        reason = "Invalid graph-frame references or forbidden multipole components"
        results = {}
        for key, replacement, pattern in (
            ("stock", None, "has invalid format"),
            ("type", prefix.replace("pair", "unregistered"), "has invalid format"),
            ("self", prefix[:-2] + "16", reason),
            ("repeat", prefix[:-2] + "15", reason),
            ("zero", prefix[:-2] + "0", reason),
            ("range", prefix[:-2] + "99", reason),
            ("unconnected", prefix[:-2] + "1", "multipole settings missing"),
            ("missing", prefix[:-3], reason),
            ("normal", prefix.replace("pair", "normal"), reason),
            ("three", prefix.replace("pair", "three"), reason),
        ):

            def change(s, repl=replacement):
                return s.replace(prefix, repl, 1)

            results[key] = reject(
                ready,
                a.stock if key == "stock" else a.binary,
                root / key,
                pattern,
                change=change if replacement else None,
            )
        results["singular"] = reject(
            ready,
            a.binary,
            root / "singular",
            "Singular AMOEBA graph frame",
            change=singular,
            data=True,
        )
        return results


def run(a):
    torch.set_num_threads(1)
    sig = graph.signature(a.root, a.binary)
    original = c.read(a.root / "records/build.json", graph.BUILT)
    locked = c.read(a.root / "records/work.json", HELD)
    sample = c.read(a.root / "records/engine.json", work.ENGINE)
    checked(
        original["builds"]["duplicate"]["executable"] == c.digest(a.stock)
        and sample["signature"] == sig
        and locked["program"] == c.digest(work.__file__)
        and c.digest(a.line / "inference.json") == LINE
        and c.digest(a.root / "evidence/line.json") == REQUEST,
        "Incorrect engine or test source",
    )
    a.work.mkdir()
    probes = {"J-line": distorted(a, a.line, 7, "J-line")}
    for mode in "JSP":
        source = a.suite / (mode + "-dev-2599")
        checked(
            c.digest(source / "inference.json") == sample["records"][source.name]["source"],
            "Wrong parent",
        )
        for kind in (5, 6):
            label = mode + "-" + convert.LABEL[kind]
            probes[label] = distorted(a, source, kind, label)
    fail = refusals(a)
    summary = {
        k: max(t["error"][k] for t in probes.values()) for k in probes["J-line"]["error"]
    }
    print(
        c.save(
            a.root / "records/rules.json",
            dict(
                rejected=fail,
                records=probes,
                maximum=summary,
                frames=sum(m["frames"] for m in probes.values()),
                line=LINE,
                request=REQUEST,
                program=c.digest(__file__),
                source=HELD,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "suite", "line", "stock", "binary", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
