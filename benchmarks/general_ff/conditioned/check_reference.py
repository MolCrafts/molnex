"""Rebuild both reference tables and check physical slices against full weights."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path


def verify(base, target, case):
    sys.path.insert(0, str(base / "src"))
    try:
        import export_reference as reference
        import export_system as graph
    finally:
        sys.path.pop(0)
    request = base / "examples" / (case + ".json")
    proof = (base / "proof" / (case + ".json")).read_bytes()
    weights = base / "weights"
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    plan = reference.run(request, weights, action="plan")
    expected = json.loads(proof)
    if plan != expected["subnetwork"] or expected["neural_calls_per_step"] != 0:
        raise ValueError("Unexpected subnetwork or dynamics")
    if expected["inferences"] != len(json.loads(request.read_bytes())["templates"]):
        raise ValueError("Example templates should all be distinct")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "selected"
        if reference.run(request, weights, folder, "extract") != plan:
            raise ValueError("Changed extraction plan")
        selected = {p.relative_to(folder).as_posix(): graph.digest(p) for p in folder.rglob("*.pt")}
        if selected != plan["selected"]:
            raise ValueError("Unexpected layer in slice")
        for w, dest in ((weights, Path(tmp) / "all"), (folder, target)):
            out = reference.run(request, w, dest)
            if out != expected or (dest / "export.json").read_bytes() != proof:
                raise ValueError(f"Changed output {case}")
            for key in ("records", "native"):
                files = {
                    p.relative_to(dest / key).as_posix(): graph.digest(p)
                    for p in (dest / key).rglob("*")
                    if p.is_file()
                }
                if files != expected[key]:
                    raise ValueError(f"Changed files under {key}")
        original = (
            base / "examples" / ("box-table.json" if case == "reference-box" else "table.json")
        )
        bare = Path(tmp) / "graph"
        graph.build_system(original, folder, "b8m", bare)
        plain = json.loads((bare / "records/templates.json").read_bytes())
        conditioned = json.loads((target / "records/templates.json").read_bytes())
        if set(plain) != set(conditioned):
            raise ValueError("Graph identities differ")
        for k, v in plain.items():
            c = conditioned[k]
            if any(v[t] != c[t] for t in ("formal", "z", "molecules", "canonical")):
                raise ValueError("Source molecule changed")
            if any(abs(a - b) > 1e-12 for a, b in zip(v["q_e"], c["graph_q_e"], strict=True)):
                raise ValueError("Parent charges changed")
            if abs(math.fsum(c["q_e"]) - c["formal"]) > 1e-10:
                raise ValueError("Charges do not sum to formal charge")
    print(
        case,
        expected["atoms"],
        expected["inferences"],
        plan["retained"],
        len(selected),
        expected["native"]["charges.in"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--kit", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--case", choices=("reference-box", "reference-table"))
    a = p.parse_args()
    cases = [a.case] if a.case else ["reference-box", "reference-table"]
    for example in cases:
        verify(a.kit.resolve(), a.output / example, example)
