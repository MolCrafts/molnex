"""Make verified standalone archives for the Medium static-table experiments."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from conditioned.registry import RELEASE
from medium.bundle import PRIVATE, Bundle, check_release, digest, read

DOC = Path(__file__).resolve().parent


def full_checks(a):
    check_release(a.study / "prior", a.kit)
    for k in (
        "export_reference.py",
        "bind_charges.py",
        "conditioned/table.py",
        "conditioned/registry.py",
        "conditioned/adapter.py",
    ):
        if digest(a.kit / "src" / k) != digest(DOC.parent / k):
            raise ValueError("Wrong staged source " + k)
    if digest(a.kit / "weights/reference.pt") != RELEASE[0] or digest(
        a.kit / "check_reference.py"
    ) != digest(DOC / "check_reference.py"):
        raise ValueError("Changed correction release")
    for name in ("reference-box", "reference-table"):
        proof = a.kit / "proof" / (name + ".json")
        if digest(proof) != digest(a.study / "results" / name / "export.json"):
            raise ValueError("Wrong reference proof")
        report = read(proof)
        plan = report["subnetwork"]
        if (
            plan["adapter"] != RELEASE[0]
            or plan["request"] != digest(a.kit / "examples" / (name + ".json"))
            or any(digest(a.kit / "weights" / k) != h for k, h in plan["selected"].items())
        ):
            raise ValueError("Changed deployable weights")
    if read(a.study / "native/verification.json")["table"] != digest(
        a.kit / "proof/reference-box.json"
    ):
        raise ValueError("Changed MD example")


def native(a):
    b = Bundle()
    b.add("README.md", DOC / "NATIVE.md")
    b.add("LICENSE", a.kit / "LICENSE")
    m = a.study / "native"
    data = read(m / "verification.json")
    b.add("verification.json", m / "verification.json")
    b.add("bound.json", a.study / "results/bound.json")
    d = read(a.study / "results/bound.json")
    receipt = a.study / "results/reference-box/export.json"
    b.add("export.json", receipt, data["table"])
    if d["output"] != data["direct"]["native"]["system.data"] or d["receipt"] != data["table"]:
        raise ValueError("Different bound data")
    for f, h in read(receipt)["records"].items():
        b.add("records/" + f, receipt.parent / "records" / f, h)
    b.add("include/charges.in", receipt.parent / "native/charges.in", data["include"])
    for folder in ("direct", "include"):
        for name in ("system.data", "system.in.init", "system.in.settings"):
            if folder == "direct":
                b.add(folder + "/" + name, m / "rewritten" / name, data["direct"]["native"][name])
            else:
                b.add(folder + "/" + name, a.kit / "examples/box" / name, data["source"][name])
        b.add(folder + "/in.compare", m / folder / "in.compare")
    b.add("include/in.dynamics", m / "in.dynamics", data["script"])
    text = (m / "in.dynamics").read_bytes()
    if text.count(b"include charges.in\n") != 1:
        raise ValueError("Ambiguous dynamics include")
    b.add("direct/in.dynamics", text.replace(b"include charges.in\n", b""))
    return b


def model(a):
    b = Bundle()
    kit = a.kit
    b.add("README.md", DOC / "README.md")
    b.add("RESULTS.md", DOC / "RESULTS.md")
    b.add("LICENSE", kit / "LICENSE")
    b.add("check_reference.py", kit / "check_reference.py")
    b.tree(kit / "src", "src", {".py"})
    b.tree(kit / "interface", "interface", {".py"})
    for sub in ("MEDIUM.md", "MEDIUM-RESULTS.md"):
        b.add(sub, kit / sub)
    if a.kind == "medium":
        b.add("check_examples.py", kit / "check_examples.py")
        for part in ("examples", "proof", "weights"):
            b.tree(kit / part, part)
    else:
        small = a.kind == "hcno"
        b.tree(kit / "examples/box", "examples/box")
        examples = ["box-types", "box-table", "reference-box"]
        proofs = ["box-table-effective", "reference-box"]
        if not small:
            examples.extend(["reference-table", "table"])
            proofs.extend(["reference-table", "table-effective"])
        for names, d in ((examples, "examples"), (proofs, "proof")):
            for k in names:
                b.add(f"{d}/{k}.json", kit / d / (k + ".json"))
        if small:
            plan = read(a.selected / "selection.json")
            if (
                plan != read(kit / "proof/reference-box.json")["subnetwork"]
                or plan["retained"] != 20625679
                or len(plan["selected"]) != 7
            ):
                raise ValueError("Expected audited H/C/N/O subset")
            for name, h in plan["selected"].items():
                b.add("weights/" + name, a.selected / name, h)
            for name in ("b8m/manifest.json", "b8m/manifest.sha256", "selection.json"):
                b.add(
                    "weights/" + name,
                    a.selected / name,
                    digest(kit / "weights" / name) if name.startswith("b8m/") else None,
                )
        else:
            b.add("weights/reference.pt", kit / "weights/reference.pt", RELEASE[0])
    return b


def held(a):
    b = Bundle()
    b.add("README.md", DOC / "HOLDOUT.md")
    b.add("LICENSE", a.kit / "LICENSE")
    b.add("audit_coverage.py", DOC / "audit_coverage.py")
    for k in ("grouping", "geometry", "coverage"):
        b.tree(a.study / k, k, {".npz", ".json"})
    return b


def evidence(a):
    b = Bundle()
    sources = DOC.parent
    checkout = sources.parents[1]
    b.add("README.md", DOC / "EVIDENCE.md")
    b.add("LICENSE", a.kit / "LICENSE")
    b.tree(sources, "benchmarks/general_ff", {".py", ".md", ".in", ".toml", ".html", ".cjs"})
    b.tree(checkout / "interface/tests/general_ff", "interface/tests/general_ff", {".py", ".toml"})
    for path in (checkout / ".claude/specs").glob("general-ff-*.md"):
        if 5 <= int(path.name[11:13]) <= 21:
            b.add(".claude/specs/" + path.name, path)
    root = a.study
    for name in ("training.json", "split-check.json", "split-all.json"):
        f = (root / name).resolve(strict=True)
        if f.name != name or not f.is_relative_to(root.parent):
            raise ValueError("Unexpected split source")
        b.add("evidence/" + name, f)
    for part in (
        "initial-spec.md",
        "resident/manifest.json",
        "runs/b8mg/metrics.jsonl",
        "runs/b8mg/complete.json",
        "analysis/frozen.json",
        "analysis/tables.json",
        "analysis/controls.json",
        "analysis/training-tail.json",
        "coverage/manifest.json",
        "coverage/report.json",
        "geometry/report.json",
        "grouping/manifest.json",
        "grouping/rejected.json",
        "native/verification.json",
        "native/in.dynamics",
        "native/direct/in.compare",
        "native/include/in.compare",
        "results/bound.json",
        "results/bound-graph.json",
        "results/in.setup",
        "results/startup.json",
        "results/setup.json",
        "results/replay.json",
        "dimers/report.json",
        "dimers/pairs.json",
        "dimers/sites.json",
        "results/binding.json",
        "analysis/usage.json",
        "analysis/export-cost.json",
        "analysis/independent.json",
        "analysis/independent-references.json",
        "analysis/independent-records.json",
        "analysis/historical.json",
        "analysis/primary.json",
    ):
        if not a.audit or (root / part).is_file():
            b.add("evidence/" + part, root / part)
    for part in ("telemetry", "calibration/b8mg", "evidence", "proof"):
        b.tree(root / part, "evidence/" + part, {".json", ".csv", ".jsonl", ".md", ".py"})
    for path in sorted((root / "scale").glob("*/*")):
        if (
            path.name == "report.json"
            or path.name.startswith("in.")
            and not path.name.endswith(".log")
        ):
            b.add("evidence/" + str(path.relative_to(root)), path)
    for tag, folder, names in (
        (
            "20",
            a.ensemble,
            (
                "initial-spec.md",
                "analysis/generation.json",
                "analysis/frozen.json",
                "analysis/charges.json",
                "analysis/checks.json",
                "analysis/dual.json",
                "analysis/primary.json",
                "analysis/all.json",
                "analysis/all-records.json",
            ),
        ),
        (
            "21",
            a.distinct,
            (
                "initial-spec.md",
                "analysis/frozen.json",
                "analysis/static.json",
                "probes/selection.json",
                "probes/complete.json",
                "analysis/transfer.json",
                "analysis/transfer-records.json",
            ),
        ),
    ):
        for k in names:
            if not a.audit or (folder / k).is_file():
                b.add(f"evidence/{tag}/" + k, folder / k)
    b.add("evidence/analysis/graph-only.json", root / "analysis/graph-only.json")
    for part in (
        "diagnostics.md",
        "analysis/budget-primary.json",
        "analysis/budget-primary-records.json",
        "analysis/budget-paired.json",
        "analysis/budget-paired-records.json",
    ):
        if not a.audit or (a.distinct / part).is_file():
            b.add("evidence/21/" + part, a.distinct / part)
    if not a.audit:
        if not read(root / "analysis/usage.json")["all_deleted"]:
            raise ValueError("Incomplete job ledger")
        for k in ("general-ff-18.json", "general-ff-19.html", "general-ff-19.json"):
            b.add(k, a.destination / k)
        b.tree(root / "quality", "evidence/quality", {".txt", ".json"})
    return b


def run(a):
    full_checks(a)
    maker = {"native": native, "evidence": evidence, "holdout": held}
    archive = maker.get(a.kind, model)(a)
    if a.audit:
        for name, (src, h) in archive.items.items():
            v = src if isinstance(src, bytes) else src.read_bytes()
            if (h and hashlib.sha256(v).hexdigest() != h) or (
                not name.endswith(".pt") and PRIVATE.search(v)
            ):
                print("review", name)
        print(len(archive.items), "entries")
        return
    archive.write(a.destination / ("general-ff-19-" + a.kind + ".zip"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind", choices=("medium", "adapter", "hcno", "holdout", "native", "evidence")
    )
    for arg in ("study", "ensemble", "distinct", "kit", "selected", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())
