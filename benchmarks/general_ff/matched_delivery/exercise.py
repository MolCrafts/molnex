"""Exercise a separately unpacked CLI, without importing this repository's models."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np

FIXTURES = "0e35421b67ddd0fa097bbeea24dc927fc6b2f7a7bed78a6497962322af934ab2"
PERMANENT = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"
SHORT = "00c2db6bf322a658b76c8ef4797752eaf052811945bda3703b065013aa43310c"
MODELS = ("J", "S", "P")


def checked(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def case(row, label):
    keys = dict(molecules=row["molecules"], profile="gas16", steps=0, permanent_rank=2)
    if label != "J":
        keys.update(penetration=True, polarization=label == "P", short_range="78A")
    return keys


def compare(gold, new, kind):
    maximum = 0.0
    for key, entry in gold.items():
        actual = new[key]
        names = (
            ("z", "core", "bonds", "smiles", "grid", "net", "recipe", "coeff", "q")
            if kind == "J"
            else entry.keys()
        )
        for field in names:
            if field == "smiles":
                checked(actual[field] == entry[field], "Different molecule")
            else:
                want = np.asarray(entry[field])
                got = np.asarray(actual[field])
                if got.dtype.kind in "if" and want.dtype.kind in "if":
                    np.testing.assert_allclose(got, want, atol=1.0e-9, rtol=0)
                    if want.size:
                        maximum = max(maximum, float(abs(got - want).max()))
                else:
                    checked(actual[field] == entry[field], field)
    return maximum


def audit(meta, row, kind, req, folder):
    layout = load(folder / "deck.json")
    table = load(folder / "parameters.json")
    files = meta["files"]
    checked(
        not layout["steps"]
        and not layout["network_calls_per_step"]
        and not meta["graph_calls_per_step"]
        and meta["graphs"] == len({v["smiles"] for v in req["molecules"]})
        and meta["copies"] == len(req["molecules"])
        and sha(folder / "deck.json") == meta["deck"]
        and sha(folder / "parameters.json") == layout["parameters"]
        and all(sha(folder / f) == token for f, token in layout["files"].items()),
        "Unverified files",
    )
    checked(
        meta["static_readout"] == PERMANENT
        and meta["arm"] == "r2_k_joint"
        and meta["step"] == 2048
        and not any(name.startswith(("65A/", "60A/", "88A/")) for name in files),
        "Mixed parents",
    )
    if kind == "J":
        checked(
            not any(n.startswith("78A/") for n in files) and meta["short_range"] is None,
            "Wrong permanent parent",
        )
    else:
        arm = "half_mutual" if kind == "P" else "half_static"
        checked(
            meta["short_range"] == SHORT
            and meta["short_arm"] == arm
            and meta["short_step"] == (6656 if kind == "P" else 7168)
            and meta["settings"]["polarization"] == (kind == "P")
            and not meta["md_enabled"]
            and {n for n in files if n.startswith("78A/")}
            == {"78A/" + arm + ".npy", "78A/manifest.json"},
            "Wrong short-range selection",
        )
    checked(
        meta["axes"]["graph_sites"] + len(meta["axes"]["projected"]) == len(table["initial"]),
        "Unaccounted projection",
    )
    if "legacy" not in row:
        checked(not meta["axes"]["projected"], "Strict case used projection")
        return 0.0
    checked(row["elements"] == meta["elements"], "Different element set")
    return compare(row["legacy"]["P" if kind == "P" else "S"], table["molecules"], kind)


def run(kit, root, work, pin, part):
    fixtures = root / "records/fixtures.json"
    checked(sha(fixtures) == FIXTURES and sha(kit / "SHA256SUMS") == pin, "Wrong kit or data")
    spec = importlib.util.spec_from_file_location("ff", kit / "ff.py")
    ff = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff)

    def command(args):
        sys.argv = [str(kit / "ff.py"), *map(str, args)]
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                ff.main()
        finally:
            sys.path = list(dict.fromkeys(sys.path))
        return json.loads(text.getvalue())

    work.mkdir(parents=True, exist_ok=True)
    output = work / f"part{part}.json"
    checked(not output.exists(), "Completed before")
    results = {}
    for name, row in load(fixtures)["cases"].items():
        if (int(name[3:]) % 3 if name.startswith("dev") else 3) != part:
            continue
        for kind in MODELS:
            req = case(row, kind)
            api = "electrostatics" if kind == "J" else "cluster"
            label = name + "-" + kind
            base = work / label
            base.mkdir()
            src = base / "request.json"
            src.write_text(json.dumps(req, allow_nan=False))
            args = [api, src]
            plan = command([*args, "--plan"])
            for compact in (False, True) if name in ("abc", "www", "bw") else (False,):
                dest = base / ("compact" if compact else "deck")
                opt = ["--axes", "auto" if name.startswith("dev") else "graph"]
                if compact:
                    subset = base / "subset"
                    command([*args, "--slice", subset])
                    actual = {
                        f.relative_to(subset).as_posix(): sha(f)
                        for f in subset.rglob("*")
                        if f.is_file()
                    }
                    checked(actual == plan["files"], "Wrong physical subset")
                    opt += ["--weights", subset, "--compact"]
                written = command([*args, *opt, "--out", dest])
                saved = load(dest / "inference.json")
                checked(written == saved and saved["files"] == plan["files"], "Output disagreement")
                diff = audit(saved, row, kind, req, dest)
                tag = label + ("-compact" if compact else "")
                results[tag] = dict(
                    folder=str(dest.relative_to(work)),
                    output=sha(dest / "inference.json"),
                    request=sha(src),
                    difference=diff,
                    rigid=bool(saved["axes"]["projected"]),
                )
                print(tag, diff, len(saved["axes"]["projected"]), flush=True)
    for module in (
        "offline.matched",
        "native_rank.export",
        "rank_coulomb.selection",
        "offline.graph_axes",
    ):
        checked(
            Path(sys.modules[module].__file__).resolve().is_relative_to(kit.resolve()),
            "Import outside kit",
        )
    output.write_text(
        json.dumps(
            dict(part=part, kit=pin, source=FIXTURES, program=sha(Path(__file__)), records=results),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    print(sha(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    parser.add_argument("part", type=int, choices=range(4))
    run(**vars(parser.parse_args()))
