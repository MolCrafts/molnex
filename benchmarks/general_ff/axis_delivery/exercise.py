"""Exercise the unpacked distribution using only its code and third-party dependencies."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = "e78cf451c1ee90b1cdfb21584856a2b8d215e32478e846215e2107ac71a78a30"
VALID = "1d9bbfa69fc93411ce3c852ac002f49ce0938c69ee5447979d2d2a8db2c2a075"
CLI = "8814428e431f5480792dc89c0ee4605adb7cd997c2f3941afd30e07ec1d68e10"
AXES = "21c8d2ea17d39902a59242062d5d1e0ee1853482ef894b39ff3d831199d5116f"


def must(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cases(kit, root):
    index = root / "evidence/examples.json"
    must(sha(index) == HERE, "Different fixture index")
    record = json.loads(index.read_bytes())
    group = {}
    for name, pin in record["examples"].items():
        src = root / "requests" / (name + ".json")
        must(sha(src) == pin, "Changed source")
        group[name] = json.loads(src.read_bytes())
    for x in ("abc", "remap"):
        req = group[x]
        for r in range(3):
            for p in (0, 1):
                yield (
                    f"{x}-r{r}p{p}",
                    "cluster",
                    dict(req, permanent_rank=r, polarization=bool(p)),
                    ([], False),
                )
        yield x + "-exact", "cluster", req, (["--axes", "graph"], False)
        yield x + "-projected", "cluster", req, (["--axes", "projected"], False)
    for p in (0, 1):
        yield (
            f"water-p{p}",
            "cluster",
            dict(group["www"], polarization=bool(p)),
            (["--axes", "graph"], False),
        )
    for tag in (
        "cluster-60A-point",
        "cluster-65A-P",
        "cluster-65A-S",
        "energy-72A-r0",
        "energy-72A-r1",
        "energy-72A-r2",
    ):
        req = json.loads((kit / "requests" / (tag + ".json")).read_bytes())
        actor = "cluster" if tag.startswith("cluster") else "electrostatics"
        yield tag, actor, req, (["--axes", "graph"], False)
        if tag in ("cluster-65A-P", "energy-72A-r2"):
            yield tag + "-subset", actor, req, (["--axes", "graph", "--compact"], True)
    yield "abc-subset", "cluster", group["abc"], (["--compact"], True)
    co2 = dict(
        smiles="[O:1]=[C:2]=[O:3]", xyz=[[-1.16, 0.0, 3.4], [0.0, 0.0, 3.4], [1.16, 0.0, 3.4]]
    )
    yield (
        "rigid-limit",
        "cluster",
        dict(group["www"], molecules=[group["www"]["molecules"][0], co2]),
        ([], False),
    )


def run(kit, root, work, pin):
    index = root / "records/calibrate.json"
    must(
        sha(index) == VALID
        and sha(kit / "ff.py") == CLI
        and sha(kit / "src/offline/graph_axes.py") == AXES
        and sha(kit / "SHA256SUMS") == pin,
        "Unverified package",
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location("ff", kit / "ff.py")
    ff = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff)
    work.mkdir()

    def invoke(args):
        sys.argv = [str(kit / "ff.py"), *map(str, args)]
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                ff.main()
        finally:
            sys.path = list(dict.fromkeys(sys.path))
        return json.loads(text.getvalue())

    results = {}
    for name, actor, req, (options, sliced) in cases(kit, root):
        folder = work / name
        folder.mkdir()
        source = folder / "request.json"
        source.write_text(json.dumps(req, allow_nan=False))
        argv = [actor, source]
        if sliced:
            subset = folder / "subset"
            invoke([*argv, "--slice", subset])
            argv.extend(["--weights", subset])
        dest = folder / "deck"
        log = invoke([*argv, *options, "--out", dest])
        saved = json.loads((dest / "inference.json").read_bytes())
        must(
            saved == log
            and saved["deck"] == sha(dest / "deck.json")
            and saved["graph_calls_per_step"] == 0,
            "CLI evidence",
        )
        if req["permanent_rank"] and "projected" not in options:
            must(
                saved["axes"]["graph_sites"] > 0
                and bool(saved["axes"]["projected"]) == (name == "rigid-limit"),
                "Unexpected fallback",
            )
        else:
            must("axes" not in saved, "Expected legacy or rank zero")
        if name == "rigid-limit":
            rejected = folder / "rejected"
            try:
                invoke([*argv, "--axes", "graph", "--out", rejected])
            except SystemExit as exc:
                must(
                    "no stable exact native frame" in str(exc) and not rejected.exists(),
                    "Unclear strict rejection",
                )
            else:
                raise ValueError("Accepted non-exact axis")
        results[name] = dict(
            backend=actor,
            request=sha(source),
            output=sha(dest / "inference.json"),
            subset=sliced,
            options=options,
        )
        print(name, log.get("graphs"), log.get("axes", {}).get("forces"), flush=True)
    for name in (
        "offline.graph_axes",
        "native_rank.export",
        "native_flexible.axes_native",
        "rank_cluster.export",
        "rank_coulomb.export",
    ):
        must(
            Path(sys.modules[name].__file__).is_relative_to(kit / "src"),
            "Non-standalone module " + name,
        )
    out = work / "exports.json"
    out.write_text(
        json.dumps(
            dict(program=sha(Path(__file__)), approval=VALID, manifest=pin, results=results),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    print(sha(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "work"):
        parser.add_argument(k, type=Path)
    parser.add_argument("pin")
    run(**vars(parser.parse_args()))
