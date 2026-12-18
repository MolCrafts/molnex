"""Join the two complete, immutable LAMMPS checks and quantify switching effects."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from contact_check import panel, story
from nonbonded.identity import digest, read, save

GAS_SPEC = "102dd060eca599d90d4a07bb6e5a4dc35479996f47a8589dc6f7216d35f68c0c"
GAS_GRID = "5710bb025b6f6f33793284b126e1c6be6c426bd730eeabdacb74344fc31dd26d"
REBUILT = "0b548677afd2e1b68824b883b5ccb4c1c4b7b0c361bd92f729c393bfa8bea4ef"
FINAL_REBUILT = "f31804474d96f6caf689cd5acd188bd267b295b98850d3d3b1eb95076f0f22e2"
PROGRAM_B = "1ac6399b739aa7ea5d4611109f901e361def9888c42ade36c6f5b047625ca4a8"
PROGRAM_C = "294e58341bff9f18bbfca053026e0c4ff7a474a5e324c24ea19b904005e0d244"


def rows(records, kind):
    for case in records:
        if kind == "default" and case["reason"]:
            continue
        for method, mode in (("p27", "mutual"), ("s27", "static")):
            yield str(case["number"]) + "-" + mode, method, mode, case


def inspect_one(path, proof, build, name, case, method, mode, kind):
    gas = kind == "gas"
    stamp = proof["checks"][build + "/" + name]
    target = path / "trial" / build / name
    result = read(target / "audit.json", stamp["digest"])
    folder = path / "decks" / name
    sha = proof["decks"][name]
    infer = read(folder / "inference.json", sha)
    deck = read(folder / "deck.json", infer["deck"])
    req = read(folder / "request.json", infer["request"])
    params = read(folder / "parameters.json", deck["parameters"])
    expected = dict(case["request"], mode=mode)
    if gas:
        expected.update(profile="gas14")
    errors = result["errors"]
    change = result["engine"] - case[method]
    net = np.linalg.norm(np.array(result["fragment_force"]) - case["f_" + method])
    overlap = result["check"]["contact"]
    if (
        not result["passed"]
        or not stamp["passed"]
        or sha != result["source"]
        or req != expected
        or deck["steps"] != 0
        or deck["network_calls_per_step"]
        or infer["graph_calls_per_step"]
        or infer["signed"] != panel.RELEASE
        or params["frozen"] != panel.RELEASE
        or params["polarization"] != (method == "p27")
        or params["bare_internal"] != result["offset"]
        or deck["taper"] != (14.0 if gas else 9.0)
        or deck["cut"] != (17.0 if gas else 12.0)
        or any(digest(folder / k) != v for k, v in deck["files"].items())
        or result["target"] != case["total"]
        or result["untruncated"] != case[method]
        or result["untruncated_force"] != case["f_" + method]
        or result["delta_cut"] != change
        or not abs(result["delta_cut_right"] - net) < 1e-11
        or not abs(overlap["closest_A"] - case["nearest"]) < 1e-10
        or not abs(result["check"]["maximum_A"] - case["farthest"]) < 1e-10
        or overlap["outside"]
        or overlap["near"] + overlap["switch"] != deck["pairs"]
        or any(not 0 <= value <= 1e-5 for value in errors.values())
        or digest(target / "frames.dump") != result["snapshot"]
        or digest(target / "log.lammps") != result["log"]
        or (gas and (overlap["switch"] or abs(change) > 1e-4 or net > 1e-4))
    ):
        raise ValueError((kind, build, name))
    logged = (target / "log.lammps").read_text()
    if (
        "ERROR:" in logged
        or "WARNING:" in logged
        or "for 0 steps with" not in logged
        or "unfix evaluate" not in logged
        or "fix bodies" in logged
    ):
        raise ValueError(("Unverified single point", kind, name))
    return dict(
        engine=result["engine"],
        delta=change,
        net=float(net),
        energy=errors["energy"],
        force=errors["atomic_force"],
        parts=errors["parts"],
        total_force=errors["net"],
        switched=overlap["switch"],
        offset=result["offset"],
        snapshot=result["snapshot"],
    )


def summarize(items):
    answer = dict(n=len(items), switched=sum(i["switched"] > 0 for i in items.values()))
    for name in ("energy", "parts", "force", "delta", "net", "total_force"):
        cols = {k: abs(row[name]) for k, row in items.items()}
        largest = max(cols, key=cols.get)
        answer[name] = cols[largest]
        answer[name + "_case"] = largest
        answer[name + "_p95"] = float(np.quantile(list(cols.values()), 0.95))
    return answer


def merge(root, gas, rebuilt, default_sha, gas_sha):
    plan = read(root / "records/full.json", story.PLAN)
    before = read(root / "evidence/recompile.json", REBUILT)
    after = read(rebuilt, FINAL_REBUILT)
    if before["cases"] != after["cases"] or len(before["cases"]) != 34:
        raise ValueError("Changed normal decks")
    default = read(root / "evidence/retest-results.json", default_sha)
    wide = read(gas / "results.json", gas_sha)
    if (
        default["code"] != PROGRAM_B
        or wide["program"] != PROGRAM_C
        or wide["protocol"] != GAS_SPEC
        or wide["grid"] != GAS_GRID
        or wide["extra"] != [158, 297, 1325]
        or digest(root / "evidence/gas.md") != GAS_SPEC
        or digest(root / "evidence/grid.md") != GAS_GRID
        or default["binary"] != wide["binary"]
        or default["comparison"] != wide["code"]["native_shef"]
    ):
        raise ValueError("Changed gas protocol or binary")
    output = dict(
        plan=story.PLAN,
        release=panel.RELEASE,
        program=digest(Path(__file__)),
        digests=dict(default=default_sha, gas=gas_sha, recompiled=FINAL_REBUILT, **wide["binary"]),
        cases={},
        summary={},
    )
    for kind, folder, proof, extra in [
        ("default", root / "retest", default, {158, 1325}),
        ("gas", gas, wide, {158, 297, 1325}),
    ]:
        inventory = list(rows(plan["records"], kind))
        n = 976 if kind == "default" else 1028
        if (
            proof["plan"] != story.PLAN
            or proof["failures"]
            or len(inventory) != n
            or len(proof["decks"]) != n
            or len(proof["checks"]) != n + 2 * len(extra)
        ):
            raise ValueError("Incomplete native results")

        def check(item, folder=folder, kind=kind, proof=proof, extra=extra):
            name, method, mode, case = item
            row = inspect_one(folder, proof, "fftw", name, case, method, mode, kind)
            if case["number"] in extra:
                other = inspect_one(folder, proof, "direct", name, case, method, mode, kind)
                if other != row:
                    raise ValueError("Direct/FFTW difference: " + name)
            return row

        results = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for item, row in zip(inventory, pool.map(check, inventory), strict=True):
                name, method, mode, case = item
                rec = output["cases"].setdefault(str(case["number"]), {}).setdefault(method, {})
                if "default" in rec and row["offset"] != rec["default"]["offset"]:
                    raise ValueError("Changed isolated monomer constant")
                row.pop("snapshot")
                rec[kind] = row
                results[name] = row
        output["summary"][kind] = summarize(results)
        print(kind, output["summary"][kind], flush=True)
    if len(output["cases"]) != 514:
        raise ValueError("Missing cases")
    print(save(root / "evidence/all-native.json", output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "gas", "rebuilt"):
        p.add_argument(name, type=Path)
    p.add_argument("default_sha")
    p.add_argument("gas_sha")
    merge(**vars(p.parse_args()))
