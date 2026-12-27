"""One receipt per counterpoise calculation, consolidated after each verified partition."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import molpy as mp
import numpy as np

from bonded_profiles import contact_panel as panel
from bonded_profiles import frozen
from field_response.common import digest, read, require

PANEL = "6a7481f8aa8b2eed1b7461db2972c3a1170bac4c4990c1086ba633a6f0531706"
PILOT = "42443772e924131ad4fa60db5e7fb15c3091d495211fba84f65567a29b87d564"

ARCHIVED_REFERENCE = "720750c7ba645bd189d802dc3c1a975f37ea63d57d4c352837f3b968deeeb686"
ARCHIVED_PILOT = "b197c726f81f97068efe4f10bef50ec4fbc7888c2ad5fbe8877460fb6595e39e"
ARCHIVED_TYPES = "2864593863f2788f40cdbc68ff63e528715fe1397a0d7b80056ea71e77e7f754"


class ArchivedRun(NamedTuple):
    """Producers of a read-only reference set and the comparison signing its labels."""

    comparison: str
    pilot: str = ARCHIVED_PILOT
    calculator: str = ARCHIVED_REFERENCE
    types: str = ARCHIVED_TYPES
    physics: str = frozen.PROGRAM["physics.py"]


# The fixed panel hash binds the old preparation program and the exact
# Cartesian inputs. The signed comparison binds the old lock and held data.
# The lock in turn binds preflight, selection, programs and development data.
PANEL_155 = "b0d0b5ebbe35641a12d66c124de6809adf8c2e6abe741b6bf4ec2eab10cf812d"
PANEL_158 = "4d50ff083fee591df22e775f55de4f843bca111a7377391003522edd57bace4b"
PANEL_159 = "8a3ec0fe2eb30b78e0f21e104cb2a2a4b2fe86756f567d043a2d4d8915850f27"
PANEL_160 = "47cf2d3a3f718936ba8210e3c9bf1696dd6f3222040114751531d74d1e57300f"
ARCHIVED = {
    PANEL_155: ArchivedRun("e7823c0eb41d2e0c9ae148017dce4a6a05c0189995d1e00e7917ed4c078b7371"),
    PANEL_158: ArchivedRun("b8bb6b94a43a598a9bfc1a16f333e0680d29a63b17721b8a15d76ad93f21f302"),
    PANEL_159: ArchivedRun("f047df16c708c49ae86f60398ee162a42a77c548297caed737b7b1f5cd12317c"),
    PANEL_160: ArchivedRun(
        "6e6038e001f8d876fc3024ba8c144afa9b98bec6cf4a6b2459f2156ef99070d4",
        pilot="42443772e924131ad4fa60db5e7fb15c3091d495211fba84f65567a29b87d564",
        calculator="1edb182cf1612f5cac969baf91d2b24604d8cde5fd57e11e2c93f2223f7c7728",
        types="b8fc9d369d585d5526a527ab06631769ba3eb248d473edcffe49427b9c3ff994",
        physics="9f076d6a810e6e5d5fdced30ab7c4b91eaf6993acceb1d666b8b94b391cba430",
    ),
}


def type_source(key):
    """Identify the typing code at fit time. Each replay retypes every site in registered()."""
    from bonded_profiles import vdw

    if key in ARCHIVED:
        return ARCHIVED[key].types
    require(key == PANEL, "Unregistered contact panel")
    return digest(vdw.__file__)


def archived_lock(root, key):
    """Authenticate the complete read-only record before replaying an older protocol."""
    folder = root / "records"
    comparison = read(folder / "comparison.json", ARCHIVED[key].comparison)
    note = read(folder / "lock.json", comparison["lock"])
    require(
        note["panel"] == key
        and note["types"] == type_source(key)
        and comparison["held"] == digest(folder / "held.json")
        and note["development"] == digest(folder / "development.json")
        and note["preflight"] == digest(folder / "checks.json")
        and note["parameters"] == digest(folder / "selected.json")
        and note["selection"] == digest(root / "evidence/selection.md"),
        "Altered historical contact data",
    )
    return note


def panel_key(root):
    stamp = digest(root / "records/panel.json")
    require(stamp == PANEL or stamp in ARCHIVED, "Unregistered contact panel")
    return stamp


def registered(root):
    """Verify both the frozen preparation and MolPy's interpretation of every atom."""
    import chemistry
    from bonded_profiles import vdw

    key = panel_key(root)
    doc = read(root / "records/panel.json", key)
    proof = doc["proof"]
    if key in ARCHIVED:
        archived_lock(root, key)
        require(proof["reference"] == ARCHIVED[key].calculator, "Different historical calculator")
    else:
        require(
            proof["reference"]
            == panel.REFERENCE
            == digest(Path(__file__).with_name("contact_reference.py"))
            and proof["program"] == digest(panel.__file__)
            and proof["molpy"] == mp.__version__
            and proof["extension"] == digest(mp._core.__file__)
            and proof["source"]["vdw.py"] == digest(vdw.__file__)
            and proof["source"]["chemistry.py"] == digest(chemistry.__file__)
            and proof["tie_atol"] == panel.TIE_ATOL,
            "Changed native contact preparation",
        )
    require(
        proof["spec"] == digest(root / "evidence/spec.md")
        and proof["plan"] == digest(root / "evidence/panel.md"),
        "Different input protocol",
    )
    for name, item in doc["molecules"].items():
        graph = chemistry.mapped_mol(item["mapped"])
        require(
            chemistry.numbers(graph) == item["z"]
            and chemistry.canonical_text(graph)
            == chemistry.canonical_text(chemistry.read_graph(name))
            and [vdw.NAMES[i] for i in vdw.assign(graph)] == item["types"],
            "Changed atom identity or type " + name,
        )
    return doc


def signature(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def install(path, obj):
    require(not path.exists(), "Refusing to replace a finished result")
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp = Path(f.name)
    try:
        require(read(tmp) == obj, "Failed receipt round trip")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def roster(root, held):
    doc = registered(root)
    rows = [r for r in doc["rows"] if (r["split"] == "held") == held]
    require(len(rows) == (192 if held else 384), "Bad reference split")
    return doc["molecules"], rows


def lock(root, rows):
    rec = root / "records"
    path = rec / "lock.json"
    key = panel_key(root)
    note = archived_lock(root, key) if key in ARCHIVED else read(path)
    if key == PANEL:
        require(
            note["labels"] == digest(__file__)
            and note["program"] == digest(Path(__file__).with_name("contact_fit.py"))
            and note["geometry"] == digest(panel.__file__),
            "Changed contact programs",
        )
    require(
        note["panel"] == key
        and note["selection"] == digest(root / "evidence/selection.md")
        and note["development"] == digest(rec / "development.json")
        and note["parameters"] == digest(rec / "selected.json")
        and set(note["predictions"]) == {r["uid"] for r in rows}
        and all(
            set(v) == {"original", "candidate"} and np.isfinite(list(v.values())).all()
            for v in note["predictions"].values()
        ),
        "Incomplete or altered forecasts",
    )
    return digest(path)


def setup(root, held, rows):
    key = panel_key(root)
    archived = ARCHIVED.get(key)
    pilot = archived.pilot if archived else PILOT
    original = read(root / "records/pilot-def2-tzvpd-2-water.json", pilot)
    require(
        original["proof"]["calculator"]["program"]
        == (archived.calculator if archived else panel.REFERENCE),
        "Different reference calculator",
    )
    return dict(
        panel=key,
        program=digest(__file__),
        calculator=original["proof"]["calculator"],
        lock=lock(root, rows) if held else None,
    )


def verify(entry, uid, item, proof):
    data = entry["result"]
    require(
        entry["uid"] == uid
        and entry["signature"] == signature([proof, uid, item, data])
        and data["shared"] is True
        and 0 < data["nao"] < data["naux"]
        and data["grid"] > 0
        and data["seconds"] > 0,
        "Bad provenance " + uid,
    )
    halves = (sum(item["z"][: item["n"]]), sum(item["z"][item["n"] :]))
    parts = data["parts"]
    for name, ne in zip(("ab", "a", "b"), (sum(halves), *halves), strict=True):
        row = parts[name]
        require(
            row["converged"] is True
            and isinstance(row["retry"], bool)
            and 0 < row["cycles"] <= 90
            and row["electrons"] == ne
            and 0 <= row["number_error"] < 1e-7
            and 0 <= row["overlap"] < 1e-10
            and row["energy"] < 0,
            "Bad SCF result " + uid,
        )
    for field, component in (("base", "energy"), ("d3", "dispersion")):
        raw = parts["ab"][component] - parts["a"][component] - parts["b"][component]
        require(abs(raw * proof["calculator"]["kcal"] - data[field]) < 1e-10, "Wrong CP sum")
    require(abs(data["base"] + data["d3"] - data["total"]) < 1e-12, "Wrong interaction energy")
    return data


def compute(args):
    tmp, folder, proof, uid, item = args
    path = folder / (uid + ".json")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=tmp, prefix=uid + "-") as d:
            os.environ["PYSCF_TMPDIR"] = d
            from bonded_profiles import contact_reference as ref

            ref.lib.param.TMPDIR = d
            require(ref.identity("def2-tzvpd", 2) == proof["calculator"], "Different QM setup")
            result = ref.compute(item)
            entry = dict(uid=uid, signature=signature([proof, uid, item, result]), result=result)
            verify(entry, uid, item, proof)
            install(path, entry)
    data = verify(read(path), uid, item, proof)
    print(uid, round(data["seconds"], 1), "s", flush=True)
    return uid


def report(root, held):
    return root / "records" / ("held.json" if held else "development.json")


def references(root, held):
    mols, rows = roster(root, held)
    note = read(report(root, held))
    proof = setup(root, held, rows)
    if proof["panel"] in ARCHIVED:
        # Each partition was signed by its own producer, which may predate
        # the later lock. Every payload and every Cartesian row is checked.
        frozen = archived_lock(root, proof["panel"])
        checks = read(root / "records/checks.json", frozen["preflight"])
        proof["program"] = frozen["labels"] if held else checks["labels"]
    require(note["proof"] == proof and len(note["rows"]) == len(rows), "Inconsistent records")
    for r in rows:
        uid = r["uid"]
        yield r, verify(note["rows"][uid], uid, panel.place(mols, r), proof)


def run(root, tmp, workers, held):
    require(panel_key(root) == PANEL, "Historical panels are read-only")
    mols, rows = roster(root, held)
    dest = report(root, held)
    proof = setup(root, held, rows)
    require(1 <= workers <= 8 and tmp.is_dir(), "Bad concurrency or scratch directory")
    folder = root / "qm"
    folder.mkdir(exist_ok=True)
    with (folder / "active.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = {r["uid"]: panel.place(mols, r) for r in rows}
        paths = {uid: folder / (uid + ".json") for uid in work}
        if not dest.exists():
            order = sorted(work, key=lambda u: (-sum(work[u]["z"]), u))
            args = [(tmp, folder, proof, u, work[u]) for u in order]
            with ProcessPoolExecutor(workers) as pool:
                require(list(pool.map(compute, args)) == order, "Missing reference")
            records = {uid: read(path) for uid, path in paths.items()}
            for uid, item in work.items():
                verify(records[uid], uid, item, proof)
            install(dest, dict(proof=proof, rows=records))
        require(len(list(references(root, held))) == len(work), "Incomplete readback")
        saved = read(dest)["rows"]
        for uid, path in paths.items():
            if path.exists():
                require(read(path) == saved[uid], "Different partial record " + uid)
                path.unlink()
        print(dest.name, len(saved), digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tmp", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--held", action="store_true")
    run(**vars(parser.parse_args()))
