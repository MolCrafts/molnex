"""Exercise the standalone optional 55A writer, including its fail-closed checks."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("directional_release.attach55")


def clean(api, tmp_path):
    src = tmp_path / "base"
    src.mkdir()
    xyz = [
        [-1.95, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [3.3, 0.0, 0.0],
        [4.5, 0.0, 0.0],
        [3.3, 1.2, 0.0],
        [3.3, -1.2, 0.0],
    ]
    left = dict(z=[6, 35], net=0, bonds=[[0, 1]], smiles="left")
    right = dict(z=[15, 6, 1, 1], net=0, bonds=[[0, 1], [0, 2], [0, 3]], smiles="right")
    settings = api.SETTINGS
    req = dict(
        **settings,
        steps=128,
        molecules=[dict(smiles="left", xyz=xyz[:2]), dict(smiles="right", xyz=xyz[2:])],
    )
    params = dict(
        initial=xyz,
        molecules=dict(left=left, right=right),
        base=api.R1,
        short_range_release=api.SHORT,
        settings=settings,
        cluster_spec=api.CLUSTER,
    )
    text = (
        "boundary f f f\n"
        + api.STYLE
        + "\npair_coeff * * amoeba system.prm system.key\ntimestep 0.1\n"
        "fix bodies all rigid/nve molecule\nrun 128\n"
    )
    (src / "system.in").write_text(text)
    atoms = "\n".join(
        f"{i} {1 if i < 3 else 2} {i} 0 {a} {b} {c}" for i, (a, b, c) in enumerate(xyz, 1)
    )
    types = "\n".join(f"{i} {i}" for i in range(1, 7))
    bonds = "1 1 1 2\n2 1 3 4\n3 1 3 5\n4 1 3 6"
    (src / "system.data").write_text(
        "test\n6 atoms\n4 bonds\n6 atom types\n1 bond types\n"
        "-8 8 xlo xhi\n-8 8 ylo yhi\n-8 8 zlo zhi\n\n"
        f"Atoms # amoeba\n\n{atoms}\n\nBonds\n\n{bonds}\n\nTinker Types\n\n{types}\n"
    )
    for k in ("system.key", "system.prm", "system.table"):
        (src / k).write_text("fixture")
    deck = dict(
        amoeba=True,
        taper=9.0,
        cut=12.0,
        steps=128,
        parameters=api.save(src / "parameters.json", params),
        files={k: api.digest(src / k) for k in api.NATIVE},
        cluster_spec=api.CLUSTER,
        network_calls_per_step=0,
    )
    api.save(
        src / "inference.json",
        dict(
            request=api.save(src / "request.json", req),
            deck=api.save(src / "deck.json", deck),
            base=api.R1,
            short_range=api.SHORT,
            arm="fine50_mutual",
            settings=settings,
            graphs=2,
            copies=2,
            cluster_spec=api.CLUSTER,
            graph_calls_per_step=0,
        ),
    )
    return src


def test_write(api, tmp_path):
    src = clean(api, tmp_path)
    raw, active = tmp_path / "raw", tmp_path / "on"
    api.execute(src, raw, "off")
    assert all((raw / k).read_bytes() == (src / k).read_bytes() for k in api.FILES)
    info = api.execute(src, active, "55A")
    deck = api.read(active / "deck.json", info["deck"])
    choice = api.read(active / "directional.json", deck["directional"])
    assert (
        choice["ids"] == [1, 2, 3]
        and choice["element"] == "Br"
        and choice["calls_per_step"] == 0
    )
    assert choice["contact"]["angle_deg"] == 180
    script = (active / "system.in").read_text()
    assert "1 3 hbond/dreiding/morse 2 i" in script and "pair_coeff 2 3 born " in script
    assert all(api.digest(active / k) == v for k, v in deck["files"].items())
    assert all(api.digest(src / k) == v for k, v in deck["files"].items() if k != "system.in")
    with pytest.raises(FileExistsError):
        api.execute(src, raw, "55A")
    with pytest.raises(ValueError, match="Already applied"):
        api.execute(active, tmp_path / "bad", "55A")
    with pytest.raises(ValueError):
        api.patch(script, [1, 2, 3], api.PARAMETERS["Br"])


@pytest.mark.parametrize(
    "bad",
    ["missing", "script", "request", "mode", "settings", "model", "rank", "step", "symlink"],
)
def test_refuse(api, tmp_path, bad):
    src = clean(api, tmp_path)
    info = api.read(src / "inference.json")
    if bad == "missing":
        (src / "system.key").unlink()
    if bad == "script":
        (src / "system.in").write_text("run 100000")
    if bad == "symlink":
        (src / "system.table").unlink()
        (src / "system.table").symlink_to(src / "system.prm")
    if bad == "request":
        (src / "request.json").write_text("{}")
    if bad == "settings":
        info["settings"]["polarization"] = False
    if bad == "model":
        info["short_range"] = "30A"
    if bad == "rank":
        info["settings"]["permanent_rank"] = 0
    if bad == "step":
        info["graph_calls_per_step"] = 1
    api.save(src / "inference.json", info)
    with pytest.raises(ValueError):
        api.execute(src, tmp_path / "bad", "55A" if bad != "mode" else "on")
    assert not (tmp_path / "bad").exists()


def test_geometry(api):
    ids = (0, 1, 2)
    for p in ((1.0, 0.0, 0.0), (3.0, float("nan"), 0.0), (0.0, 3.5, 0.0), (5.1, 0.0, 0.0)):
        with pytest.raises(ValueError):
            api.geometry([(-2.0, 0.0, 0.0), (0.0, 0.0, 0.0), p], ids, 12)
    assert (
        api.geometry([(2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-2.5, 0.0, 0.0)], ids, 12)[
            "distance_A"
        ]
        == 2.5
    )


def test_iodine_and_invalid_contacts(api, tmp_path):
    src = clean(api, tmp_path)
    p = api.read(src / "parameters.json")
    left, right = p["molecules"].values()
    left["z"][1] = 53
    assert api.sites(p) == ("I", (0, 1, 2), 2)
    right["net"] = -1
    with pytest.raises(ValueError):
        api.sites(p)
    right["net"] = 0
    left["z"][0] = 8
    with pytest.raises(ValueError):
        api.sites(p)
    left["z"][0] = 6
    right["bonds"].pop()
    with pytest.raises(ValueError):
        api.sites(p)


def test_geometry_limits(api):
    def triplet(angle):
        a = math.radians(angle)
        return [[2, 0, 0], [0, 0, 0], [3 * math.cos(a), 3 * math.sin(a), 0]]

    ids = (0, 1, 2)
    assert api.geometry(triplet(100), ids, 12)["angle_deg"] == pytest.approx(100)
    with pytest.raises(ValueError, match="below 100"):
        api.geometry(triplet(99.999), ids, 12)
    linear = [[2, 0, 0], [0, 0, 0], [-3, 0, 0]]
    for extra in ([0, 0.45, 0], [9, 0, 0]):
        with pytest.raises(ValueError, match="table range"):
            api.geometry([*linear, extra], ids, 12)
    api.geometry([*linear, [0, 0.45001, 0], [8.999, 0, 0]], ids, 12)


def test_bond_order_and_duplicates(api, tmp_path):
    params = api.read(clean(api, tmp_path) / "parameters.json")
    right = params["molecules"]["right"]
    right["bonds"] = [[3, 0], [2, 0], [1, 0]]
    assert api.sites(params) == ("Br", (0, 1, 2), 2)
    right["bonds"].append([0, 2])
    with pytest.raises(ValueError, match="Duplicate bond"):
        api.sites(params)
    right["bonds"][-1] = [2, 2]
    with pytest.raises(ValueError, match="Invalid bond"):
        api.sites(params)
