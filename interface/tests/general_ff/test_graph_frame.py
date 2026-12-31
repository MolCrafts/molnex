"""Qualification of local-frame encoding, rejection and virtual work."""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    folder = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for child in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "matched",
        "medium",
        "",
    ):
        monkeypatch.syspath_prepend(str(folder / child))
    return importlib.import_module


def example():
    mol = dict(
        tinker=[1, 2, 3, 4],
        z=[7, 6, 1, 1],
        q=[-0.3, 0.1, 0.1, 0.1],
        bonds=[[0, 1], [0, 2], [0, 3]],
        recipe=[[4, 1, 2, 3], [2, 0, 1, 1], [2, 0, 2, 2], [2, 0, 3, 3]],
        coeff=[[0.08, 0.1, 0.03, -0.02, 0.001]] + [[0.0] * 5 for _ in range(3)],
        frames=[dict(atoms=[1, 2], mu=[0.0, 0.0, 0.0], theta=np.zeros((3, 3)).tolist())]
        + [{} for _ in range(3)],
    )
    xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, -0.1], [-1.0, 1.0, -0.1]]
    rows = ["multipole 1 2 3 -0.3", " 0 0 0", " 0", " 0 0", " 0 0 0"]
    rows.extend(f"multipole {i} 1 0.1\n 0 0 0\n 0\n 0 0\n 0 0 0" for i in (2, 3, 4))
    params = dict(
        molecules={"mol": mol},
        initial=xyz,
        units=["angstrom", "e", "kcal/mol"],
        convention="Buckingham",
        dipole_unit="e angstrom",
        quadrupole_unit="e angstrom^2",
        profile="gas16",
        settings=dict(permanent_rank=2),
        interaction=dict(rigid_only=True),
        axis_policy=dict(
            requested="auto",
            atoms=4,
            projected=[dict(molecule="mol", atom_id=1, rule=4)],
            reduced=[],
        ),
    )
    return params, "\n".join(rows) + "\n"


def test_rule_masks_and_units(module):
    conv = module("graph_frame.convert")
    p, text = example()
    mol = p["molecules"]["mol"]
    x = np.array(p["initial"])
    native, summary = conv.rewrite(p, text)
    assert summary["graph_sites"] == 4 and not summary["projected"]
    assert len(summary["recovered"]) == 1
    header = native.splitlines()
    assert header[0].startswith("multipole-mnx-pair 1 2 3 4 ")
    assert header[5:] == text.splitlines()[5:]
    np.testing.assert_allclose(np.fromstring(header[1], sep=" ") * conv.ANGSTROM, [0.0, 0.0, 0.1])
    np.testing.assert_allclose(np.diag(mol["frames"][0]["theta"]), [-0.03, 0.01, 0.02])
    for code in (5, 6, 7):
        mol["recipe"][0] = [code, 1, 2, 0 if code == 7 else 3]
        val = conv.rule(mol, 0, x)
        assert val["atoms"] == ([1, 2] if code == 7 else [1, 2, 3])
        assert val["mu"] == [0.0, 0.0, 0.1 if code == 5 else 0.0]
        np.testing.assert_allclose(np.diag(val["theta"]), [-0.01, -0.01, 0.02])


def test_unconvertible_inputs(module):
    conv = module("graph_frame.convert")
    for key, val in (
        ("convention", "traceless"),
        ("dipole_unit", "Debye"),
        ("quadrupole_unit", "e bohr^2"),
        ("profile", "cell"),
        ("units", ["nm", "e", "kJ/mol"]),
    ):
        params, raw = example()
        params[key] = val
        with pytest.raises(ValueError):
            conv.rewrite(params, raw)
    for mode in (
        "rank",
        "mismatch",
        "missing",
        "duplicate",
        "charge",
        "wrong-axes",
        "unconnected",
        "ill-conditioned",
        "unexpected-rule",
    ):
        params, raw = example()
        row = params["molecules"]["mol"]
        if mode == "rank":
            params["settings"]["permanent_rank"] = 1
        if mode == "mismatch":
            raw = raw.replace(" 0 0 0", " 0 0 1", 1)
        if mode == "missing":
            params["axis_policy"]["projected"] = []
        if mode == "duplicate":
            params["axis_policy"]["projected"] *= 2
        if mode == "charge":
            row["q"][0] = 0.3
        if mode == "wrong-axes":
            params["axis_policy"]["requested"] = "projected"
        if mode == "unconnected":
            row["bonds"].pop()
        if mode == "ill-conditioned":
            params["initial"][3] = params["initial"][2]
        if mode == "unexpected-rule":
            row["recipe"][0][0] = 1
        with pytest.raises(ValueError):
            conv.rewrite(params, raw)


def test_atomic_conversion_and_manifest(module, tmp_path):
    conv = module("graph_frame.convert")
    params, prm = example()
    src = tmp_path / "source"
    src.mkdir()
    out = tmp_path / "out"
    files = {}
    for name in conv.FILES:
        path = src / name
        path.write_text(prm if name == "system.prm" else name)
        files[name] = conv.digest(path)
    deck = dict(
        files=files,
        steps=0,
        amoeba=True,
        network_calls_per_step=0,
        parameters=conv.store(src / "parameters.json", params),
    )
    info = dict(
        axes=params["axis_policy"],
        settings=params["settings"],
        graph_calls_per_step=0,
        deck=conv.store(src / "deck.json", deck),
    )
    conv.store(src / "inference.json", info)
    token = conv.convert(src, out)
    assert conv.load(out / "inference.json", token)["requires_graph_frame"]
    assert conv.digest(src / "system.prm") == files["system.prm"]
    with pytest.raises(FileExistsError):
        conv.convert(src, out)
    (src / "system.table").write_text("corrupt")
    with pytest.raises(ValueError, match="Modified"):
        conv.convert(src, tmp_path / "fail")
    assert not (tmp_path / "fail").exists()


def test_overlay_needs_known_source(module, tmp_path):
    b = module("graph_frame.build")
    (tmp_path / "amoeba_file.cpp").write_text("unverified")
    with pytest.raises(ValueError, match="Expected"):
        b.overlay(tmp_path, tmp_path / "new")
    assert not (tmp_path / "new").exists()


@pytest.mark.skipif(
    not shutil.which("c++"), reason="C++17 compiler required for the optional AMOEBA extension"
)
def test_virtual_work_cpp_vs_torch(module, tmp_path):
    probe = module("graph_frame.verify")
    fn, _ = probe.library(tmp_path / "kernel")
    rng = np.random.default_rng(4115)
    x = np.array(example()[0]["initial"])
    for kind in probe.KINDS:
        diff = probe.one(fn, kind, x, rng.normal(size=5), rng)
        assert diff["ad"] < 1.0e-10 and diff["difference"] < 1.0e-8
        with pytest.raises(ValueError, match="Undefined"):
            fn(kind, np.zeros((4, 3)), np.ones(3))
