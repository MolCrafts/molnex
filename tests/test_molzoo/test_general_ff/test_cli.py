"""CLI transactions and weight-free reuse, including a fresh Python process."""

import json
import subprocess
import sys
from pathlib import Path

import molpy as mp
import numpy as np
import pytest

from molzoo import general_ff
from molzoo.general_ff import chemistry, cli, render
from molzoo.general_ff.electrostatics import tables
from molzoo.general_ff.supervision import UNITS
from molzoo.general_ff.validation import encode, publish


def test_no_output_on_invalid_json_or_late_geometry_failure(tmp_path, local_models, capsys):
    topology = tmp_path / "topology.json"
    poses = tmp_path / "poses.json"
    poses.write_bytes(encode({"instances": []}))
    out = tmp_path / "result"
    expected = set(tmp_path.iterdir())
    for text, why in (
        ('{"templates":{"a":"O","a":"CCO"}}', "Duplicate"),
        ('{"templates":{"a":NaN}}', "Unexpected"),
        ('{"templates":{"a":"CCO"}}', "coordinates"),
    ):
        topology.write_text(text)
        with pytest.raises(SystemExit) as error:
            cli.main(
                ["build", "--topology", str(topology), "--poses", str(poses), "--out", str(out)]
            )
        assert error.value.code == 2
        assert why in capsys.readouterr().err
        assert set(tmp_path.iterdir()) == expected | {topology}


def test_existing_directory_file_and_dangling_link_are_preserved(tmp_path):
    for dest in ("file", "folder", "link"):
        path = tmp_path / dest
        if dest == "link":
            path.symlink_to(tmp_path / "missing")
        elif dest == "folder":
            path.mkdir()
        else:
            path.write_text("old")
        with pytest.raises(FileExistsError):
            with publish(path):
                pytest.fail("Output was already occupied")
    assert (tmp_path / "file").read_text() == "old"
    assert (tmp_path / "folder").is_dir() and (tmp_path / "link").is_symlink()
    path = tmp_path / "taken"
    with pytest.raises(FileExistsError):
        with publish(path) as pending:
            pending.mkdir()
            path.write_text("other writer")
    assert path.read_text() == "other writer"
    assert not list(tmp_path.glob(".molnex-*"))


def test_build_all_conventions_and_read_only_cli(tmp_path, local_models, capsys, monkeypatch):
    monkeypatch.setenv("MOLNEX_FF_KIT", str(tmp_path))
    out = tmp_path / "six"
    cli.main(
        [
            "build",
            "--smiles",
            "CCO",
            "--example",
            "--batched",
            "--profile",
            "internal",
            "--profile",
            "gaff2",
            "--profile",
            "opls-aa",
            "--readout",
            "spice",
            "--readout",
            "joint",
            "--out",
            str(out),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert len(report) == 6 and {p.name for p in out.iterdir()} == set(report)
    for name, info in report.items():
        assert info["batched"] and info["native"] and info["example_geometry"]
        table = render.read_table(out / name)
        assert table["profile"] == info["profile"]
        assert (out / name / "native/system.in").is_file()
    with pytest.raises(SystemExit):
        cli.main(["build", "--smiles", "O", "--out", str(out)])
    assert "already exists" in capsys.readouterr().err
    assert len(render.read_table(out / "spice-internal")["templates"]["molecule"]["z"]) == 9


def test_sdf_uses_molpy_and_preserves_heavy_atom_positions(tmp_path, local_models, capsys):
    path = tmp_path / "alcohol.sdf"
    heavy = chemistry.read_graph("CCO")
    heavy.coords = chemistry.coordinates(chemistry.prepare("CCO")[1], 140)[:3]
    frame = heavy.to_frame()
    frame.meta["sdf_dimension"] = "3D"
    mp.io.write_sdf(path, frame)
    data, poses = cli.read_sdf(path)
    atoms = poses["instances"][0]["atoms"]
    assert len(atoms) == 9
    np.testing.assert_allclose(np.array(atoms)[:3, 2:], heavy.coords, atol=5.1e-5)
    out = tmp_path / "result"
    cli.main(["build", "--sdf", str(path), "--out", str(out)])
    assert json.loads(capsys.readouterr().out)["native"]
    row = render.read_table(out)["templates"]["molecule"]
    assert row["smiles"] == data["templates"]["molecule"]
    path.write_bytes(path.read_bytes() * 2)
    with pytest.raises(ValueError, match="one SDF"):
        cli.read_sdf(path)


def test_render_and_contact_cli_run_without_weights_or_torch(tmp_path, local_models, capsys):
    top = tmp_path / "top.json"
    top.write_bytes(encode({"templates": {"water": chemistry.explicit_smiles("O")}}))
    poses = tmp_path / "poses.json"
    atoms = [
        [[1, 8, x, 0, 0], [2, 1, x + 0.957, 0, 0], [3, 1, x - 0.239, 0.927, 0]] for x in (0, 5)
    ]
    poses.write_bytes(
        encode(
            {
                "steps": 0,
                "instances": [{"template": "water", "atoms": a} for a in atoms],
            }
        )
    )
    for command in ("build", "electrostatics"):
        cli.main([command, "--topology", str(top), "--out", str(tmp_path / command)])
    assert len(capsys.readouterr().out.splitlines()) == 2
    electro = tmp_path / "electrostatics"
    tables.validate(tables.read_table(electro))
    source = Path(general_ff.__file__).resolve().parents[2]
    runtime = Path(mp.__file__).resolve().parents[1]
    process = subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            """
import sys
sys.path[:0] = sys.argv[1:]
from molzoo.general_ff import cli
cli.main(["--kit", "absent", "render", "--table", "build", "--poses", "poses.json",
          "--out", "native", "--steps", "12"])
cli.main(["contacts", "--table", "build", "--poses", "poses.json", "--forces"])
cli.main(["electrostatic-render", "--table", "electrostatics", "--poses", "poses.json",
          "--out", "points"])
assert "torch" not in sys.modules
""",
            str(source),
            str(runtime),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert process.returncode == 0, process.stderr
    deck, contact, point = map(json.loads, process.stdout.splitlines())
    assert deck["steps"] == 12 and "system.in" in deck["files"]
    assert contact["atom_pairs"] == 9 and len(contact["forces_kcal_per_A"]) == 6
    assert point["steps"] == 0 and (tmp_path / "points/system.in").is_file()
    (electro / "parameters.json").write_text("{}")
    with pytest.raises(ValueError, match="Edited compact table"):
        tables.read_table(electro)


def test_fit_resume_and_export_an_experimental_readout(tmp_path, local_models, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text, mol = chemistry.prepare("CCO")
    x = chemistry.coordinates(mol, 140)
    frames = np.stack([x * f for f in np.linspace(0.99, 1.01, 6)])
    row = dict(
        atomic_numbers=mol.atomic_numbers().tolist(),
        positions=frames.tolist(),
        energies=np.arange(6).tolist(),
        forces=np.zeros_like(frames).tolist(),
    )
    Path("top.json").write_bytes(encode(dict(templates=dict(ethanol=text))))
    labels = dict(units=UNITS, templates=dict(ethanol=row))
    args = ["fit", "--topology", "top.json", "--labels", "labels.json"]

    def call(options):
        cli.main(options)
        return json.loads(capsys.readouterr().out)

    file = Path("labels.json")
    file.write_bytes(encode(dict(labels, units=dict(UNITS, positions="bohr"))))
    with pytest.raises(SystemExit):
        cli.main([*args, "--steps", "1", "--out", "first.pt"])
    assert "units" in capsys.readouterr().err
    assert not Path("first.pt").exists()
    file.write_bytes(encode(labels))
    first = call([*args, "--steps", "1", "--out", "first.pt"])
    assert first["templates"] == 1 and first["frames"] == 6 and first["excluded"] == 0
    second = call([*args, "--steps", "1", "--resume", "first.pt", "--out", "resumed.pt"])
    full = call([*args, "--steps", "2", "--out", "full.pt"])
    assert full["model_sha256"] == second["model_sha256"] != first["model_sha256"]
    assert full["last_batch"] == second["last_batch"]
    assert full["first_batch"] == first["first_batch"]
    file.unlink()
    build = ["build", "--smiles", "CC", "--out", "candidate", "--candidate", "resumed.pt"]
    with pytest.raises(SystemExit):
        cli.main([*build, "--readout", "joint"])
    assert "Candidates" in capsys.readouterr().err
    report = call(build)
    assert report["experimental"] and report["readout"] == "candidate"
    table = render.read_table("candidate")
    assert table["experimental"] and table["source"] == full["model_sha256"]
    assert report["model_sha256"] == table["source"]
    render.PreparedTable(table)
