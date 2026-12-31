"""Shared force-field definitions retain native bindings, options, arrays and exceptions."""

import molpy as mp
import numpy as np
import pytest
from molpy.ff.forcefield import ForceField

from molpot import ForceField as MolPotForceField


def _energy_forces(frame, ff):
    return mp.ff.PotentialCompiler(ff).compile(frame).evaluate(frame)


def _chain(family, field_type=ForceField):
    """Four atoms give one 1–4 interaction after all shorter pairs are excluded."""
    ff = field_type(family, units="real")
    atom = ff.def_style("atom", "full")
    carbon = atom.def_type("C", mass=12.011)
    oxygen = atom.def_type("O", mass=15.999)
    lj_weight, coul_weight = {
        "OPLS": (0.5, 0.5),
        "GAFF2": (0.5, 1 / 1.2),
        "CHARMM": (1.0, 1.0),
    }[family]
    ff.set_special_bonds([0.0, 0.0, lj_weight], [0.0, 0.0, coul_weight])
    ff.def_style("bond", "harmonic").def_type("stretch", carbon, oxygen, k=90.0, r0=1.47)
    torsion_atoms = (carbon, oxygen, carbon, oxygen)
    if family == "OPLS":
        ff.def_style("dihedral", "opls").def_type(
            "torsion", *torsion_atoms, k1=1.1, k2=-0.4, k3=0.35, k4=0.12
        )
    else:
        ff.def_style("dihedral", "periodic").def_type(
            "torsion",
            *torsion_atoms,
            k1=0.3,
            periodicity1=2,
            phase1=30.0,
            k2=0.7,
            periodicity2=3,
            phase2=180.0,
        )

    if family == "CHARMM":
        lj = ff.def_style(
            "pair",
            "lj/charmm",
            {"inner": 8.0, "cutoff": 10.0, "mixing": "arithmetic", "one_four": "epsilon14"},
        )
        lj.def_type("C-O", carbon, oxygen, epsilon=0.2, sigma=3.0, epsilon14=0.12, sigma14=2.8)
        ff.def_style("angle", "charmm").def_type(
            "bend", carbon, oxygen, carbon, k=50.0, theta0=115.0, k_ub=15.0, r_ub=2.4
        )
    else:
        mixing = "geometric" if family == "OPLS" else "arithmetic"
        lj = ff.def_style("pair", "lj/cut", {"cutoff": 10.0, "mixing": mixing})
    lj.def_type("C", carbon, epsilon=0.08, sigma=3.1)
    lj.def_type("O", oxygen, epsilon=0.14, sigma=2.9)
    ff.def_style("pair", "coul/cut", {"cutoff": 10.0, "coulomb": 332.06371, "dielectric": 1.0})
    frame = mp.Frame(
        blocks={
            "atoms": {
                "x": [0.0, 1.4, 2.2, 3.5],
                "y": [0.0, 0.0, 1.2, 1.4],
                "z": [0.0, 0.0, 0.0, 0.8],
                "type": ["C", "O", "C", "O"],
                "charge": [0.3, -0.2, 0.1, -0.2],
            },
            "bonds": {"atomi": [0, 1, 2], "atomj": [1, 2, 3], "type": ["stretch"] * 3},
            "dihedrals": {
                "atomi": [0],
                "atomj": [1],
                "atomk": [2],
                "atoml": [3],
                "type": ["torsion"],
            },
            "pairs": {
                "atomi": [0, 0, 0, 1, 1, 2],
                "atomj": [1, 2, 3, 2, 3, 3],
                "n_bonds": [1, 2, 3, 1, 2, 1],
            },
        }
    )
    if family == "CHARMM":
        frame["angles"] = {"atomi": [0], "atomj": [1], "atomk": [2], "type": ["bend"]}
    if family == "GAFF2":
        # A per-pair override of the usual SCEE, active only for the 1–4 row.
        mask = np.asarray(frame["pairs"]["n_bonds"]) == 3
        frame["pairs"].insert("coul_scale", np.full(6, 0.7), mask)
    return frame, ff


class TestSharedForceField:
    @pytest.mark.parametrize("family", ["OPLS", "GAFF2", "CHARMM"])
    @pytest.mark.parametrize("field_type", [ForceField, MolPotForceField], ids=["molpy", "molpot"])
    def test_native_copy_preserves_family_parameters_and_forces(self, family, field_type):
        frame, ff = _chain(family, field_type)
        restored, restored_ff = frame.copy(), ff.copy()

        assert (restored_ff.name, restored_ff.units) == (ff.name, ff.units)
        assert restored_ff.special_bonds == ff.special_bonds
        for style in ff.get_styles(mp.ff.forcefield.Style):
            new_style = restored_ff.get_style(style.category, style.name)
            assert new_style.params == style.params
            for row in style.get_types():
                new_row = new_style.get_type_by_name(row.name)
                assert new_row.params == row.params
                assert [t.name for t in new_row.endpoints] == [t.name for t in row.endpoints]
        for block in frame.keys():
            for column in frame[block].keys():
                np.testing.assert_array_equal(restored[block][column], frame[block][column])
                np.testing.assert_array_equal(
                    restored[block].validity(column), frame[block].validity(column)
                )

        for z in [0.8, -0.5]:
            for current in [frame, restored]:
                current["atoms"]["z"] = [0.0, 0.0, 0.0, z]
            expected_e, expected_f = _energy_forces(frame, ff)
            energy, forces = _energy_forces(restored, restored_ff)
            np.testing.assert_allclose(energy, expected_e, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(forces, expected_f, atol=1e-12, rtol=0.0)

    def test_edit_only_affects_the_selected_type_and_owns_its_data(self):
        frame, ff = _chain("OPLS")
        bond = ff.get_style("bond", "harmonic")
        original = bond.get_type_by_name("stretch")
        bond.def_type("other", *original.endpoints, k=180.0, r0=1.5)
        frame["bonds"]["type"] = ["stretch", "other", "other"]
        before_energy, before_forces = _energy_forces(frame, ff)
        edited = ff.copy()
        edited.get_style("bond", "harmonic").get_type_by_name("stretch").set(k=150.0)
        assert original.params["k"] == 90.0
        assert edited.get_style("bond", "harmonic").get_type_by_name("other").params["k"] == 180.0

        energy, forces = _energy_forces(frame, edited)
        # The selected bond lies along +x. Changing only K adds ΔK(r-r0)².
        delta_k, extension = 60.0, 1.4 - 1.47
        assert energy - before_energy == pytest.approx(delta_k * extension**2)
        delta_f = np.zeros((4, 3))
        delta_f[:2, 0] = [2 * delta_k * extension, -2 * delta_k * extension]
        np.testing.assert_allclose(forces - before_forces, delta_f, atol=1e-12)

    def test_type_edit_preserves_frame_overrides_and_reports_lammps_conflict(self, tmp_path):
        frame, ff = _chain("OPLS")
        mask = np.array([False, True, False])
        frame["bonds"].insert("k", np.full(3, 125.0), mask)
        bond = ff.get_style("bond", "harmonic").get_type_by_name("stretch")
        bond.set(k=10.0)
        assert frame["bonds"]["k"][1] == 125.0
        np.testing.assert_array_equal(frame["bonds"].validity("k"), mask)
        with pytest.raises(ValueError, match="bonds.*k"):
            mp.io.write_lammps_inputs(tmp_path, frame=frame, forcefield=ff)

    def test_cmap_edit_preserves_grid_axes_and_owns_the_array(self):
        ff = ForceField("cmap", units="real")
        carbon = ff.def_style("atom", "full").def_type("C", mass=12.011)
        grid = np.arange(16, dtype=np.float64).reshape(4, 4) / 8
        ff.def_style("cmap", "charmm").def_type("map", *[carbon] * 5, grid=grid)
        frame = mp.Frame(
            blocks={
                "atoms": {
                    "x": [0.0, 1.4, 2.2, 3.5, 3.8],
                    "y": [0.0, 0.0, 1.2, 1.4, 2.6],
                    "z": [0.0, 0.0, 0.0, 0.8, 0.3],
                    "type": ["C"] * 5,
                },
                "cmaps": {
                    "atomi": [0],
                    "atomj": [1],
                    "atomk": [2],
                    "atoml": [3],
                    "atomm": [4],
                    "type": ["map"],
                },
            }
        )
        source_energy, source_forces = _energy_forces(frame, ff)
        edited = ff.copy()
        edit_grid = grid + 0.75
        row = edited.get_style("cmap", "charmm").get_type_by_name("map")
        row.set(grid=edit_grid)
        edit_grid.fill(99)
        retrieved = row.params["grid"]
        np.testing.assert_array_equal(retrieved, grid + 0.75)
        np.testing.assert_array_equal(
            ff.get_style("cmap", "charmm").get_type_by_name("map").params["grid"], grid
        )
        energy, forces = _energy_forces(frame, edited)
        assert energy == pytest.approx(source_energy + 0.75)
        np.testing.assert_allclose(forces, source_forces, rtol=0, atol=1e-12)
