"""FugueExport: one molecule's parameters as a molpy pair and its engine files."""

from __future__ import annotations

import molpy as mp
import numpy as np
import pytest

from molzoo.fugue.export import FugueExport

BLOCKS = {
    "bonds": ("bonds", "bond", "harmonic"),
    "angles": ("angles", "angle", "harmonic"),
    "propers": ("dihedrals", "dihedral", "periodic"),
    "impropers": ("impropers", "improper", "cvff"),
}


def _export(model, batch, molecule=1):
    out = model.energy(batch.clone())
    return out, FugueExport(out, model, molecule=molecule)


class TestFugueExport:
    def test_one_row_and_one_type_per_live_term_of_the_molecule(self, model, batch):
        out, export = _export(model, batch)
        structure, field = export.parameterize()
        topo = out["topology"]
        molecules = topo["graphs"].batch_size[0]
        atoms = topo["atoms"].batch_size[0] // molecules
        assert structure["atoms"].n_rows == int(topo["atoms", "mask"][atoms : 2 * atoms].sum())
        for namespace, (block, category, style) in BLOCKS.items():
            capacity = topo[namespace, "mask"].shape[0] // molecules
            live = int(topo[namespace, "mask"][capacity : 2 * capacity].sum())
            if not live:
                assert block not in structure
                continue
            assert structure[block].n_rows == live
            assert len(field.get_style(category, style).get_types()) == live
        assert int(structure["bonds"]["atomi"].min()) == 0

    def test_parameters_are_written_as_the_model_prices_them(self, model, batch):
        out, export = _export(model, batch, molecule=0)
        _, field = export.parameterize()
        bonds = out["topology", "bonds"]
        rows = field.get_style("bond", "harmonic").get_types()
        expected = bonds["k"][bonds["mask"]][: len(rows)].detach().numpy()
        np.testing.assert_array_equal([row.params["k"] for row in rows], expected)
        lj, coulomb = field.special_bonds
        assert lj[2] == model.fugue_spec.lj_14
        assert coulomb[2] == model.fugue_spec.coulomb_14

    @pytest.mark.parametrize("molecule", [0, 1, 2])
    def test_molpy_prices_the_exported_molecule_as_fugue_does(self, model, batch, molecule):
        out, export = _export(model, batch, molecule=molecule)
        structure, field = export.parameterize()
        conformers = out["graphs"].batch_size[0] // out["topology", "graphs"].batch_size[0]
        expected = float(out["graphs", "energy"][molecule * conformers].detach())
        energy = mp.ff.PotentialCompiler(field).compile(structure).evaluate(structure)[0]
        assert energy == pytest.approx(expected, rel=1e-6, abs=1e-6)

    def test_writes_a_lammps_deck_with_every_term(self, model, batch, tmp_path):
        _, export = _export(model, batch)
        structure, _ = export.parameterize()
        paths = export.write_lammps(tmp_path / "lmp")
        data = paths["data"].read_text()
        for block, word in (
            ("angles", "angles"),
            ("dihedrals", "dihedrals"),
            ("impropers", "impropers"),
        ):
            assert f"{structure[block].n_rows} {word}" in data
        deck = "".join(path.read_text() for path in paths.values())
        assert "lj/cut/coul/cut" in deck
        assert "special_bonds" in deck

    def test_writes_an_openmm_forcefield_with_every_force(self, model, batch, tmp_path):
        _, export = _export(model, batch)
        structure, _ = export.parameterize()
        xml = export.write_openmm(tmp_path / "m.xml").read_text()
        for force in ("HarmonicBondForce", "HarmonicAngleForce", "NonbondedForce"):
            assert force in xml
        assert "<Residue" in xml and "Improper" in xml
        # One type per atom, so every term's class tuple names its own atoms.
        assert xml.count("<Type ") == structure["atoms"].n_rows

    def test_refuses_a_molecule_wider_than_the_cutoff(self, model, batch):
        out = model.energy(batch.clone())
        with pytest.raises(ValueError, match="spans"):
            FugueExport(out, model, cutoff=1.0)
