"""FugueExport: one molecule's parameters as a Class-I container and its engine files."""

from __future__ import annotations

import math

import pytest
import torch

from molzoo.fugue.export import FugueExport


def _export(model, batch, molecule=1):
    out = model.energy(batch.clone())
    return out, FugueExport(out, model, molecule=molecule)


class TestFugueExport:
    def test_one_row_per_live_term_of_the_molecule(self, model, batch):
        out, export = _export(model, batch)
        ff, system = export.forcefield(), export.system()
        topo = out["topology"]
        B = topo["graphs"].batch_size[0]
        A = topo["atoms"].batch_size[0] // B
        assert system["atoms"].batch_size[0] == int(topo["atoms", "mask"][A : 2 * A].sum())
        for ns in ("angles", "propers", "impropers"):
            cap = topo[ns]["mask"].shape[0] // B
            live = int(topo[ns]["mask"][cap : 2 * cap].sum())
            assert system[ns].batch_size[0] == live == ff.params(ns)["k"].shape[0]
        assert system["bonds", "bond_index"].shape[1] == ff.params("bonds")["k"].shape[0]
        assert int(system["bonds", "bond_index"].min()) == 0

    def test_conventions_follow_the_container(self, model, batch):
        out, export = _export(model, batch, molecule=0)
        ff = export.forcefield()
        topo = out["topology"]
        keep = topo["bonds", "mask"]
        n_bonds = ff.params("bonds")["k"].shape[0]
        assert torch.allclose(ff.params("bonds")["k"], 2.0 * topo["bonds", "k"][keep][:n_bonds])
        theta0 = ff.params("angles")["theta0"]
        assert float(theta0.max()) <= math.pi + 1e-12
        imp = ff.params("impropers")
        assert torch.allclose(imp["phase"], torch.full_like(imp["phase"], math.pi))  # sign -1
        assert ff.nonbonded_scaling.lj.s14 == model.fugue_spec.lj_14
        assert ff.nonbonded_scaling.charge.s14 == model.fugue_spec.coulomb_14

    def test_writes_a_lammps_deck_with_every_term(self, model, batch, tmp_path):
        _, export = _export(model, batch)
        system = export.system()
        deck = export.write_lammps(tmp_path / "lmp")
        assert deck.name == "in.lammps" and "run 0" in deck.read_text()
        data = (tmp_path / "lmp" / "molecule.data").read_text()
        for ns, word in (
            ("angles", "angles"),
            ("propers", "dihedrals"),
            ("impropers", "impropers"),
        ):
            assert f"{system[ns].batch_size[0]} {word}" in data
        pair = (tmp_path / "lmp" / "pair.in").read_text()
        assert "pair_style lj/cut/coul/cut 100 100" in pair
        assert "special_bonds lj 0 0 0.5" in pair

    def test_writes_an_openmm_forcefield_with_every_force(self, model, batch, tmp_path):
        _, export = _export(model, batch)
        xml = export.write_openmm(tmp_path / "m.xml").read_text()
        for force in ("HarmonicBondForce", "HarmonicAngleForce", "NonbondedForce"):
            assert force in xml
        assert "<Residue" in xml and "Improper" in xml
        # One type per atom, so every term's class tuple names its own atoms.
        assert xml.count("<Type ") == export.system()["atoms"].batch_size[0]

    def test_refuses_a_molecule_wider_than_the_cutoff(self, model, batch):
        out = model.energy(batch.clone())
        with pytest.raises(ValueError, match="spans"):
            FugueExport(out, model, cutoff=1.0)
