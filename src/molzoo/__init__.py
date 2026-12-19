"""MolZoo: named networks.

Each subpackage is one network: a composition of encoders
(:mod:`molrep.encoders`) and heads (:mod:`molpot`) into a model with its own
spec and, where official weights exist, their loader. Nothing is exported at
this level; import a network from its subpackage, eagerly::

    from molzoo.mace import MaceMatpes, MACEMatpesSpec
    from molzoo.allegro import AllegroPotential, AllegroSpec
    from molzoo.pinet import PiNetPotential, PiNetSpec
    from molzoo.fugue import Fugue, FugueSpec

* :mod:`molzoo.mace` — MACE (MatPES, OMol, OFF, LES, polar products)
* :mod:`molzoo.allegro` — Allegro (``.nequip.zip`` official packages)
* :mod:`molzoo.pinet` — PiNet2 (energy, dipole, polarizability products)
* :mod:`molzoo.general_ff` — General FF (frozen tables; Fugue replaces it once it exports)
* :mod:`molzoo.fugue` — Fugue (learnable Class-I force field, parameters once per molecule)
"""
