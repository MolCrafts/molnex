"""Fugue: a learnable Class-I force field, parameters once per molecule.

    from molzoo.fugue import Fugue, FugueSpec

    model = Fugue(FugueSpec(), dtype=torch.float32)

Spec: ``src/molzoo/specs/fugue.md``.

Reference:
    Zheng, T. et al. "Data-driven parametrization of molecular mechanics force
    fields for expansive chemical space coverage." Chem. Sci. 2025.
    https://arxiv.org/abs/2408.12817
"""

from molzoo.fugue.potential import Fugue
from molzoo.fugue.spec import FugueHeadsSpec, FugueSpec, FugueTerms

__all__ = ["Fugue", "FugueHeadsSpec", "FugueSpec", "FugueTerms"]
