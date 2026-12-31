"""Fixed composed models: :class:`Sonata`.

A :class:`molix.autograd.Potential` product — ``energy(frame)`` plus the
``forward`` built from ``wrt``. Summing potentials is
:class:`molpot.potentials.Potentials`; classical force fields live under
:mod:`molpot.forcefield`, the learnable Class-I heads are
:mod:`molpot.classical` and the torch twins of the molrs styles are
:mod:`molpot.potentials`.
"""

from molpot.composition.sonata import Sonata, SonataSpec

__all__ = ["Sonata", "SonataSpec"]
