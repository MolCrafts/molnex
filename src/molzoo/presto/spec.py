"""Validated configuration of the Presto network.

Torch-free: imports only ``pydantic`` and the encoder spec. The encoder's
fields and rules are :class:`~molrep.encoders.presto.spec.PrestoEncoderSpec`;
this adds the energy readout.
"""

from __future__ import annotations

from pydantic import Field

from molrep.encoders.presto.spec import PrestoEncoderSpec

__all__ = ["PrestoSpec"]


class PrestoSpec(PrestoEncoderSpec):
    """Configuration of :class:`~molzoo.presto.potential.PrestoPotential`.

    Field names follow ``src/molzoo/specs/presto.md`` §4.
    """

    #: Multiplier on the network energy (readout and two-body term). The
    #: per-element dress is not a field: it is :class:`molix.data.AtomicDress`,
    #: outside the network (spec §6 A6).
    scale: float = Field(default=1.0, gt=0.0)
