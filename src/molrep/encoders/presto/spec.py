"""Validated configuration of the Presto encoder.

Torch-free: imports only ``pydantic``. Every default of the encoder lives
here and every cross-field rule is checked once, at construction; the modules
built from a spec never re-check it and never read it on a hot path. The
network adds its readout field by subclassing
(:class:`molzoo.presto.spec.PrestoSpec`).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["PrestoEncoderSpec"]


class PrestoEncoderSpec(BaseModel):
    """Configuration of :class:`~molrep.encoders.presto.encoder.PrestoEncoder`.

    Field names and symbols follow ``src/molzoo/specs/presto.md`` §4. The
    defaults are the medium reference size; the same architecture gives every
    other size through these fields alone.
    """

    model_config = ConfigDict(extra="forbid")

    #: Element table, strictly ascending (default: the SPICE elements).
    atomic_numbers: list[int] = Field(
        default_factory=lambda: [1, 3, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 35, 53],
        min_length=1,
    )
    #: Cutoff ``r_c`` in Å.
    r_max: float = Field(default=5.0, gt=0.0)
    #: Radial functions ``n_b``.
    n_basis: int = Field(default=8, gt=0)
    #: Width ``H`` of the invariant scalar state.
    hidden: int = Field(default=256, gt=0)
    #: On-atom channels ``K`` per moment order.
    channels: int = Field(default=16, gt=0)
    #: Pair amplitudes ``p`` — the fixed per-pair width.
    pair_channels: int = Field(default=32, gt=0)
    #: Sender channels ``c`` of the scalar, vector and rank-2 messages.
    message_channels: int = Field(default=12, gt=0)
    #: Layers ``T``.
    depth: int = Field(default=4, gt=0)
    #: Whole-tensor transfer of the sender's ``V``, ``T u``, ``T``, ``sym(V u)``.
    transfer: bool = True
    #: Floor added to the feature standard deviation at calibration.
    sd_floor: float = Field(default=1e-3, gt=0.0)

    @model_validator(mode="after")
    def _check_encoder(self) -> PrestoEncoderSpec:
        if self.atomic_numbers[0] <= 0:
            raise ValueError("atomic_numbers must be positive")
        if any(b <= a for a, b in zip(self.atomic_numbers, self.atomic_numbers[1:])):
            raise ValueError("atomic_numbers must be strictly ascending")
        if self.transfer and self.depth < 2:
            raise ValueError(
                "transfer needs depth >= 2: the first layer has no tensor state to transfer"
            )
        return self
