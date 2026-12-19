"""FugueSpec: frozen, unknown fields refused."""

from __future__ import annotations

import pydantic
import pytest

from molzoo.fugue import FugueHeadsSpec, FugueSpec


class TestFugueSpec:
    def test_unknown_field_refused(self):
        with pytest.raises(pydantic.ValidationError):
            FugueSpec(cutoff=9.0)

    def test_defaults(self):
        spec = FugueSpec()
        assert spec.encoder.width == 128 and abs(spec.coulomb_14 - 1 / 1.2) < 1e-12


class TestFugueHeadsSpec:
    def test_unknown_field_refused(self):
        with pytest.raises(pydantic.ValidationError):
            FugueHeadsSpec(tanh_output=20.0)
