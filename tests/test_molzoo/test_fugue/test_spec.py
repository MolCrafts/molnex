"""FugueSpec: frozen, unknown fields refused."""

from __future__ import annotations

import pydantic
import pytest

from molzoo.fugue import FugueHeadsSpec, FugueSpec, FugueTerms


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


class TestFugueTerms:
    def test_polar_terms_need_exp6(self):
        with pytest.raises(pydantic.ValidationError, match="exp6"):
            FugueTerms(polarization=True)
        with pytest.raises(pydantic.ValidationError, match="exp6"):
            FugueTerms(charge_transfer=True)

    def test_modes_must_be_distinct_and_present(self):
        with pytest.raises(pydantic.ValidationError, match="distinct"):
            FugueSpec(modes=(FugueTerms(), FugueTerms()))
        with pytest.raises(pydantic.ValidationError, match="at least one"):
            FugueSpec(modes=())
