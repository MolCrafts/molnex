"""Unit tests for molrep.encoders.presto.spec."""

from __future__ import annotations

import ast
import inspect

import pytest
from pydantic import ValidationError

import molrep.encoders.presto.spec as spec_module
from molrep.encoders.presto import PrestoEncoderSpec


class TestPrestoEncoderSpec:
    def test_rejects_an_unknown_field(self):
        with pytest.raises(ValidationError):
            PrestoEncoderSpec(radmlp=True)

    def test_rejects_an_unsorted_element_table(self):
        with pytest.raises(ValidationError, match="ascending"):
            PrestoEncoderSpec(atomic_numbers=[6, 1])

    def test_rejects_transfer_on_a_single_layer(self):
        with pytest.raises(ValidationError, match="depth >= 2"):
            PrestoEncoderSpec(depth=1)
        assert PrestoEncoderSpec(depth=1, transfer=False).depth == 1

    def test_spec_module_imports_no_torch(self):
        """The spec is a validator only; building one must not pull in torch."""
        tree = ast.parse(inspect.getsource(spec_module))
        roots = {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        roots |= {
            a.name.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
        }
        assert roots <= {"__future__", "typing", "pydantic"}
