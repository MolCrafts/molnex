"""Unit tests for molzoo.presto.spec."""

from __future__ import annotations

import ast
import inspect

import pytest
from pydantic import ValidationError

import molzoo.presto.spec as spec_module
from molzoo.presto import PrestoSpec


class TestPrestoSpec:
    def test_rejects_an_unknown_field(self):
        with pytest.raises(ValidationError):
            PrestoSpec(pair_term=False)

    def test_rejects_a_non_positive_scale(self):
        with pytest.raises(ValidationError):
            PrestoSpec(scale=0.0)

    def test_spec_module_imports_no_torch(self):
        """The spec is a validator only; it imports pydantic and the torch-free encoder spec."""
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
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert roots <= {"__future__", "typing", "pydantic", "molrep"}
        assert {m for m in modules if m and m.startswith("molrep")} == {
            "molrep.encoders.presto.spec"
        }
