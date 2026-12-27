"""Protect whole-scaffold exclusion and abundance weighting in the Medium reports."""

from __future__ import annotations

import numpy as np
import pytest

from medium.scaffold_summary import SYMBOLS, analyze, collapsed, masks, split, unique_index


def test_scaffold_weight_independent_of_abundance():
    labels = np.array(["one", "two", "one", "one"])
    x = np.array([[1.0, 0.0], [5.0, 2.0], [1.0, 0.0], [1.0, 0.0]])
    y = np.full_like(x, 2.0)
    i, n = unique_index(labels)
    np.testing.assert_array_equal(collapsed(x, i, n), [[1, 0], [5, 2]])
    result = analyze(labels, {"b8m": x, "b7s": y, "b8m_full": x, "b5all_full": y})
    assert result["largest_scaffold"] == 3
    for record in result["comparison"].values():
        assert record["molecule"]["mean_delta"] == [0.0, -1.5]
        assert record["scaffold"]["mean_delta"] == [1.0, -1.0]
        assert record["molecule"]["both_improved"] == 0.75
        assert record["scaffold"]["both_improved"] == 0.5
    with pytest.raises(ValueError):
        collapsed(x, i, n[::-1])
    with pytest.raises(ValueError):
        collapsed(x * np.nan, i, n)


def test_disjoint_after_removing_all_siblings():
    data = np.zeros(14457, dtype=[("group", "S8"), ("tag", "u1"), ("qm", "?")])
    data["group"][:14450] = b"seen"
    data["tag"][14450:] = 1
    data["group"][14450:] = [b"seen", b"probe", b"probe", b"earlier", b"current", b"ok", b"ok"]
    data["qm"][14451] = True
    keep = split(data, ["historic", "other"], {b"earlier"}, {b"current"})
    assert np.where(keep)[0].tolist() == [14455, 14456]
    with pytest.raises(ValueError, match="isolation"):
        split(data, ["historic", "other"], {b"earlier"}, {b"probe"})


def test_hcno_mask_partitions_all_graphs():
    def bit(s):
        return 1 << SYMBOLS.index(s)

    data = np.array(
        [(bit("C") | bit("H"), 0), (bit("O") | bit("Br"), -1), (bit("I"), 2)],
        dtype=[("elements", "u2"), ("net", "i2")],
    )
    m = dict(masks(data))
    assert m["hcno_only"].tolist() == [True, False, False]
    assert m["beyond_hcno"].tolist() == [False, True, True]
    assert m["multivalent"].tolist() == [False, False, True]
    assert m["with_Br"].tolist() == [False, True, False]
    data["elements"][2] = 0
    with pytest.raises(ValueError):
        dict(masks(data))
