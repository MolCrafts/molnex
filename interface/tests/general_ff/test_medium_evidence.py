"""Exercise auditable measurements from raw telemetry and reconstructed energies."""

from __future__ import annotations

import numpy as np
import pytest

from medium.contact_trace import concentration, derive
from medium.telemetry import derive as utilization


def test_two_geometries_and_one_strong_repulsion():
    ref = np.zeros((2, 4, 5))
    ref[:, 2, 0] = [0, 1]
    ref[:, 2, 1:] = [[1.0, -1, 0, 0], [2, -1, 0, 0]]
    d = dict(
        index=np.array([4, 9]),
        reference=ref,
        minimum=np.array([1.1, 3.4]),
        lj=np.array([18.0, -0.5]),
    )
    for mode in ("effective", "point", "cloud"):
        d[mode + "_elec"] = np.array([1, 2])
        d[mode] = d[mode + "_elec"] + d["lj"]
    scores = derive("a", d)
    m = concentration(scores, "cloud")
    assert m["worst"] == ["a", 4] and m["mae"] == 9.75
    assert m["top_one"] == pytest.approx(19 / 19.5)
    d["cloud"][0] += 0.25
    with pytest.raises(AssertionError):
        derive("a", d)


def test_sampling_boundaries_and_energy_integration(tmp_path):
    p = tmp_path / "gpu.csv"
    names = [
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "power.draw",
        "temperature.gpu",
    ]
    active = [95, 46, 41500, 81920, 300, 67]
    idle = [1, 0, 19, 81920, 40, 33]
    lines = [",".join(["utc_seconds", *names])]
    for i, v in enumerate([idle, active, active, idle]):
        lines.append(",".join(map(str, [i, *v])))
    p.write_text("\n".join(lines) + "\n")
    stats = {
        k: dict.fromkeys(["mean", "min", "median", "max"], v)
        for k, v in zip(names, active, strict=True)
    }
    window = dict(start=0, end=2, samples=2, metrics=stats)
    summary = utilization(p, [{}, dict(device=window)])
    assert summary["training"]["mean_utilization"] == 95
    assert summary["post_training"]["mean_utilization"] == 1
    assert summary["sampled_board_kwh"] == pytest.approx(640 / 3600000)
    window["samples"] = 1
    with pytest.raises(ValueError, match="timestamps"):
        utilization(p, [{}, dict(device=window)])
