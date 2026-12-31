"""Verify scaffold inference, independent second poses and strict two-endpoint decisions."""

from __future__ import annotations

import numpy as np
import pytest

from production.account import JOBS
from production.account import summarize as resources
from production.decomposition import HEADS, LABELS, lower_limits, reconcile
from production.recheck import hardware, same
from production.statistics_r1 import (
    METHODS,
    aggregate,
    bootstrap,
    decide,
    paired_poses,
    partitions,
    transfer_shift,
)
from report import paired


def make(uid, step=0.0):
    common = np.array([1.0, 0.5, 2.0, 1.5, 1.0])
    scores = {k: common.tolist() for k in METHODS}
    scores["r1"] = (common + [step, -0.1, 0, 0, 0]).tolist()
    return dict(
        uid=str(uid),
        group=f"scaffold-{uid}",
        net=uid % 3 - 1,
        n=20,
        band="medium",
        scores=scores,
        key=str(uid),
        subset="independent",
    )


def test_joint_bootstrap_matches_independent_resampling_and_order():
    groups = [f"group-{i}" for i in range(19)]
    data = np.random.default_rng(3).normal(size=(19, 6))
    ci = bootstrap(data, groups)
    np.testing.assert_array_equal(ci, bootstrap(data[::-1], groups[::-1]))
    for k in range(3):
        ref = paired(data[:, 2 * k : 2 * k + 2], groups)
        np.testing.assert_allclose(
            ci[:, 2 * k : 2 * k + 2], [ref["lower"], ref["upper"]], atol=1e-14, rtol=0
        )
    with pytest.raises(ValueError):
        bootstrap(data, groups[:-1] + [groups[0]])
    data[1, 1] = float("nan")
    with pytest.raises(ValueError):
        bootstrap(data, groups)


def test_strict_upper_endpoints_and_per_method_reporting():
    assert decide([-0.01, -0.002])["both"]
    assert not decide([0, -0.1])["both"]
    assert not decide([-0.1, 0])["both"]
    for value in ([0], [1, 0, 0], [np.nan, -1], [-1, np.inf]):
        with pytest.raises(ValueError):
            decide(value)
    rows = [make(i, -0.01) for i in range(8)]
    result = aggregate(rows)
    assert result["paired"]["r1-minus-b8m"]["both"]
    assert not result["paired"]["r1_full-minus-b8m_full"]["both"]
    assert result["paired"]["r1-minus-b8m"]["better"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="unique"):
        aggregate([*rows, rows[0]])
    rows[0]["scores"]["r1_full"][0] = -0.001
    with pytest.raises(ValueError):
        aggregate(rows)


def test_second_geometry_is_not_counted_as_an_independent_molecule():
    first = [make(i, -0.2) for i in range(10)]
    second = [make(i, 0.2) for i in [6, 3, 1]]
    src, average = paired_poses(first, second)
    assert [r["uid"] for r in src] == ["6", "3", "1"]
    assert len(average) == 3
    stats = aggregate(average)["paired"]["r1-minus-b8m"]
    assert stats["mean"][0] == 0
    assert stats["dipole"] and not stats["both"]
    with pytest.raises(ValueError, match="Duplicate"):
        paired_poses(first, second + [second[0]])
    with pytest.raises(ValueError, match="mismatch"):
        paired_poses(first, [dict(second[0], group="other")])
    with pytest.raises(ValueError, match="earlier"):
        paired_poses(first, [make(12)])
    with pytest.raises(ValueError, match="inventory"):
        partitions(first + second)


def test_conformer_shift_is_a_within_scaffold_difference_and_checks_sign():
    from production.render import decision

    origin = [make(i, -0.2 + i / 100) for i in range(11)]
    alt = [dict(make(i, 0.2 + i / 100), subset="second") for i in [8, 2, 0]]
    key = "r1-minus-b8m"
    for items in [origin + alt, alt + list(reversed(origin))]:
        r = transfer_shift(items)[key]
        assert r["count"] == 3
        np.testing.assert_allclose([r["lower"], r["mean"], r["upper"]], [[0.4, 0]] * 3)
        assert decision(r) == "电势上升，偶极未定"
    assert decision(dict(lower=[-0.2, 0.1], upper=[-0.1, 0.3])) == "电势下降，偶极上升"
    assert decision(dict(lower=[-0.2, 0], upper=[0, 0.1])) == "两项均未定"


def test_source_and_reuse_bounds_check_targets_and_cross_terms():
    # Two frames with errors 1 and 3. Root mean square and mean are distinct.
    first = dict(scores={k: [1, 1] for k in HEADS})
    alternate = dict(scores={k: [3, 3] for k in HEADS})
    row = dict(
        signed={k: [[1.0, 1.0, -1.0, 1.0] for _ in LABELS] for k in HEADS},
        source={
            k: dict(free=0.25, tied=0.5, static=0.5, peak=1.5, r1=1, b8m=1, b7s=1) for k in LABELS
        },
        shared={
            k: dict(free=0.5, tied=1.0, static=2, peak=1.5, r1=5, b8m=5, b7s=5) for k in LABELS
        },
    )
    reconcile(row, first, alternate)
    values = lower_limits([row], "shared")["esp"]
    assert values["mean_root"]["r1"] == pytest.approx(5**0.5)
    assert values["fraction"] == pytest.approx(
        dict(monopole=0.1, equivalence=0.1, reuse=0.2, unexplained=0.6)
    )
    with pytest.raises(ValueError, match="paired"):
        reconcile(row, first, None)
    row["shared"]["dipole"]["static"] = 6.0
    with pytest.raises(ValueError, match="lower bound"):
        reconcile(row, first, alternate)
    row["shared"]["dipole"]["static"] = 2.0
    row["signed"]["r1_full"][0][2] = 1.0
    with pytest.raises(AssertionError):
        reconcile(row, first, alternate)
    row["signed"]["r1_full"][0][2] = -1.0
    alternate["scores"]["r1"][0] = 2.5
    with pytest.raises(AssertionError):
        reconcile(row, first, alternate)


def test_portable_ledger_rejects_hidden_cancelled_jobs_and_wrong_ttl():
    jobs = {}
    for i, (group, name, ident, state) in enumerate(JOBS):
        gpu = int(group == "jobs")
        cpu = 12 if gpu else 96
        success = state == "FINISHED"
        stamp = f"2026-12-13T0{i}:"
        jobs[name] = dict(
            id=ident,
            name="mnx22-" + name,
            state=state,
            requested_gpu=gpu,
            requested_cpu=cpu,
            memory_gib=80 if gpu else 192,
            created=stamp + "00:00+00:00",
            started=stamp + "00:01+00:00",
            end_utc=stamp + "00:59+00:00" if success else None,
            finish_utc=stamp + "02:01+00:00",
            reservation_s=120.0,
            retained_seconds=62.0 if success else None,
            cpu_hours=cpu / 30,
            gpu_hours=gpu / 30,
            ttl_success_minutes=1,
            ttl_failure_minutes=1,
            release_reported=True,
            pod_phases=["Deleted"],
            success=success,
        )
    hardware(resources(jobs))
    jobs["r1fit"]["ttl_success_minutes"] = 60
    with pytest.raises(ValueError, match="pod removal"):
        hardware(resources(jobs))
    jobs["r1fit"]["ttl_success_minutes"] = 1
    usage = resources(jobs)
    del usage["records"]["r1qm"]
    with pytest.raises(ValueError, match="inventory"):
        hardware(usage)


def test_numeric_verifier_does_not_confuse_counts_and_decisions():
    same({"values": [0.01, 2]}, {"values": [0.01 + 1e-15, 2]})
    for value in (1, 1.0, [True], None):
        with pytest.raises(ValueError):
            same({"passed": True}, {"passed": value})
    with pytest.raises(ValueError):
        same(0.0, float("nan"))


def test_trajectory_check_recomputes_drift_and_rejects_swapped_exports(tmp_path):
    import hashlib
    import json

    from production.review_data import ENGINE, check_trajectory, periodic_check

    def rows(start):
        return [
            [step, 295 + step / 1000, -100.0, 1.0, -99.0, 1.0, 0.8]
            for step in range(start, start + 4001, 10)
        ]

    log = dict(
        columns=["step", "T_K", "PE", "KE", "total", "pressure_atm", "rho_g_cm3"],
        nvt=rows(0),
        nve=rows(4000),
        density_g_cm3=0.8,
        nve_temperature_range_K=[299.0, 303.0],
        max_abs_drift_kcal_per_atom=0.0,
        final_drift_kcal_per_atom=0.0,
    )
    check_trajectory(log)
    for edited in [
        dict(nvt=log["nvt"][1:]),
        dict(nve_temperature_range_K=[298, 303]),
        dict(max_abs_drift_kcal_per_atom=0.00015),
    ]:
        with pytest.raises(ValueError):
            check_trajectory(dict(log, **edited))
    file = tmp_path / "periodic/analysis/dynamics/effective/checks.json"
    file.parent.mkdir(parents=True)
    item = dict(engine=ENGINE, files="correct", script="input", dynamics=log)
    file.write_text(json.dumps(item))
    summary = {k: v for k, v in log.items() if k not in ("nve", "nvt")}
    report = dict(
        checks={"effective": hashlib.sha256(file.read_bytes()).hexdigest()},
        simulations={"effective": summary},
    )
    export = dict(records={"manifest.json": "correct"})
    assert periodic_check(tmp_path, "dynamics", report, "effective", export) == "input"
    export["records"]["manifest.json"] = "other"
    with pytest.raises(ValueError, match="profile"):
        periodic_check(tmp_path, "dynamics", report, "effective", export)
    log["nve"][45][2] += 0.1
    log["nve"][45][4] += 0.1
    with pytest.raises(ValueError, match="drift"):
        check_trajectory(log)


def test_external_contact_strata_partition_geometries_but_not_molecule_pairs():
    from production.review_data import DISTANCES, matched_summary

    def summary(n, pairs):
        return dict(n=n, pairs=pairs, better_cloud_pairs=10, stats={"cloud": {"pair_mae": 1.0}})

    ex = {k: summary(402198, 8793) for k in DISTANCES}
    data = dict(
        sites="current",
        scan={"main": summary(1638, 91)},
        external=dict(ex, main=summary(1608792, 8793)),
        manifests={"1": {"sites": "current"}},
    )
    match = dict(
        groups={"all": {"n": 440, "models": {}}},
        blocks={"one": {"frames": 440}},
        contacts="current",
    )
    assert matched_summary(data, match)["external"]["pairs"] == 8793
    with pytest.raises(ValueError, match="charge tables"):
        matched_summary(data, dict(match, contacts="previous"))
    ex["ge4"]["n"] -= 1
    with pytest.raises(ValueError, match="intervals"):
        matched_summary(data, match)


def test_md_ids_must_match_qm_table_for_each_atom_even_with_zero_total(tmp_path):
    from production.roundtrip import compare, request

    rows = [{"uid": "w", "net": 0, "z": [8, 1, 1], "smiles": "[O:1]([H:2])[H:3]"}]
    spec = request(rows)
    spec["templates"][0]["ids"] = [[3, 1, 2]]
    folder = tmp_path / "records"
    folder.mkdir()
    (tmp_path / "native").mkdir()
    tab = folder / "charges.tsv"
    native = tmp_path / "native/charges.in"
    text = (
        "id\tatomic_number\tq_e\ttemplate\tcopy\tmap\n"
        "1\t1\t0.4\tw\t1\t2\n2\t1\t0.4\tw\t1\t3\n3\t8\t-0.8\tw\t1\t1\n"
    )
    commands = (
        "# test\n# count\nset atom 1 charge 0.4\nset atom 2 charge 0.4\nset atom 3 charge -0.8\n"
    )
    tab.write_text(text)
    native.write_text(commands)
    expected = {"w": [-0.8, 0.4, 0.4]}
    assert compare(rows, spec, tmp_path, expected) == {"atoms": 3, "maximum": 0.0, "net": 0.0}
    with pytest.raises(ValueError, match="charge mismatch"):
        compare(rows, spec, tmp_path, {"w": [0.4, 0.4, -0.8]})
    tab.write_text(text.replace("1\t1\t0.4", "1\t8\t0.4"))
    with pytest.raises(ValueError, match="charge mismatch"):
        compare(rows, spec, tmp_path, expected)
    tab.write_text(text)
    native.write_text(commands.replace("2 charge", "1 charge"))
    with pytest.raises(ValueError, match="ID mismatch"):
        compare(rows, spec, tmp_path, expected)
