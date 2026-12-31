"""B8-M-R1 release criteria exercised without the private dataset or an accelerator."""

from __future__ import annotations

import importlib
import json
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from packed import sha
from recorded_sources import sources_for
from train import fingerprint, save_json

SRC = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"


@pytest.fixture
def code(monkeypatch):
    for name in ("scaling", "routed", "transfer"):
        monkeypatch.syspath_prepend(str(SRC / name))
    return SimpleNamespace(
        **{
            name: importlib.import_module("production." + name)
            for name in ("freeze", "control", "optimize", "quantum", "certify")
        }
    )


def test_consensus_target_program_and_calculator_are_paired(code):
    import qm_provenance
    from consensus import transfer

    original = "8a54a78d736c35e85ad113d0c5788e4d2cf7bc27e11862c46311e672c414b8fa"
    current = sha(SRC / "consensus/target_qm.py")
    common = dict(panel=transfer.PANEL, selection=transfer.SELECTED, files={"uid": "1" * 64})
    for producer, calculator in (
        (original, qm_provenance.ARCHIVED),
        (current, qm_provenance.MOLPY),
    ):
        doc = dict(common, code=producer, calculator=calculator)
        transfer.check_completion(doc, {"uid"})
        for field, bad in (
            ("calculator", "stale"),
            ("code", current if producer == original else original),
            ("panel", "stale"),
            ("selection", "stale"),
            ("files", {}),
        ):
            with pytest.raises(ValueError):
                transfer.check_completion({**doc, field: bad}, {"uid"})


def test_consensus_checks_the_entire_source_list_and_receipt(code, tmp_path):
    from consensus import prepare

    path = tmp_path / "receipt.json"
    hashes = {name: sha(SRC / "consensus" / name) for name in prepare.FILES}
    path.write_text(json.dumps(dict(code=hashes)))
    stamp = sha(path)
    assert prepare.read_receipt(path, stamp, prepare.FILES)["code"] == hashes
    for wrong in (
        dict(hashes, unexpected="a" * 64),
        {"prepare.py": hashes["prepare.py"]},
        {
            **hashes,
            "coordinates.py": "029e4eb6484e88c77520ff4c9a990c29a933aa3d1a90f84b67395f7f473830b2",
        },
    ):
        path.write_text(json.dumps(dict(code=wrong)))
        for receipt in (stamp, sha(path)):
            with pytest.raises(ValueError):
                prepare.read_receipt(path, receipt, prepare.FILES)


def test_frozen_architecture_includes_trainable_mask_and_graph_abi(code):
    arch = json.loads((SRC / "production/architecture.json").read_bytes())
    assert fingerprint(arch) == code.control.STRUCTURE
    assert arch["parents"] == code.control.FROZEN
    # The archived model predates the native sampler. Preserve all five
    # producer identities and check the installed replacement separately.
    producer = sources_for(SRC / "production/architecture.json")
    assert arch["model_files"] == {k: producer(SRC / k) for k in code.freeze.ARCH_FIELDS}
    assert sha(SRC / "reference.py") == (
        "18d393fec2169db45fa1b7284a895fcd0fea4bcde2ffdc9464cc04e038de3348"
    )
    assert arch["offline_only"] and arch["family"] == "B8-M"
    assert (arch["width"], arch["depth"], arch["element_rank"]) == (512, 8, 256)
    assert len(arch["elements"]) == 12
    state = arch["state"]
    assert sum(prod(v[0]) for v in state.values() if v[2]) == arch["trainable"] == 36487430
    assert arch["trainable"] + arch["frozen"] == arch["parameters"] == 37689356
    state[next(iter(state))][2] = not state[next(iter(state))][2]
    assert fingerprint(arch) != code.control.STRUCTURE


def test_screen_exact_boundary_and_many_local_indices(code):
    n = 16387
    sizes = np.tile([3, 2], (n, 1))
    xyz = np.zeros((n, 3, 3))
    xyz[:, 1, 0] = 0.4
    xyz[:, 2, 1] = 4.0
    xyz[0, 1, 0] = 0.39999
    xyz[-1, 2, 1] = 4.00001
    pairs = np.tile([[0, 1], [0, 2]], (n, 1))
    flags, extent = code.freeze.mask_geometry(sizes, xyz.reshape(-1, 3), pairs)
    assert np.flatnonzero(flags).tolist() == [0, n - 1]
    np.testing.assert_equal(extent[16384], [0.4, 4.0])


def test_screen_validates_packed_terminal_rows_and_integer_indices(code):
    s = np.array([[2, 1]])
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    p = np.array([[0, 1], [0, 0]])
    assert not code.freeze.mask_geometry(s, x, p)[0].any()
    for sizes, xyz, edges in (
        (s.astype(float), x, p),
        (s, x, p.astype(float)),
        (s, x[:-1], p),
        (s, x + 1, p),
        (s, x, p[::-1]),
        (s, x, p[:, :1]),
    ):
        with pytest.raises(ValueError):
            code.freeze.mask_geometry(sizes, xyz, edges)


def test_geometry_receipt_identifies_local_bonds_and_preserves_monitor(code, tmp_path):
    geom = importlib.import_module("production.geometry")
    # Indices 2 (training) and 1 (monitor) fail for different reasons.
    fields = dict(
        train=np.array([3, 2, 0]),
        held=np.array([1]),
        sizes=np.array([[2, 1], [2, 1], [3, 2], [2, 1]]),
        x=np.column_stack(
            ([0.0, 1.0, 0.0, 0.39, 0.0, 5.0, -0.1, 0.0, 4.0, 0.0], np.zeros((10, 2)))
        ),
        pairs=np.array([[0, 1], [0, 1], [0, 1], [1, 2], [0, 1], [0, 0]]),
        z=np.array([1, 1, 6, 1, 8, 6, 1, 7, 1, 0]),
        net=np.array([0, -1, 1, 0, 0]),
    )
    ids = [f"{i:032x}" for i in range(4)]
    info = dict(training="a" * 64, uid_sha=geom.uid_hash(ids))
    record = geom.prepare(fields, ids, info)
    assert record["held_count"] == 1 and record["train_count"] == 2
    assert record["excluded"] == [2] and record["flagged_monitor"] == [1]
    assert record["atoms_bonds"] == [4, 2]
    bad = record["quarantine"]
    assert [r["uid"] for r in bad] == ids[1:3]
    assert bad[0]["split"] == "monitor" and bad[1]["split"] == "training"
    assert bad[1]["charge"] == 1 and bad[1]["bounds"] == [5.0, 5.1]
    assert bad[1]["bonds"] == [
        dict(rows=[0, 1], numbers=[8, 6], length=5.0),
        dict(rows=[1, 2], numbers=[6, 1], length=5.1),
    ]
    path = tmp_path / "geometry.json"
    save_json(record, path)
    info["geometry"] = sha(path)
    assert geom.replay(fields, tmp_path, info).tolist() == [3, 0]
    assert fields["train"].tolist() == [3, 2, 0] and fields["held"].tolist() == [1]
    with pytest.raises(ValueError):
        geom.prepare(fields, ids[::-1], info)
    with pytest.raises(ValueError):
        geom.prepare(dict(fields, held=np.array([2])), ids, info)
    with pytest.raises(ValueError):
        geom.replay(dict(fields, train=fields["train"][::-1]), tmp_path, info)
    fields["x"][5, 0] = 6.0
    with pytest.raises(ValueError):
        geom.replay(fields, tmp_path, info)
    fields["x"][5, 0] = 5.0
    bad[1]["uid"] = ids[0]
    save_json(record, path)
    with pytest.raises(ValueError):
        geom.replay(fields, tmp_path, info)


@pytest.mark.parametrize("failure", ["nonfinite", "cross_molecule", "empty", "truncated"])
def test_invalid_inputs_must_not_be_quietly_quarantined(code, failure):
    xyz = np.ones((4, 3))
    pairs = np.array([[0, 1], [0, 1]])
    sizes = np.array([[2, 1], [2, 1]])
    if failure == "nonfinite":
        xyz[-1, -1] = np.nan
    elif failure == "cross_molecule":
        pairs[0, 1] = 2
    elif failure == "empty":
        sizes[-1, 1] = 0
    else:
        xyz = xyz[:-1]
    with pytest.raises(ValueError):
        code.freeze.mask_geometry(sizes, xyz, pairs)


def test_held_samples_survive_exclusion_and_split_is_ordered(code, monkeypatch):
    f = code.freeze
    for k, v in dict(TOTAL=4, HELD=2, ACTIVE=3, REJECTED=1).items():
        monkeypatch.setattr(f, k, v)
    data = SimpleNamespace(
        train=np.array([3, 1, 4, 0]), held=np.array([2, 5]), sizes=np.tile([2, 1], (6, 1))
    )
    plan = dict(
        train=f.hash_array(data.train),
        held=f.hash_array(data.held),
        active=f.hash_array(np.array([3, 4, 0])),
        sizes=f.hash_array(data.sizes),
        limits_angstrom=[0.4, 4.0],
        excluded=[1],
        flagged_monitor=[5],
        atoms_bonds=[6, 3],
    )
    np.testing.assert_equal(f.screened(data, plan), [3, 4, 0])
    np.testing.assert_equal(data.held, [2, 5])
    with pytest.raises(ValueError, match="exclusion"):
        f.screened(data, dict(plan, excluded=[5]))
    with pytest.raises(ValueError, match="disjoint"):
        f.check_indices(data.train, np.array([2, 3]), [1], 6)
    with pytest.raises(ValueError, match="replay"):
        f.screened(data, dict(plan, atoms_bonds=[6, 2]))
    data.train = data.train[::-1]
    with pytest.raises(ValueError, match="Split"):
        f.screened(data, plan)


def test_resume_uses_exact_batch_order_and_prefix(code):
    d = SimpleNamespace(
        train=np.arange(13), sentinel=13, sizes=np.array([[19 + i, 19] for i in range(13)])
    )
    plans = [code.freeze.layout(d, 64, n) for n in (0, 1)]
    assert plans[0]["order"] != plans[1]["order"]
    step = code.optimize.window_plan
    slots, lengths, _, _ = step(d, plans, 0, 64, 0, 0)
    np.testing.assert_equal(np.sort(slots[slots != d.sentinel]), d.train)
    seen = int(lengths[:2].sum())
    np.testing.assert_equal(step(d, plans, 0, 64, seen, 2)[0], slots)
    for bad, position, prefix in [
        (plans, 2, seen + 1),
        (plans, -1, 0),
        (plans, len(slots), 13),
        (plans[::-1], 2, seen),
        ([dict(plans[0], lengths="stale")], 2, seen),
    ]:
        with pytest.raises(ValueError, match="ordering"):
            step(d, bad, 0, 64, prefix, position)


def test_checkpoint_rejects_stale_history_nan_missing_optimizer(code, monkeypatch):
    api = code.optimize
    monkeypatch.setattr(api, "ACTIVE", 6)
    monkeypatch.setattr(api, "EPOCHS", 2)
    state = SimpleNamespace(
        data=SimpleNamespace(train=range(6)),
        counts=[0, 2, 4],
        cfg=dict(total_steps=4, steps_by_epoch=[2, 2]),
        step=2,
        smoke=False,
        sched=SimpleNamespace(last_epoch=2),
        opt=SimpleNamespace(state={1: 0}),
        model=SimpleNamespace(trainable=lambda: [1]),
        seen=0,
        weights=torch.ones(3),
        partial=torch.zeros(3),
        grad=torch.zeros(2),
        history=[dict(step=0), dict(step=2)],
    )
    check = api.ProductionRun.check_state
    check(state)
    for changes in [
        dict(history=[dict(step=0)]),
        dict(seen=1),
        dict(grad=torch.tensor([0.0, float("nan")])),
        dict(sched=SimpleNamespace(last_epoch=1)),
        dict(partial=torch.ones(3)),
        dict(opt=SimpleNamespace(state={})),
    ]:
        with pytest.raises(ValueError):
            check(SimpleNamespace(**(vars(state) | changes)))


def test_missing_or_mutated_calibration_cannot_start(code, tmp_path, monkeypatch):
    api = code.control
    cfg = {"steps": 16}
    with pytest.raises(FileNotFoundError):
        api.signed(tmp_path, cfg, tmp_path)
    evidence = tmp_path / "parity.json"
    save_json({"loss": 1.0}, evidence)
    mark = dict(key=fingerprint(cfg), decision="GO", evidence={evidence.name: sha(evidence)})
    save_json(mark, tmp_path / "signoff.json")
    monkeypatch.setattr(api, "checks", lambda *args: mark)
    assert api.signed(tmp_path, cfg, tmp_path) == mark
    with pytest.raises(ValueError, match="stale"):
        api.signed(tmp_path, dict(cfg, steps=17), tmp_path)
    monkeypatch.setattr(api, "checks", lambda *args: dict(mark, decision="NO"))
    with pytest.raises(ValueError, match="Unverified"):
        api.signed(tmp_path, cfg, tmp_path)
    save_json({"loss": 0.99}, evidence)
    with pytest.raises(ValueError, match="Changed evidence"):
        api.signed(tmp_path, cfg, tmp_path)


def test_cpu_lifecycle_is_not_a_gpu_release(code, tmp_path, monkeypatch):
    api = code.control
    job = tmp_path / "jobs/r1test"
    job.parent.mkdir()
    cal = tmp_path / "calibration" / api.TRIAL
    cal.mkdir(parents=True)
    save_json({}, cal / "config.json")
    monkeypatch.setattr(api, "signed", lambda *a: dict(key="demo"))
    monkeypatch.setattr(api, "FROZEN", {})
    job.with_suffix(".job").write_text("Successfully create Job #job-1234\n")
    job.with_suffix(".log").write_text("calibrated demo\nSun Dec 13 08:58:12 UTC 2026\n")
    launch = dict(
        Name="mnx22-r1test",
        TtlAfterSucceeded=1,
        TtlAfterFailed=1,
        HeadSpec=dict(Resources=dict(Gpu=1, Cpu=12, Memory=80)),
        ResourceGroup="a100-base",
        UserGroup="reproduction",
    )
    receipt = dict(
        state="FINISHED",
        id="job-1234",
        release_reported=True,
        pod_phases=["Deleted"],
        ttl_failure_minutes=1,
        ttl_success_minutes=1,
        name=launch["Name"],
        finish_utc="2026-12-13T08:59:13+00:00",
    )
    for bad, job_spec in [
        (dict(receipt, pod_phases=["Running"]), launch),
        (dict(receipt, state="SUCCEEDED", release_reported=False), launch),
        (dict(receipt, ttl_failure_minutes=60), launch),
        (dict(receipt, id="job-unrelated"), launch),
        (receipt, dict(launch, ResourceGroup="c9965-1t-base")),
        (receipt, dict(launch, TtlAfterSucceeded=60)),
    ]:
        save_json(bad, job.with_suffix(".probe.json"))
        save_json(job_spec, job.with_suffix(".yaml"))
        with pytest.raises(ValueError):
            api.release(tmp_path, job.name, True)
    assert not (cal / "review.json").exists()


def test_alternate_sampling_is_balanced_and_independent_of_input_order(code):

    pytest.importorskip("h5py")
    alt = importlib.import_module("production.alternate")
    assert alt.PRIMARY == code.quantum.PANELS["independent"]
    assert alt.REGISTER == code.quantum.REGISTER
    rows = [
        dict(uid=str(i), net=i % 3 - 1, group=i, reason="eligible" if i > 0 else "similar")
        for i in range(17)
    ]
    picked = alt.choose(rows, limit=2)
    assert picked == alt.choose(rows[::-1], limit=2)
    assert [x["net"] for x in picked] == [-1, -1, 0, 0, 1, 1]
    assert all(x["group"] for x in picked)
    with pytest.raises(ValueError, match="Duplicate"):
        alt.choose([*rows, dict(rows[1], uid="17")])


def test_reference_checks_panel_origin_electrons_and_surface(code):
    import qm_provenance
    from transfer import challenge_qm

    qm = code.quantum
    r = dict(uid="atom-order-example", net=0, z=[1, 1], x=[[-0.5, 0, 0], [0.5, 0, 0]])
    grid = {str(s): np.ones((2, 3)) for s in qm.SCALES}
    ref = dict(
        electrons=2,
        panel_hash=qm.PANELS["alternate"],
        calculator=qm.CALC,
        version="2.15.1",
        iodine=False,
        energy=-1.0,
        homo=0.01,
        dipole=np.zeros(3),
        seconds=2,
        newton=False,
        **{s: np.ones(2) for s in grid},
    )
    info = qm.inspect("alternate", r, grid, ref)
    assert info["positive_homo"] and info["points"] == 8
    assert sha(Path(challenge_qm.__file__)) == qm_provenance.MOLPY
    live = dict(ref, calculator=qm_provenance.MOLPY, molpy_sha256=qm_provenance.EXTENSION)
    assert qm.inspect("alternate", r, grid, live, calculator=qm_provenance.MOLPY) == info
    for record, producer in [
        (ref, qm_provenance.MOLPY),
        (live, qm.CALC),
        (dict(live, molpy_sha256="stale"), qm_provenance.MOLPY),
        (dict(ref, calculator=qm_provenance.MOLPY), qm_provenance.MOLPY),
        (dict(live, calculator=qm.CALC), qm.CALC),
        (dict(ref, calculator="unregistered"), "unregistered"),
    ]:
        with pytest.raises(ValueError):
            qm.inspect("alternate", r, grid, record, calculator=producer)
    qm_provenance.check_replay(live, qm.CALC)
    with pytest.raises(ValueError):
        qm_provenance.check_replay(ref, qm_provenance.MOLPY)
    for changes in [
        dict(electrons=1),
        dict(panel_hash=qm.PANELS["independent"]),
        dict(version="other"),
        dict(dipole=np.ones(4)),
        {"1.0": np.ones(1)},
        {"1.2": np.array([np.nan, 0])},
    ]:
        with pytest.raises(ValueError, match="Invalid"):
            qm.inspect("alternate", r, grid, dict(ref, **changes))
    with pytest.raises(ValueError):
        qm.inspect("alternate", dict(r, x=np.array(r["x"]) + 1), grid, ref)


def test_deployed_weights_are_bitwise_unchanged_with_gradients_off(code):
    model = torch.nn.Linear(3, 4).double()
    snap = dict(weights={k: v.clone() for k, v in model.state_dict().items()})
    info = dict(source="terminal", retained=16)
    validate = code.certify.verify_inference
    with pytest.raises(ValueError):
        validate(model, info, snap, "terminal", 16)
    model.eval()
    with pytest.raises(ValueError):
        validate(model, info, snap, "terminal", 16)
    model.requires_grad_(False)
    validate(model, info, snap, "terminal", 16)
    with pytest.raises(ValueError):
        validate(model, info, snap, "other", 16)
    model.bias[0] += 1.0e-11
    with pytest.raises(ValueError):
        validate(model, info, snap, "terminal", 16)


def test_monitor_rejects_stale_or_nonphysical_trace(code):
    api = code.certify
    target = [1.0] * len(api.WEIGHTS)
    row = dict(
        val=target,
        val_p90=target,
        val_max=target,
        drift=1e-13,
        min_valence=0.1,
        max_charge=2,
        score=sum(api.WEIGHTS),
        mean_batch_objective=3.0,
    )
    api.validate_metrics(row)
    for bad in (
        dict(min_valence=0),
        dict(score=row["score"] + 1e-6),
        dict(drift=1e-10),
        dict(max_charge=float("inf")),
        dict(val_p90=[20] * len(target)),
    ):
        with pytest.raises(ValueError):
            api.validate_metrics(dict(row, **bad))


def test_only_intact_archives_identify_the_historical_sampler(tmp_path):
    src = SRC / "reference.py"
    path = tmp_path / "architecture.json"
    archived = (SRC / "production/architecture.json").read_bytes()
    path.write_bytes(archived)
    recorded = json.loads(archived)["model_files"]["reference.py"]
    assert recorded == sources_for(path)(src)
    assert recorded != sha(src)
    for content in (archived + b" ", b"{}"):
        path.write_bytes(content)
        assert sources_for(path)(src) == sha(src)
