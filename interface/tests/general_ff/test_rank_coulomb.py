"""Conservation, graph weights, rank selection and charge-dependent energy derivatives."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    src = Path(__file__).resolve().parents[3] / "benchmarks/general_ff"
    for d in (
        "scaling",
        "routed",
        "interactions",
        "amoeba",
        "transfer",
        "response",
        "penetration",
        "periodic",
        "matched",
        "medium",
        "",
    ):
        monkeypatch.syspath_prepend(str(src / d))
    pytest.importorskip("torch")
    return importlib.import_module


def test_weighting_and_screen(api):
    k = api("rank_coulomb.kernel")
    t = api("rank_coulomb.training")
    assert k.HEADS == 18 and k.SHAPE == (256, 12, 2)
    np.testing.assert_array_equal(k.PAIR_WEIGHT.sum(0), 1.0)
    np.testing.assert_array_equal(k.PAIR_WEIGHT[2], np.tile([0.0, 0.25], 6))
    np.testing.assert_array_equal(k.MOMENT_WEIGHT.sum(0), np.asarray(k.ACTIVE)[:, 0])
    a = dict(count=np.ones(1008), anchor=np.repeat([0, 1, 2, 1, 2], [359, 242, 23, 320, 64]))
    out = t.dipole_mass(a)
    assert np.all(out[a["anchor"] != 1] == 0.0)
    np.testing.assert_allclose(out[:624].sum(0), k.MOMENT_WEIGHT[0])
    np.testing.assert_allclose(out[624:].sum(0), k.MOMENT_WEIGHT[1])
    ref = np.ones((3, 2))
    for old, mu, valid, rec in (
        (1.09, 0.12, True, True),
        (1.11, 0.12, True, False),
        (1.09, 0.131, False, False),
    ):
        pred = np.array([[1.0, 1.0], [old, old], [0.8, 0.8]])
        d = t.criterion(pred, [0.1, mu], ref, [0.1, 0.1])
        assert d["normalized"] == pytest.approx(0.25 + old * 0.25 + 0.4)
        assert d["eligible"] is valid and d["recommend"] is rec
        assert (d["score"] == t.PENALTY) == (not valid)


def test_equal_pair_aggregation(api):
    t = api("rank_coulomb.training")
    pair = np.repeat(np.arange(1057), ([7] + [1] * 1056))
    dom = np.repeat([0, 1, 2], [231, 512, 320])
    residual = np.where(pair == 0, -2.0, 1.0)[:, None]
    agg = t.scores(pair, dom, residual)
    np.testing.assert_allclose(agg[0, 0], [226 / 225] * 2)
    np.testing.assert_allclose(agg[0, 1:], 1.0)
    dom[0] = 1
    with pytest.raises(ValueError):
        t.scores(pair, dom, residual)


def example(api):
    axes = api("axes")
    mol = dict(
        smiles="[O:1]([H:2])[H:3]",
        z=[8, 1, 1],
        net=0,
        q=[-0.8, 0.4, 0.4],
        core=[6.0, 1.0, 1.0],
        grid=[3.5, 4.0, 4.0],
        recipe=[[axes.BISECT, 1, 2, 0], [axes.ZX, 0, 2, 1], [axes.ZX, 0, 1, 2]],
        coeff=[
            [0.0, 0.08, 0.02, 0.01, 0.0],
            [0.01, -0.05, 0.011, -0.02, 0.01],
            [0.01, -0.05, 0.011, -0.02, 0.01],
        ],
    )
    x = np.array([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.2, 0.9, 0.0]])
    d = np.stack(
        [
            np.vstack((x, x[:, [2, 0, 1]] + r))
            for r in ([3.0, 0.2, 0.1], [-0.1, -3.2, 0.2], [0.3, 0.1, 2.9])
        ]
    )
    return mol, d


def test_angles_and_projection(api):

    p = api("rank_coulomb.physics")
    c = api("rank_coulomb.control")
    a, x = example(api)
    r, h, v = p.tensors(a, a, x)
    assert p.verify(a, a, x, h, v) < 1e-10
    for j in (1, 2):
        q = np.array([-0.78, 0.39, 0.39])
        z = np.array([-0.90, 0.45, 0.45])
        ranked = c.energy(c.trim(a, j, q), c.trim(a, j, z), x)
        mono = c.energy(c.trim(a, 0, q), c.trim(a, 0, z), x)
        l = np.repeat(q - a["q"], 3)
        u = np.tile(z - a["q"], 3)
        np.testing.assert_allclose(
            ranked - mono,
            v[:, j - 1] + h[:, :, 2 * j - 2] @ l + h[:, :, 2 * j - 1] @ u,
            rtol=0.0,
            atol=1.0e-10,
        )
        other = c.energy(c.trim(a, j, z), c.trim(a, j, q), np.roll(x, 3, axis=1))
        np.testing.assert_allclose(ranked, other, rtol=0.0, atol=1.0e-10)
    assert r.shape == (3, 9)
    np.testing.assert_allclose(c.moment(a, x[0, :3]), c.moment(a, x[0, :3] + 1.7), atol=1.0e-12)
    x[0, 3] = x[0, 0]
    with pytest.raises(ValueError):
        p.tensors(a, a, x)


def test_fused_table_energy_and_neutrality(api):

    t = api("torch")
    p = api("rank_coulomb.physics")
    c = api("rank_coulomb.control")
    k = api("rank_coulomb.kernel")
    a, x = example(api)
    d, h, v = p.tensors(a, a, x)
    f = np.column_stack([a["q"], a["q"], a["grid"], a["core"]])
    feats = np.random.default_rng(137).normal(size=(6, 256))
    feats[[2, 5]] = feats[[1, 4]]
    fields = t.as_tensor(np.tile(f, (2, 1)))
    fixed = (
        t.from_numpy(feats),
        fields,
        t.tensor([0] * 3 + [1] * 3),
        t.full((2, 13), 3.0, dtype=t.double),
        fields[:, 0, None],
        t.tensor(k.ACTIVE, dtype=t.double)[None],
        t.zeros((6, 3), dtype=t.double),
        t.zeros((2, 12, 3), dtype=t.double),
    )
    g = np.repeat(np.arange(3), 9)
    i, j = np.repeat(np.arange(3), 3), np.tile(np.arange(3, 6), 3)
    ijg = t.from_numpy(np.stack([np.tile(i, 3), np.tile(j, 3), g]))
    frames = np.zeros((3, 26))
    frames[:, 1] = 1.0
    frames[:, 6:10] = v[:, 0, None]
    frames[:, 10:14] = v[:, 1, None]
    frames[:, 14:] = k.PAIR_WEIGHT
    packed = (ijg, t.from_numpy(d.ravel()), t.from_numpy(frames), t.from_numpy(h.reshape(-1, 4)))
    w = t.as_tensor(np.random.default_rng(138).normal(0, 0.002, k.SHAPE))
    q, b = k.table(w, fixed, True)
    pred = k.predict(w, fixed, packed).numpy()
    for idx, (rank, kind, _) in enumerate(k.ORDERS):
        assert abs(float(q[:3, idx].sum())) < 1e-12
        assert abs(float(q[3:, idx].sum())) < 1e-12
        if kind == "k":
            t.testing.assert_close(q[:, idx], fields[:, 0], rtol=0.0, atol=0.0)
        u, r = [
            c.trim(a, rank, q[sl, idx].numpy(), b[sl, idx].numpy())
            for sl in (slice(3), slice(3, None))
        ]
        np.testing.assert_allclose(pred[:, idx], c.energy(u, r, x), rtol=0.0, atol=1.0e-8)
    grad = t.func.grad(k.objective, has_aux=True)(w, fixed, packed)[0]
    t.testing.assert_close(grad, grad * fixed[5])
    assert t.isfinite(grad).all()
    # A medium target cannot affect any old-only branch, even through its gradients.
    frames[2, 0] = 1.7
    changed = t.func.grad(k.objective, has_aux=True)(w, fixed, packed)[0]
    t.testing.assert_close(changed[:, ::2], grad[:, ::2], rtol=0.0, atol=0.0)
    assert float((grad - changed).abs().max()) > 1e-6


def test_rank_contract_and_atomic_table_only(api):

    emit = api("rank_coulomb.export")
    choose = api("rank_coulomb.selection")
    s = "[O:1]([H:2])[H:3]"
    for r in (0, 1, 2):
        elements, names, items = emit.decode(dict(graphs=[s, s], permanent_rank=r))
        assert elements == [1, 8] and names == [s, s] and items is None
        flags = choose.settings(r)
        assert flags["penetration"] and flags["short_range"] == "off" and not flags["polarization"]
    for r in (-1, 3, True, 1.0, None):
        with pytest.raises(ValueError):
            choose.settings(r)
    for data in (
        dict(graphs=[]),
        dict(graphs=[s], steps=0),
        dict(molecules=[], steps=False),
        dict(molecules=[], steps=1),
        dict(graphs=[s], polarization=True),
        dict(graphs=[s], short_range="60A"),
    ):
        with pytest.raises(ValueError):
            emit.decode(dict(permanent_rank=2, **data))
    w = choose.unpack(np.ones((256, 1)), "k")
    np.testing.assert_array_equal(w[:, 0], 0.0)
    np.testing.assert_array_equal(w[:, 1], 1.0)
    with pytest.raises(ValueError):
        choose.unpack(w, "k")
    with pytest.raises(ValueError):
        choose.unpack(w.astype(np.float32), "qk")


def test_rank_choice_ties_and_moment_gate(api):

    replay = api("rank_coulomb.replay")
    confirm = api("rank_coulomb.confirm")
    picked = {
        name: dict(step=4096, score=0.9, metrics=dict(eligible=True)) for name in replay.kernel.ARMS
    }
    picked["r2_qk_joint"]["step"] = 256
    picked["r1_qk_old"]["score"] = 0.8
    picked["r1_qk_old"]["metrics"]["eligible"] = False
    decision = replay.winners(picked)
    assert decision["r0_joint"] == "r0_k_joint"
    assert decision["r1_old"] == "r1_k_old"
    assert decision["r2_joint"] == "r2_qk_joint"
    band = dict(pairs=dict(upper=-0.2), endpoints=dict(upper=-0.05))
    assert confirm.decision(True, band, 0.03)
    assert not confirm.decision(False, band, 0.0)
    assert not confirm.decision(True, band, 0.0301)
    assert not confirm.decision(True, dict(band, endpoints=dict(upper=0.0)), -0.1)


def test_shell_terms_and_point_limit(api):

    p = api("rank_coulomb.physics")
    c = api("rank_coulomb.control")
    shell = api("shell_contact.coupling")
    a, x = example(api)
    r, h, v = p.tensors(a, a, x)
    mono = c.energy(c.trim(a, 0), c.trim(a, 0), x)
    core, charge, k = [np.asarray(a[col]) for col in ("core", "q", "grid")]
    a["shells"] = {key: (core, (core - charge)[:, None], k[:, None]) for key in shell.MODES}
    kernel = shell.kernel()
    z, agree = shell.evaluate(kernel, a, a, x, r, h, mono, v)
    assert max(agree.values()) < 1.0e-9 and z.shape == (3, len(shell.METHODS))
    np.testing.assert_allclose(z[:, 6], z[:, 10], atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(z[:, 6], z[:, 4] + z[:, 5] - z[:, 2], atol=1.0e-10, rtol=0.0)
    check = shell.verify_physics(kernel, a, a, x[0])
    assert check["translation"] < 1.0e-5 and check["exchange"] < 1.0e-8
    far = shell.correction(a, a, np.full_like(r, 99.0), h, "grid")
    assert abs(np.asarray(far)).max() < 1.0e-100


def test_equal_weight_fragment_average(api):

    module = api("rank_coulomb.confirm")
    names = np.array([["a", "b"], ["a", "c"]])
    errors = np.array([[[2.0], [0.0], [1.0]], [[3.0], [4.0], [5.0]]])
    z = module.endpoint_mae(names, errors)
    assert z["count"] == 3 and z["degree"] == [1, 2]
    np.testing.assert_allclose(z["mae"], [2.5])


def test_panel_catalogue_overlap(api):

    verify = api("rank_coulomb.cache").verify_catalog
    names = list(range(359)) + list(range(47)) + list(range(359, 961))
    records = dict(
        anchor=np.repeat([0, 1, 2, 1, 2], [359, 242, 23, 320, 64]),
        count=np.ones(1008, dtype=int),
        net=np.zeros(1008, dtype=int),
        fields=np.array(names)[:, None],
        features=np.array(names)[:, None].copy(),
    )
    verify(names, records)
    with pytest.raises(ValueError):
        verify(names[:-1] + [0], records)
    with pytest.raises(ValueError):
        verify(names[:1] + names[:1] + names[2:], records)
    for field in ("features", "fields"):
        records[field][359, 0] += 1
        with pytest.raises(AssertionError):
            verify(names, records)
        records[field][359, 0] -= 1
    records["anchor"][0] = 1
    with pytest.raises(ValueError):
        verify(names, records)


def test_paired_physical_reference(api):

    a, x = example(api)
    a.update(alpha=[0.8, 0.22, 0.22])
    b = dict(a, q=[-0.68, 0.34, 0.34], grid=[4.0, 3.0, 3.0])
    fields = api("coupled_fit.fields")
    audit = api("coupled_fit.audit")
    values, r, pivot, res = fields.physical(a, b, x, True)
    assert r.shape == (3, 3, 3) and pivot > 0 and res < 1e-10
    for j, u in enumerate(x):
        row = {k: v[j : j + 1] for k, v in values.items()}
        errors = audit.check(a, b, u, row)
        assert max(errors.values()) < 1e-6
    original, _, _, _ = fields.physical(a, a, x, True)
    for k in fields.FIELDS:
        assert not np.allclose(values[k], original[k])
    with pytest.raises(ValueError):
        audit.check(a, b, x[0], dict(values, pol=original["pol"]))
    with pytest.raises(ValueError):
        audit.check(a, b, x[0], dict(values, cp_force=original["cp_force"]))


def test_coupled_same_trainer(api):
    new = api("coupled_fit.kernel")
    old = api("medium_fit.kernel")
    assert new.NAME == "78A" and old.NAME == "65A"
    for name in (
        "SHAPE",
        "ARMS",
        "LIMITS",
        "RATE",
        "TAU",
        "TOTAL",
        "CLIP",
        "CAPS",
        "LAST",
        "L2",
        "predict",
        "forward",
        "masses",
        "objective",
        "check_smoke",
    ):
        assert getattr(new, name) is getattr(old, name)
    data = api("coupled_fit.training").Samples
    baseline = api("medium_fit.training").Samples
    assert data.model is new
    assert data.validation is baseline.validation
    assert data.pack is baseline.pack


def test_static_transfer_masks_and_contrasts(api):

    scores = api("static_transfer.score")
    d = dict(
        ff=np.array([1.0, 0.5, 0.3, np.nan, 0.4]),
        pol=np.array([1.0, np.nan, 0.3, -0.4, 0.1]),
        es_valid=np.array([True, True, False, True, True]),
    )
    m = dict(primary=np.array([True] * 4 + [False]), mono=np.ones(5, bool))
    result = scores.masks(d, m)
    assert set(result) == {"primary", "common"}
    np.testing.assert_array_equal(np.flatnonzero(result["primary"]), [0, 1, 3])
    np.testing.assert_array_equal(np.flatnonzero(result["common"]), [0])
    keys = scores.contrasts()
    assert len(keys) == len(set(keys)) == 21
    assert ("r2_joint", "quad") in keys and ("r2_joint", "r0_joint") in keys


def test_common_denominators_and_development_gate(api):

    run = api("coupled_fit.replay")
    paired = api("medium_fit.training")
    raw = np.ones((5, 2))
    modes = run.kernel.MODES
    choice = {m: "high_" + m for m in modes}
    incumbent = {
        m: dict(arm="low_" + m, raw=raw.tolist(), metrics=paired.report(0.9 * raw, raw))
        for m in modes
    }
    # Against a worse perturbed start even a substantially worse absolute score can look good.
    scores = {k: paired.report(0.95 * raw, 1.5 * raw) for k in choice.values()}
    r = run.decision(choice, scores, incumbent)
    assert all(v["own"] and not v["passed"] for v in r.values())
    scores = {k: paired.report(0.8 * raw, 1.5 * raw) for k in choice.values()}
    assert all(v["passed"] for v in run.decision(choice, scores, incumbent).values())
    # Even with a lower pooled score one regressing domain can veto promotion.
    candidate = 0.7 * raw
    candidate[3] = 1.02
    scores[choice["mutual"]] = paired.report(candidate, 1.5 * raw)
    r = run.decision(choice, scores, incumbent)
    assert r["static"]["passed"] and not r["mutual"]["passed"] and r["mutual"]["score"] < 0.9


def test_paired_replacement_changes_only_physics(api):

    cache = api("coupled_fit.cache")
    cols = cache.fields.FIELDS
    d = {k: np.zeros((4, 3) if "force" in k else 4) for k in cols}
    old = d.copy()
    d.update(has_force=np.array([True, True, False, True]), y=np.ones(4))
    new = {k: np.ones_like(v) for k, v in old.items()}
    with pytest.raises(ValueError):
        cache.replace(d, old, new)
    for k in ("cp_force", "pol_force"):
        new[k][2] = 0.0
    gold = old.copy()
    gold.update(y=d["y"], has_force=d["has_force"])
    cache.replace(gold, old, new)
    for k in cols:
        np.testing.assert_array_equal(gold[k], new[k])
    assert gold["y"] is d["y"] and gold["has_force"] is d["has_force"]
    with pytest.raises(AssertionError):
        cache.replace(gold, old, new)


def test_no_confirmation_without_four_upper_bounds(api):

    m = api("coupled_fit.confirm")
    assert m.PRIMARY == ("p78r2", "p65r2")
    assert len(set(m.MODELS)) == len(m.MODELS) == 16
    assert len(set(m.CONTRASTS)) == len(m.CONTRASTS)
    assert all(x in m.MODELS for c in m.CONTRASTS for x in c)
    key = {"mutual": True, "static": False}
    good = {"pairs": {"upper": [-0.1, -0.2]}, "endpoints": {"upper": [-0.1, -0.1]}}
    assert m.prior.decision(key, good)
    assert not m.prior.decision({"mutual": False}, good)
    for side in good:
        for j in range(2):
            row = [-0.1, -0.2]
            row[j] = 0.0
            assert not m.prior.decision(key, dict(good, **{side: {"upper": row}}))


def test_no_transfer_from_changed_formula(api, tmp_path):

    f = api("coupled_fit.fields")
    rng = np.random.default_rng(5)
    a, _ = example(api)
    h = rng.normal(size=(3, 256))
    p = np.column_stack([a["q"], [-0.5, 0.25, 0.25], a["grid"], a["core"]])
    base = f.table(a, (h, p), np.zeros((256, 2)), False)
    assert a["q"] == base["q"] and a["grid"] == base["grid"]
    b = f.table(a, (h, p), rng.normal(size=(256, 2)) * 0.015, False)
    for k in ("core", "recipe", "coeff", "z", "smiles"):
        assert base[k] == b[k] == a[k]
    np.testing.assert_array_equal(base["alpha"], b["alpha"])
    assert abs(sum(b["q"])) < 1e-10 and not np.allclose(b["q"], a["q"])
    with pytest.raises(ValueError):
        f.binding(tmp_path, "changed")


def test_legacy_development_force_components_only_shift_labeled_rows(api):

    mod = api("coupled_fit.cache")
    # DES kept component derivatives while both reference and total were zero.
    # The old and new labeled forces intentionally differ on the live row.
    a = dict(
        domain=np.array([False, True]),
        force=np.zeros((2, 3)),
        cp=np.array([2.0, 7.0]),
        pol=np.array([0.3, -0.5]),
        cp_force=np.array([[266.0, 4.0, 8.0], [5.0, 4.0, 3.0]]),
        pol_force=np.array([[-11.0, 8.0, 6.0], [1.0, 2.0, 3.0]]),
        static=np.array([10.0, 11.0]),
        mutual=np.array([11.0, 12.0]),
        f_static=np.array([[0.0, 0.0, 0.0], [17.0, 19.0, 23.0]]),
        f_mutual=np.array([[0.0, 0.0, 0.0], [21.0, 18.0, 14.0]]),
    )
    v = dict(
        cp=a["cp"] + 1.0,
        pol=a["pol"] - 2.0,
        cp_force=np.array([[0.0, 0.0, 0.0], [8.0, 3.0, -1.0]]),
        pol_force=np.array([[0.0, 0.0, 0.0], [7.0, 3.0, 1.0]]),
    )
    y = mod.shifted(a, v)
    np.testing.assert_allclose(y["static"], [11.0, 12.0])
    np.testing.assert_allclose(y["mutual"], [10.0, 11.0])
    np.testing.assert_array_equal(y["f_static"], [[0.0, 0.0, 0.0], [20.0, 18.0, 19.0]])
    np.testing.assert_array_equal(y["f_mutual"], [[0.0, 0.0, 0.0], [30.0, 18.0, 8.0]])
    assert a["cp_force"][0, 0] == 266.0
    for data, key in (
        (a, "force"),
        (a, "f_static"),
        (a, "f_mutual"),
        (v, "cp_force"),
        (v, "pol_force"),
    ):
        data[key][0, 0] = 1.0
        with pytest.raises(ValueError, match="energy-only"):
            mod.shifted(a, v)
        data[key][0, 0] = 0.0
