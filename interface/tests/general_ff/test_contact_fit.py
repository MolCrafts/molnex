"""A small loss reduction is insufficient to certify a bounded optimum."""

from types import SimpleNamespace

import molpy as mp
import numpy as np
import pytest

from bonded_profiles import contact_fit as fit


def test_contact_force_audit_detects_distorted_pair_distance(monkeypatch):
    mols = {
        "a": dict(x=[[0.0, 0.0, 0.0]], z=[5], types=["B"], q=[0.4]),
        "b": dict(x=[[0.0, 0.0, 0.0]], z=[9], types=["F"], q=[-0.4]),
    }
    row = dict(target="a", probe="b", kind="B", matrix=np.eye(3), shift=[3.0, 0.5, -0.4])
    args = (mols, row, fit.vdw.ANCHORS, fit.ZERO)
    energy, force = fit.direct(*args)
    assert np.isfinite(energy) and energy < 0
    np.testing.assert_array_equal(force[0], -force[1])
    lengths = mp.op.vector_lengths
    monkeypatch.setattr(mp.op, "vector_lengths", lambda vectors: 1.001 * lengths(vectors))
    with pytest.raises(ValueError, match="distance"):
        fit.direct(*args)


def test_archived_types_cannot_be_used_to_sign_current_fit():
    labels = fit.labels
    past = labels.type_source(labels.PANEL_159)
    assert past == labels.type_source(labels.PANEL_155) == labels.type_source(labels.PANEL_158)
    assert labels.type_source(labels.PANEL) == fit.digest(fit.vdw.__file__) != past
    assert labels.type_source(labels.PANEL_160) != past
    assert (
        labels.ARCHIVED[labels.PANEL_160].calculator != labels.ARCHIVED[labels.PANEL_159].calculator
    )
    with pytest.raises(ValueError, match="Unregistered"):
        labels.type_source("changed")


@pytest.mark.parametrize("number", [155, 158, 159, 160])
def test_no_refitting_or_new_labels_on_archives(tmp_path, monkeypatch, number):
    labels = fit.labels
    key = getattr(labels, f"PANEL_{number}")
    monkeypatch.setattr(labels, "panel_key", lambda _: key)
    with pytest.raises(ValueError, match="read-only"):
        fit.fit(tmp_path, None, None)
    with pytest.raises(ValueError, match="read-only"):
        labels.run(tmp_path, tmp_path, 1, False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "part", ["checks", "selected", "development", "held", "lock", "comparison"]
)
def test_archive_authenticates_both_partitions_and_forecast(tmp_path, monkeypatch, part):
    labels = fit.labels
    key = labels.PANEL_160
    folder = tmp_path / "records"
    policy = tmp_path / "evidence/selection.md"
    policy.parent.mkdir()
    policy.write_text("thresholds")
    stamp = {
        k: fit.save(folder / f"{k}.json", {"name": k})
        for k in ("checks", "selected", "development", "held")
    }
    note = dict(
        panel=key,
        types=labels.type_source(key),
        selection=fit.digest(policy),
        preflight=stamp["checks"],
        parameters=stamp["selected"],
        development=stamp["development"],
    )
    lock = fit.save(folder / "lock.json", note)
    signature = fit.save(folder / "comparison.json", dict(lock=lock, held=stamp["held"]))
    monkeypatch.setitem(labels.ARCHIVED, key, labels.ARCHIVED[key]._replace(comparison=signature))
    assert labels.archived_lock(tmp_path, key) == note
    (folder / f"{part}.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed|Altered"):
        labels.archived_lock(tmp_path, key)


class Linear:
    def evaluate(self, x):
        return x, np.eye(2)


def test_resume_stalled_starts_and_keep_projected_boundary(monkeypatch):
    calls = []
    stop = np.array([0.8, -0.85])
    target = np.array([0.9, -1.5])
    solver = fit.minimize

    def stalled(fun, x, **kwargs):
        calls.append(x.copy())
        if len(calls) == 1:
            value, grad = fun(stop)
            return SimpleNamespace(x=stop, fun=value, jac=grad, success=True)
        return solver(fun, x, **kwargs)

    monkeypatch.setattr(fit, "minimize", stalled)
    x, details = fit.solve(Linear(), target, 0.25, 0.0)
    np.testing.assert_array_equal(calls[1], stop)
    np.testing.assert_array_equal([calls[0], *calls[2:]], fit.STARTS)
    np.testing.assert_allclose(x, [0.9, -1.0], rtol=0, atol=1e-7)
    assert details["starts"] == 9 and details["active"] == [False, True]
    assert details["gradient"] < 1e-6 and details["restarts"] == 1


@pytest.mark.parametrize("invalid", [False, True])
def test_still_reject_stalls_and_nonfinite_gradients(monkeypatch, invalid):
    attempts = []

    def stalled(fun, x, **kwargs):
        attempts.append(x)
        return SimpleNamespace(
            x=np.zeros(2),
            fun=1.0,
            jac=np.array([np.inf if invalid else 1e-5, 0.0]),
            success=True,
        )

    monkeypatch.setattr(fit, "minimize", stalled)
    with pytest.raises(ValueError, match="Fit did not converge"):
        fit.solve(Linear(), np.ones(2), 0.75, 0.0)
    assert len(attempts) == (1 if invalid else 2)


def test_native_contact_receipt_checks_the_build_even_at_the_same_version(tmp_path, monkeypatch):
    import chemistry
    from field_response.common import digest, save

    labels = fit.labels
    panel = labels.panel
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    for name in ("spec.md", "panel.md"):
        (evidence / name).write_text(name)
    mapped = chemistry.explicit_smiles("O")
    graph = chemistry.mapped_mol(mapped)
    atom = dict(
        mapped=mapped,
        z=chemistry.numbers(graph),
        types=[fit.vdw.NAMES[i] for i in fit.vdw.assign(graph)],
    )
    proof = dict(
        molpy=mp.__version__,
        extension=digest(mp._core.__file__),
        reference=panel.REFERENCE,
        program=digest(panel.__file__),
        source={"vdw.py": digest(fit.vdw.__file__), "chemistry.py": digest(chemistry.__file__)},
        spec=digest(evidence / "spec.md"),
        plan=digest(evidence / "panel.md"),
        tie_atol=panel.TIE_ATOL,
    )
    path = tmp_path / "records/panel.json"
    stamp = save(path, dict(proof=proof, molecules={"O": atom}))
    monkeypatch.setattr(labels, "PANEL", stamp)
    assert labels.registered(tmp_path)["molecules"] == {"O": atom}
    alternate = tmp_path / "same-version.so"
    alternate.write_bytes(b"different conformer implementation")
    monkeypatch.setattr(mp._core, "__file__", str(alternate))
    with pytest.raises(ValueError, match="Changed native contact preparation"):
        labels.registered(tmp_path)
