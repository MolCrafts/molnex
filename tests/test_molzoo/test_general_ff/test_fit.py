"""Reproducible CPU fitting and recovery, using only synthetic MolPy examples."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from molzoo.general_ff import chemistry, fit, graph, physics, readout, training, vdw


def sample(text, frames=7, *, dtype=np.float32):
    mol = chemistry.prepare(text)[1]
    g = graph.build(mol, np.zeros((mol.n_atoms, 513)), vdw.INITIAL)
    x = chemistry.coordinates(mol, seed=144)
    labels = x + np.random.default_rng(140).normal(0, 0.01, (frames, *x.shape))
    energy, force = physics.evaluate(g, labels, physics.prior(g))
    return training.sample(g, labels, energy.sum(1), force, dtype=dtype)


def test_same_seed_same_update_without_global_random_state():
    row = sample("CCO")
    state = torch.get_rng_state().clone()
    a, b = fit.Trainer(row), fit.Trainer({"ethanol": row})
    torch.testing.assert_close(a.model.state_dict(), b.model.state_dict(), atol=0, rtol=0)
    before = {k: v.clone() for k, v in a.model.state_dict().items()}
    metrics = a.step()
    assert metrics == b.step()
    assert metrics["step"] == metrics["epoch"] == metrics["molecules"] == 1
    assert np.isfinite(list(metrics.values())).all()
    assert metrics["grad_norm"] > 0 and metrics["loss"] > 0
    assert any(not torch.equal(before[k], v) for k, v in a.model.state_dict().items())
    torch.testing.assert_close(a.model.state_dict(), b.model.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(torch.get_rng_state(), state, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_resumes_exactly_across_an_epoch_without_changing_original(dtype):
    rows = [sample(s, dtype=np.float64) for s in ("O", "CCO", "[H][H]", "CC(=O)N", "C=C")]
    net = readout.Readout(width=16, dtype=dtype).eval().requires_grad_(False)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    config = fit.Config(seed=144, batch_size=2, gram_block_size=1, learning_rate=0.00055)
    trainer = fit.Trainer(training.Records(rows), net, config=config)
    assert trainer.model is not net
    for _ in range(2):
        trainer.step()
    with TemporaryDirectory() as folder:
        file = Path(folder) / "state.pt"
        trainer.save(file)
        with pytest.raises(FileExistsError):
            trainer.save(file)
        assert list(Path(folder).iterdir()) == [file]
        payload = torch.load(file, map_location="cpu", weights_only=True)
        assert set(payload) == {"schema", "model", "optimizer", "steps", "config", "samples_sha256"}
        resumed = fit.Trainer.resume(file, iter(rows))
        assert resumed.config == config and resumed.steps == 2
        assert resumed.model.local.weight.dtype == dtype
        for _ in range(4):
            assert trainer.step() == resumed.step()
            torch.testing.assert_close(
                trainer.model.state_dict(), resumed.model.state_dict(), atol=0, rtol=0
            )
            torch.testing.assert_close(
                trainer._optimizer.state_dict(), resumed._optimizer.state_dict(), atol=0, rtol=0
            )
        with pytest.raises(ValueError, match="samples changed"):
            fit.Trainer.resume(file, rows[::-1])
        changed = replace(rows[0], energy=rows[0].energy + 1e-5)
        with pytest.raises(ValueError, match="samples changed"):
            fit.Trainer.resume(file, [changed, *rows[1:]])
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    torch.testing.assert_close(before, net.state_dict(), atol=0, rtol=0)


def test_nonfinite_objective_and_gradients_never_advance_optimizer():
    row = sample("O")
    trainer = fit.Trainer(row)
    initial = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    param = trainer.model.local.weight
    with param.register_hook(lambda g: g * float("nan")):
        with pytest.raises(RuntimeError, match="non-finite"):
            trainer.step()
    assert trainer.steps == 0 and not trainer._optimizer.state
    torch.testing.assert_close(initial, trainer.model.state_dict(), atol=0, rtol=0)
    with torch.no_grad():
        param.fill_(float("nan"))
    with pytest.raises(ValueError, match="objective"):
        trainer.step()
    assert trainer.steps == 0 and not trainer._optimizer.state
    with TemporaryDirectory() as folder:
        with pytest.raises(ValueError, match="Nonfinite"):
            trainer.save(Path(folder) / "state.pt")
        assert not list(Path(folder).iterdir())


def test_invalid_fit_settings():
    with pytest.raises(ValueError, match="training samples"):
        fit.Trainer([])
    with pytest.raises(ValueError, match="optimizer settings"):
        fit.Config(learning_rate=float("nan"))
    with pytest.raises(ValueError, match="batch settings"):
        fit.Config(gram_block_size=0)


def test_checkpoint_export_is_read_only_and_rejects_changed_tensor_shapes(tmp_path):
    trainer = fit.Trainer(sample("CCO"))
    target = tmp_path / "checkpoint.pt"
    trainer.save(target)
    state = torch.random.get_rng_state()
    model = fit.load_readout(target)
    assert not model.training and not any(t.requires_grad for t in model.parameters())
    torch.testing.assert_close(model.state_dict(), trainer.model.state_dict(), rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), state)
    payload = torch.load(target, weights_only=True)
    payload["model"]["local.bias"] = torch.zeros(1)
    torch.save(payload, target)
    with pytest.raises(ValueError, match="Incompatible readout"):
        fit.load_readout(target)
    target.write_bytes(b"")
    with pytest.raises(ValueError, match="decode"):
        fit.load_readout(target)


@pytest.mark.parametrize("text,scale", [("[H][H]", 1.0), ("CCO", 0.70)])
def test_nearly_exact_supervised_fit_does_not_lose_force_residual(text, scale):
    from molzoo.general_ff import Labels

    mol = chemistry.prepare(text)[1]
    g = graph.build(mol, np.zeros((mol.n_atoms, 513)), vdw.INITIAL)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(140)
        model = readout.Readout()
    coeff = readout.predict(readout.Heads(model), [g])[0]
    xyz = chemistry.coordinates(mol, 146) * scale
    poses = xyz + np.random.default_rng(140).normal(0, 0.003, (10, *xyz.shape))
    energy, force = physics.evaluate(g, poses, coeff)
    labels = Labels(g.z, poses, energy.sum(1), force)
    sample = labels.reduce(mol, g)
    assert sample.upper.dtype == sample.energy.dtype == np.float64
    trainer = fit.Trainer(sample, model)
    batch = trainer._batches[0]
    score, mse, relative, _ = trainer._loss(batch.inputs, *batch.stats)
    assert trainer.model.local.weight.dtype == batch.inputs[0].dtype == torch.float32
    assert score.dtype == mse.dtype == relative.dtype == torch.float64
    assert mse.detach().abs().max() < 1e-8 and relative.detach().abs().max() < 1e-18
    result = trainer.step()
    assert result["force_rmse"] < 1e-4 and result["energy_rmse"] < 1e-9


def test_resume_validates_every_optimizer_slot(tmp_path):
    row = sample("CCO")
    trainer = fit.Trainer(row)
    trainer.step()
    valid = tmp_path / "valid.pt"
    trainer.save(valid)
    broken = tmp_path / "invalid.pt"
    for defect in ("wrong_id", "shape", "missing", "step", "negative"):
        data = torch.load(valid, map_location="cpu", weights_only=True)
        slots = data["optimizer"]["state"]
        if defect == "wrong_id":
            slots[999] = slots.pop(0)
        elif defect == "shape":
            slots[0]["exp_avg"] = torch.zeros(1)
        elif defect == "missing":
            del slots[0]["exp_avg_sq"]
        elif defect == "step":
            slots[0]["step"] += 1
        else:
            slots[0]["exp_avg_sq"].fill_(-1)
        torch.save(data, broken)
        with pytest.raises(ValueError, match="optimizer checkpoint"):
            fit.Trainer.resume(broken, row)


def test_step_preserves_the_callers_cpu_precision_context():
    row = sample("CCO", dtype=np.float64)
    first, second = fit.Trainer(row), fit.Trainer(row)
    expected = first.step()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert second.step() == expected
        assert torch.is_autocast_enabled("cpu")
    torch.testing.assert_close(first.model.state_dict(), second.model.state_dict(), atol=0, rtol=0)
    backend = getattr(torch.backends.mkldnn, "matmul", None)
    if backend is None:
        return  # Older PyTorch releases only expose a global precision policy.
    mode = backend.fp32_precision
    try:
        backend.fp32_precision = "bf16"
        with pytest.raises(ValueError, match="highest CPU matmul precision"):
            second.step()
        assert backend.fp32_precision == "bf16"
        assert second.steps == 1
    finally:
        backend.fp32_precision = mode
