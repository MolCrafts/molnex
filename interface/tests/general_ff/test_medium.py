"""Exercise Medium dispatch, identity at zero correction and graph isolation."""

from __future__ import annotations

from functools import partial

import pytest
import torch

from medium import batch, shards
from medium.fit import frozen_signature
from medium.grouped import GroupedMedium, group_atoms
from medium.model import ElementUpdate, Medium, tile_plan
from packed import packed_graph, sha
from permanent import Permanent
from reference import ELEMENTS, VERSION
from routed.message import Effective
from train import atomic_save, save_json


def graph(numbers, charge):
    n = len(numbers)
    node = torch.zeros(n, 24, dtype=torch.double)
    node[torch.arange(n), [ELEMENTS.index(z) for z in numbers]] = 1
    node[0, 12] = charge
    edge = torch.zeros(n - 1, 6, dtype=torch.double)
    edge[:, 0] = 1
    pairs = torch.arange(n - 1)[:, None] + torch.tensor([0, 1])[None, :]
    g = packed_graph(node, edge, pairs, node[:, 12], torch.arange(n))
    return dict(g, z=torch.tensor(numbers))


def both(a, b):
    n = torch.tensor([len(a["z"]), len(b["z"])])
    g = {
        k: torch.cat((v, b[k] + n[0] if k in ("pairs", "equivalent") else b[k]))
        for k, v in a.items()
    }
    return dict(
        g,
        n=n,
        owner=torch.repeat_interleave(torch.arange(2), n),
        mask=torch.ones(int(n.sum()), dtype=torch.bool),
    )


@pytest.mark.parametrize(
    "elements", ([11], [0] * 16, [6, 9, 1, 7, 6, 6, 3, 5, 7], list(range(12)), [3] * 100 + [11] * 2)
)
@pytest.mark.parametrize("block", (1, 4, 16))
def test_tiled_dispatch(elements, block):
    torch.manual_seed(32)
    w = ElementUpdate(12, 16, 8).double()
    x = torch.randn(len(elements), 16, dtype=torch.double, requires_grad=True)
    a = torch.tensor(elements)
    tile = tile_plan(a, 12, block)
    assert torch.equal(tile.gather[tile.scatter], torch.arange(len(a)))
    assert torch.equal(tile.types[tile.scatter // block], a)
    y = w(x, tile)
    z = w(x, [(k, torch.where(a == k)[0]) for k in range(12)])
    torch.testing.assert_close(y, z, rtol=0, atol=1e-13)
    target = torch.randn_like(y)

    def grad(v):
        return torch.autograd.grad(v, (x, w.up, w.down), target)

    for i, j in zip(grad(y), grad(z), strict=True):
        torch.testing.assert_close(i, j, rtol=0, atol=1e-12)


def tiny_model():
    torch.manual_seed(901)
    prior = Permanent({}).double()
    with torch.no_grad():
        prior.flow[-1].weight.normal_(std=0.03)
        prior.slots[6:] = 2
        prior.prior[6:, 0, 0] = 2
    point = Effective.start("b7s", prior.state_dict(), 30)
    with torch.no_grad():
        for layer in point.layers:
            layer.receive.weight.normal_(std=0.012)
    net = Medium(width=256, depth=2, rank=16, tile=4).double()
    net.restore_parents(prior.state_dict(), point.state_dict())
    return net, prior, point


def flatten(d):
    return {"effective": d["effective"], **d["physical"]}


@pytest.mark.parametrize("atoms", [[7, 1, 7, 8, 6, 6, 1], list(reversed(ELEMENTS)), [1]])
def test_grouped_backbone_matches_tiled_with_original_optimizer(atoms):
    model, _, _ = tiny_model()
    a = graph([8, 6, 6, 7, 8], -1)
    b = graph(atoms, 1)
    packed = batch.pack([a, b])
    grouped = group_atoms(packed)
    order = grouped["group_order"]
    assert torch.equal(order[grouped["group_inverse"]], torch.arange(len(order)))
    assert sum(grouped["group_sizes"]) == len(order)
    opt = torch.optim.AdamW(model.trainable(), lr=0.0001)
    net = GroupedMedium(model)
    assert set(net.state_dict()) == set(model.state_dict())
    assert all(x is y for x, y in zip(net.parameters(), model.parameters(), strict=True))
    assert frozen_signature(net) == frozen_signature(model)
    before = flatten(model(packed))
    after = flatten(net(grouped))
    torch.testing.assert_close(after, before, rtol=0, atol=1e-12)
    torch.testing.assert_close(net(a, reference=True), model(a, reference=True), rtol=0, atol=1e-12)
    signals = {k: torch.randn_like(v) for k, v in before.items()}

    def score(record):
        return sum((v * signals[k]).sum() for k, v in record.items())

    reference = torch.autograd.grad(score(before), model.trainable())
    score(after).backward()
    for p, g in zip(net.trainable(), reference, strict=True):
        torch.testing.assert_close(p.grad, g, rtol=0, atol=1e-11)
    opt.step()
    torch.testing.assert_close(net(grouped), model(packed), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="spans"):
        net(dict(grouped, group_sizes=(len(order),)))


def test_zero_correction_reproduces_frozen_controls():
    net, ref, point = tiny_model()
    with torch.no_grad():
        for p in net.trainable():
            p.zero_()
    for g in (graph([6, 1, 1, 6, 8], 0), graph([7, 1, 1, 1], 1), graph([17], -1)):
        out = net(g)
        torch.testing.assert_close(out["effective"], point(g), atol=1e-12, rtol=0)
        for k, v in ref(g).items():
            torch.testing.assert_close(out["physical"][k], v, atol=1e-12, rtol=0)


def test_unchanged_by_other_graph_or_labels():
    net, _, _ = tiny_model()
    a, b = graph([6, 1, 8], 0), graph([7, 1, 1, 1], 1)
    batch = both(a, b)
    valid = flatten(net(batch))
    before, after = flatten(net(a, reference=True)), flatten(net(b, reference=True))
    bad = flatten(net(dict(batch, net=torch.ones(2) * 100, q=torch.randn(7), x=torch.randn(7, 3))))
    for k, x in valid.items():
        torch.testing.assert_close(x, torch.cat((before[k], after[k])), rtol=0, atol=1e-11)
        torch.testing.assert_close(x, bad[k], rtol=0, atol=1e-11)
    for k in ("effective", "charge"):
        assert float(before[k].sum().detach()) == pytest.approx(0, abs=1e-12)
        assert float(after[k].sum().detach()) == pytest.approx(1, abs=1e-12)


def test_missing_elements_and_invalid_requests():
    with pytest.raises(ValueError):
        Medium([1, 1])
    with pytest.raises(ValueError):
        Medium([1, 2])
    with pytest.raises(ValueError):
        Medium(profile="unknown")
    m = Medium([1, 6], profile="effective", width=256, depth=1, rank=16, tile=4).double()
    with pytest.raises(ValueError, match="not loaded"):
        m(graph([6, 8], 0))
    assert m.physical is None


def test_export_skeleton_never_alters_real_random_initialization():
    initial = torch.random.get_rng_state()
    try:
        torch.manual_seed(272)
        expected = torch.nn.init.normal_(torch.empty(4), std=2.0)
        torch.manual_seed(272)
        with shards._SkipMetaNormal():
            shape = torch.empty(4, device="meta")
            assert torch.nn.init.normal_(shape) is shape
            actual = torch.nn.init.normal_(torch.empty(4), std=2.0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        before = torch.random.get_rng_state()
        skeleton = shards.skeleton([1, 6, 7, 8], "effective")
        assert all(v.is_meta for v in skeleton.parameters())
        assert torch.equal(before, torch.random.get_rng_state())
    finally:
        torch.random.set_rng_state(initial)


def test_parameters_and_mask():
    with torch.device("meta"):
        full = Medium()
        point = Medium([1, 6, 7, 8], profile="effective")
        cloud = Medium([1, 6, 7, 8], profile="cloud")
    assert sum(v.numel() for v in full.parameters()) == 37689356
    assert sum(v.numel() for v in full.trainable()) == 36487430
    assert sum(v.numel() for v in point.parameters()) < 21000000
    assert cloud.physical.residual[-1].out_features == 1 and cloud.effective is None


def test_freeze_after_joint_step():
    model, _, _ = tiny_model()
    a = graph([6, 8, 1, 1], 0)
    opt = torch.optim.AdamW(model.trainable(), lr=1e-4)
    saved = frozen_signature(model)
    pred = flatten(model(a))
    (
        pred["effective"].square().sum()
        + pred["charge"].square().sum()
        + pred["coefficients"].square().sum()
        + pred["shell_inverse_width"].sum()
    ).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable())
    opt.step()
    assert saved == frozen_signature(model)


@torch.inference_mode()
def test_cpu_inference_never_joins_charge_groups():
    model, _, _ = tiny_model()
    ion = graph([17], -1)
    cation = graph([7, 1, 1], 1)
    neutral = graph([8, 6, 6, 8], 0)
    neutral["equivalent"] = torch.tensor([0, 1, 1, 0])
    neutral["count"] = torch.full((4,), 2)
    inputs = [ion, cation, neutral, ion]
    grouped = list(batch.infer(model, inputs, limit=4))
    assert [len(g) for g, _ in grouped] == [2, 1, 1]
    for graphs, values in grouped:
        for g, actual in zip(graphs, values, strict=True):
            expected = model(g, reference=True)
            for k, v in flatten(expected).items():
                torch.testing.assert_close(flatten(actual)[k], v, rtol=0, atol=1e-12)
    assert len(list(batch.blocks([neutral], 1))) == 1
    with pytest.raises(ValueError, match="limit"):
        list(batch.blocks([neutral], 0))
    with pytest.raises(ValueError, match="Invalid local"):
        batch.pack([ion, dict(cation, pairs=torch.tensor([[0, 1], [1, 3]]))])
    with pytest.raises(ValueError, match="Invalid local"):
        batch.pack([dict(ion, equivalent=torch.tensor([1])), neutral])


def test_medium_subnetwork_can_be_moved_without_other_files(tmp_path, monkeypatch):
    model, _, _ = tiny_model()
    monkeypatch.setattr(shards, "Medium", partial(Medium, width=256, depth=2, rank=16, tile=4))
    source = tmp_path / "model.pt"
    meta = dict(
        arm="b8m",
        labels=VERSION,
        step=5,
        parents={"b5all": "1" * 64, "b7s": "2" * 64},
        key="a" * 64,
    )
    atomic_save(dict(**meta, weights=model.state_dict()), source)
    save_json(dict(**meta, weights_sha256=sha(source)), tmp_path / "complete.json")
    path = tmp_path / "b8m"
    stamp = shards.split(source, path)
    with pytest.raises(FileExistsError):
        shards.split(source, path)
    g = graph([1, 6, 6, 8], 0)
    complete = model(g, reference=True)
    elements = [6, 8, 1]
    for choice, heads in shards.OPTIONS.items():
        selected = tmp_path / choice
        selected.mkdir()
        for name in ("manifest.json", "manifest.sha256", *shards.names(elements, choice)):
            (selected / name).hardlink_to(path / name)
        route, info = shards.load(selected, elements, choice, expected_hash=stamp)
        assert route.profile == choice and info["retained"] < info["parameters"]
        assert info["elements"] == [1, 6, 8]
        assert info["bytes"] == sum((selected / k).stat().st_size for k in info["used"])
        assert set(info["used"]) == {
            "shared.pt",
            "z1.pt",
            "z6.pt",
            "z8.pt",
            *(key + ".pt" for key in heads),
        }
        with torch.inference_mode():
            out = route(g, reference=True)
        if choice in ("effective", "joint"):
            torch.testing.assert_close(out["effective"], complete["effective"], rtol=0, atol=1e-12)
        else:
            assert "effective" not in out
        if choice == "effective":
            assert "physical" not in out
        else:
            for k, v in out["physical"].items():
                if k == "hidden":
                    assert choice == "response"
                    torch.testing.assert_close(v, model.core.encoder(g), rtol=0, atol=1e-12)
                elif k == "coefficients" and choice == "dipole":
                    torch.testing.assert_close(
                        v, complete["physical"][k][:, :2], rtol=0, atol=1e-12
                    )
                elif k == "coefficients" and choice == "cloud":
                    assert v.shape == (4, 0)
                else:
                    torch.testing.assert_close(v, complete["physical"][k], rtol=0, atol=1e-12)
            if choice == "point":
                assert set(out["physical"]) == {"charge"}
            if choice in ("dipole", "quadrupole"):
                assert set(out["physical"]) == {"coefficients", "charge"}
                assert "cloud.pt" not in info["used"]
                assert ("quadrupole.pt" in info["used"]) == (choice == "quadrupole")
    with pytest.raises(ValueError, match="manifest"):
        shards.load(path, elements, "joint", expected_hash="0" * 64)
    with pytest.raises(FileNotFoundError):
        shards.load(tmp_path / "point", elements, "physical", expected_hash=stamp)
    damaged = tmp_path / "point/z6.pt"
    damaged.unlink()
    damaged.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Wrong element"):
        shards.load(tmp_path / "point", elements, "point", expected_hash=stamp)
