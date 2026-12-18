"""Independent reference, checks of the physical invariants, and small-set gates."""

from __future__ import annotations

import copy

import numpy as np
import torch

from response_core import (
    CLIP,
    HIGH,
    LOW,
    SEED,
    THOLE,
    TOL,
    compute,
    initialize,
    optimizer_for,
    plan,
    step,
    system,
)


def separate(net, element, avg, feats, points):
    """Compute direct physical A^{-1}U on an unpadded molecule, with no sqrt scaling."""
    n = len(element)
    logits = torch.index_select(net.bias, 0, element)
    if net.arm != "element":
        first, _, last = net.net
        y = feats @ first.weight.T + first.bias
        logits = logits + 0.25 * ((y * y.sigmoid()) @ last.weight.T + last.bias).flatten()
    alpha = LOW + (HIGH - LOW) / (1 + torch.exp(-torch.mv(avg, logits)))
    i, j = torch.triu_indices(n, n, 1, device=points.device)
    delta = points[i] - points[j]
    r = torch.linalg.vector_norm(delta, dim=1)
    unit = delta / r[:, None]
    v = THOLE * (r / (alpha[i] * alpha[j]) ** (1 / 6)) ** 3
    f = -torch.expm1(-v)
    eye = torch.eye(3, dtype=points.dtype, device=points.device)
    outer = torch.einsum("ni,nj->nij", unit, unit)
    blocks = (f[:, None, None] * eye - 3 * (f - v * torch.exp(-v))[:, None, None] * outer) / r[
        :, None, None
    ] ** 3
    mat = points.new_zeros((n, n, 3, 3))
    mat[i, j] = blocks
    mat[j, i] = blocks
    a = mat.permute(0, 2, 1, 3).reshape(3 * n, 3 * n) + torch.diag(
        alpha.reciprocal().repeat_interleave(3)
    )
    electric = eye.repeat(n, 1)
    induced = torch.linalg.solve(a, electric)
    residual = (a @ induced - electric).detach().abs().max()
    min_eig = torch.linalg.eigvalsh(a.detach()).min()
    return alpha, induced.reshape(n, 3, 3).sum(0), residual, min_eig


def gap(x, y):
    return float((x.detach() - y.detach()).abs().max())


def params(net, grad=False):
    return torch.cat([(p.grad if grad else p).detach().flatten() for p in net.parameters()])


def parity(net, b, valid):
    slow = copy.deepcopy(net)
    opt, sched = optimizer_for(net, 512)
    opt2, sched2 = optimizer_for(slow, 512)
    loss, terms, alpha, p, info = compute(net, b)
    other = [
        separate(slow, *(b[k][j] for k in ("element", "avg", "features", "xyz")))
        for j in range(valid)
    ]
    a2, p2, res, eig = [torch.stack(v) for v in zip(*other, strict=True)]
    diff = p2 - b["target"][:valid]
    n = a2.size(1)
    second = torch.stack(
        (
            torch.linalg.matrix_norm(diff) ** 2 / 3,
            torch.stack([v.trace() for v in diff]).square() / 9,
        ),
        -1,
    ) / (n**2)
    objective = second.sum() * (50 / b["normalizer"])
    loss.backward()
    objective.backward()
    checks = dict(
        alpha=gap(alpha[:valid], a2),
        response=gap(p[:valid], p2),
        losses=gap(terms[:valid], second),
        objective=gap(loss, objective),
        gradients=gap(params(net, True), params(slow, True)),
        pad=float(terms[valid:].detach().abs().sum()),
        residual=float(res.max()),
        solver_info=float(info.abs().max()),
    )
    groups = {key: float(v.grad.norm()) for key, v in net.named_parameters()}
    matrix, _ = system(b["xyz"], alpha.detach())
    mineig = float(torch.linalg.eigvalsh(matrix).min())
    if (
        min(groups.values()) <= 0
        or not np.isfinite(list(groups.values())).all()
        or min(mineig, float(eig.min())) <= 0
    ):
        raise ValueError("Dead gradients or non-positive response")
    with torch.no_grad():
        idx = torch.arange(n - 1, -1, -1, device=alpha.device)
        changed = {**b}
        for key in ("xyz", "features", "element"):
            changed[key] = b[key][:, idx]
        changed["avg"] = b["avg"][:, idx][:, :, idx]
        rotation = alpha.new_tensor([[0.36, 0.48, -0.80], [-0.80, 0.60, 0.0], [0.48, 0.64, 0.60]])
        changed["xyz"] = changed["xyz"] @ rotation + 2.3
        changed["target"] = rotation.T @ b["target"] @ rotation
        _, e, a, rot, _ = compute(net, changed)
        checks.update(
            permutation=gap(alpha[:, idx], a),
            rotation=gap(rotation.T @ p @ rotation, rot),
            rigid_loss=gap(e, terms),
            equivalent=gap((b["avg"] @ alpha.unsqueeze(-1)).squeeze(-1), alpha),
        )
        altered = {**b, "xyz": b["xyz"].clone()}
        altered["xyz"][0, 0, 0] += 0.13
        checks.update(isolation=gap(compute(net, altered)[3][1:], p[1:]))
    for model, o, s in ((net, opt, sched), (slow, opt2, sched2)):
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
        o.step()
        s.step()
    checks.update(update=gap(params(net), params(slow)))
    if not all(0 <= v < TOL for v in checks.values()) or checks["residual"] >= 1e-9:
        raise ValueError(f"Numerical parity failed {checks}")
    return dict(
        errors=checks,
        grad_norms=groups,
        min_eig=float(eig.min()),
        scaled_min_eig=mineig,
        initial_alpha=[float(a2.detach().min()), float(a2.detach().max())],
        target_limits=[float(b["target"].min()), float(b["target"].max())],
        predicted_limits=[float(p.detach().min()), float(p.detach().max())],
    )


def tiny_ids(d):
    candidates = np.flatnonzero((d.sizes == 13) & (d.part == "train"))
    elements = d.data["element"][candidates, :13].cpu().numpy()
    rows = []
    for idx in [5, 4, 3, 2]:
        valid = np.flatnonzero((elements == idx).any(1))
        if not len(valid):
            raise ValueError("Missing site type")
        rows.append(int(candidates[valid[0]]))
    return np.array(list(dict.fromkeys(rows + candidates[:8].tolist()))[:8])


def small_set(d, arm, synthetic, iterations=256):
    ids = tiny_ids(d)
    (block,) = d.to_device(plan(d.sizes, ids, 128))
    b = d.batch(block, arm)
    valid = block[2]
    net = initialize(arm, d.device)
    if synthetic:
        # Reachable teacher, including its exact equivalence constraints and damping.
        other = initialize(arm, d.device, SEED + 1)
        with torch.no_grad():
            other.bias += other.bias.new_tensor([0.11, -0.19, 0.20, -0.13, 0.12, 0.14])
            b["target"] = compute(other, b)[3].detach()
    opt, sch = optimizer_for(net, iterations)
    start = params(net)
    with torch.no_grad():
        init = compute(net, b)[1][:valid].mean(0)
    profile = torch.stack([step(net, b, opt, sch) for _ in range(iterations)])
    with torch.no_grad():
        final = compute(net, b)[1][:valid].mean(0)
    ratio = float(final.sum() / init.sum())
    stats = dict(
        ids=[d.uid[i] for i in ids],
        iterations=iterations,
        first=init.tolist(),
        last=final.tolist(),
        fraction=ratio,
        movement=gap(start, params(net)),
        max_grad=float(profile[:, 3].max()),
        clip_fraction=float((profile[:, 3] > CLIP).double().mean()),
        alpha_range=[float(profile[:, 4].min()), float(profile[:, 5].max())],
        worst_solver_status=int(profile[:, 6].max()),
    )
    if (
        not torch.isfinite(profile).all()
        or stats["worst_solver_status"]
        or stats["movement"] <= 0
        or ratio >= (0.05 if synthetic else 0.98)
        or (synthetic and float(final.max()) > 1e-5)
    ):
        raise ValueError(f"Failed small-set learning {stats}")
    return stats


def physics(d, arm):
    checked = {}
    for n in (5, 9, 13, 15, 19, 23):
        ids = np.flatnonzero((d.sizes == n) & (d.part == "train"))[:4]
        (block,) = d.to_device(plan(d.sizes, ids, 128))
        checked[str(n)] = parity(initialize(arm, d.device), d.batch(block, arm), len(ids))
    return checked
