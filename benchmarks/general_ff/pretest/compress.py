"""Small, fit-graph-only approximations of the frozen valence networks.

No geometry, gradients or evaluation data enter these functions. All candidates
retain Readout's bounded physical parameterization and exchange symmetries.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from scipy.linalg import qr
from torch import nn

from molzoo.general_ff import fit, packing, readout
from molzoo.general_ff.validation import require

FAMILIES = ("bond", "angle", "proper", "improper")
# Fraction of the centered design's mean diagonal. Bias remains unpenalized.
RIDGE = 0.01


def _capture(net, inputs):
    """Capture preactivations and layer inputs without duplicating the forward."""
    x, y = {}, {}

    def save(name):
        def hook(_layer, args, result):
            x[name], y[name] = args[0], result

        return hook

    handles = [
        module.register_forward_hook(save(key))
        for key, module in net.named_modules()
        if isinstance(module, (nn.Linear, nn.SiLU))
    ]
    try:
        result = net(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    return x, y, result


def _ridge(layer, features, target):
    """Fit a residual about an existing affine map, in double precision."""
    if not len(features):
        return
    x = features.double()
    y = target.double() - (x @ layer.weight.double().T + layer.bias.double())
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram = x.T @ x
    penalty = RIDGE * gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(penalty)
    delta = torch.linalg.solve(gram, x.T @ y)
    layer.weight.add_(delta.T.to(layer.weight))
    layer.bias.add_((my - mx @ delta).to(layer.bias))


def _logits(inputs, terms, fallback, amplitudes):
    """Invert the mixed *linear* coefficients, with a safe saturated limit.

    For Morse rows B=f exp(2aδ), C=-2f exp(aδ)(exp(aδ)-1)/a.
    Thus 1+a C/(2B)=exp(-aδ). For fixed linear angles, δ is
    unidentifiable and the late model supplies its existing value.
    """
    bp, ap, tp, ip = (inputs[j].double() for j in (3, 6, 9, 11))
    bond, angle, proper, plane = terms
    ratio = 1 + bp[:, 2] * bond[:, 1] / (2 * bond[:, 0])
    require(bool((ratio > 0).all()), "Nonphysical bond transfer")
    b = torch.stack(
        (
            (bond[:, 0] * ratio.square() / bp[:, 1]).log() / 1.05,
            -ratio.log() / (0.18 * bp[:, 2]),
        ),
        1,
    )
    movable = ap[:, 2] > 0
    theta = fallback[1][:, 1].double().clone()
    theta[movable] = -angle[movable, 1] / (2 * angle[movable, 0] * ap[movable, 2])
    a = torch.stack(((angle[:, 0] / ap[:, 1]).log() / 1.10, theta), 1)
    t = (proper - tp) / amplitudes.double()
    p = (plane / ip).log() / 2.35
    # A convex mixture in physical space need not be in the single-head image.
    arrays = b, a, t, p
    require(all(torch.isfinite(v).all() for v in arrays), "Invalid calibration target")
    bound = 1 - 1e-6
    return (
        [v.clamp(-bound, bound).atanh() for v in arrays],
        {key: int((v.abs() > bound).sum()) for key, v in zip(FAMILIES, arrays, strict=True)},
    )


@torch.no_grad()
def collapse(teacher, inputs):
    """Approximate a dual readout with one calibrated late network."""
    require(teacher.late is not None, "Need two readouts")
    student = deepcopy(teacher.late)
    x, _, (late, fallback) = _capture(student, inputs)
    primary = teacher.primary(*inputs)[0]
    mixed = [
        b.double().lerp(a.double(), teacher.primary_fraction)
        for a, b in zip(primary, late, strict=True)
    ]
    logits, clipped = _logits(inputs, mixed, fallback, student.amplitudes)
    for family, target in zip(FAMILIES, logits, strict=True):
        _ridge(getattr(student, family)[-1], x[family + ".2"], target)
    return student, clipped


@torch.no_grad()
def interpolate(teacher):
    """Negative control. Averaging weights does not commute with the nonlinearities."""
    model = deepcopy(teacher.late)
    for p, origin in zip(model.parameters(), teacher.primary.parameters(), strict=True):
        p.lerp_(origin, teacher.primary_fraction)
    return model


def _choose(values, count, successors):
    """Pivot actual channels, weighted by the norm of their outgoing weights."""
    weight = torch.cat(successors, dim=0).double().norm(dim=0)
    if len(values) < 2:
        return weight.argsort(descending=True)[:count].sort().values
    design = values.double()
    design = (design - design.mean(0)) * weight
    _, order = qr(design.numpy(), pivoting=True, mode="r")
    return torch.from_numpy(np.sort(order[:count]).astype(np.int64))


def _seed(dest, source, rows, columns=slice(None)):
    dest.weight.copy_(source.weight[rows][:, columns])
    if dest.bias is not None:
        dest.bias.copy_(source.bias[rows])


def _columns(channels, width, extra=0):
    indices = [idx + i * width for i, idx in enumerate(channels)]
    if extra:
        indices.append(torch.arange(extra) + len(channels) * width)
    return torch.cat(indices)


@torch.no_grad()
def narrow(source, inputs, width):
    """Select node, edge and family channels. Refit each following affine map.

    Never mix channels through |a-b|. Select matching columns for both the sum
    and the absolute difference and regress on the actual new features.
    """
    w = source.width
    require(0 < width < w, "Width must be strictly smaller")
    dest = fit._new(140, width, source.local.weight.dtype).eval().requires_grad_(False)
    _, y, _ = _capture(source, inputs)
    # Column layout follows Readout.forward. Scalar attributes stay untouched.
    layouts = {
        "edge.0": ("nn", 13),
        "bond": ("e", 0),
        "angle": ("nee", 7),
        "proper": ("eeenn", 8),
        "improper": ("ne", 0),
    }
    channels = {}
    for token, name in (("n", "activation"), ("e", "edge.1")):
        successors = [
            source.get_submodule(key)[0].weight[:, i * w : (i + 1) * w]
            for key, (layout, _) in layouts.items()
            for i, code in enumerate(layout)
            if code == token
        ]
        channels[token] = _choose(y[name], width, successors)
    for key in ("local", "prior"):
        _seed(getattr(dest, key), getattr(source, key), channels["n"])

    # The edge block feeds all final families. Their inputs can be shared
    # after restoring this block and before changing any family weights.
    for keys in (("edge.0",), FAMILIES):
        x, _, _ = _capture(dest, inputs)
        for key in keys:
            old = source.get_submodule(key)
            new = dest.get_submodule(key)
            layout, extra = layouts[key]
            selected = _columns([channels[c] for c in layout], w, extra)
            hidden = _choose(y[key + ".1"], new[0].out_features, [old[2].weight])
            ends = channels["e"] if key == "edge.0" else slice(None)
            _seed(new[0], old[0], hidden, selected)
            _seed(new[2], old[2], ends, hidden)
            features = x[key + ".0"]
            _ridge(new[0], features, y[key + ".0"][:, hidden])
            active = new[1](new[0](features))
            _ridge(new[2], active, y[key + ".2"][:, ends])
    return dest


def candidates(teacher, fit_graphs):
    """The two frozen controls and all predeclared fit-only alternatives."""
    require(0 < len(fit_graphs) <= 64, "Expected at most 64 fit graphs")
    inputs = packing.valence([g.inputs() for g in fit_graphs], torch.float32)[0]
    single, clipped = collapse(teacher, inputs)
    models = {
        "spice": readout.Heads(teacher.primary),
        "joint": teacher,
        "late": readout.Heads(teacher.late),
        "interpolated": readout.Heads(interpolate(teacher)),
        "calibrated": readout.Heads(single),
    }
    for name, parent in (("spice", teacher.primary), ("joint", single)):
        for width in (48, 32):
            models[f"{name}{width}"] = readout.Heads(narrow(parent, inputs, width))
    return models, clipped
