"""Archived 72A/78A predictions, fit-only labels, and post-quarantine transform."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from field_response import common as c
from geometry_audit import sensitivity as s
from paired_overlap import kernel
from split_readout import features, fit, labels, metrics, pilot
from split_readout import kernel as k
from split_readout.kernel import checked

SPEC = "17666dd34421b789537e92a1cbda1bcf1e6ab026ff9803c4f2990fe5a970452d"
AUDIT = "b1b17f8b66df0e9983ec72fb5cd0e055425052d3b7a93c700fb9f46a9b4cd04b"
DESIGNS = dict(absolute=k.design, contact=kernel.design)
REGULARIZATION = (0.002, 0.02)


def signature(root):
    checked(c.digest(root / "evidence/spec.md") == SPEC, "Plan changed")
    return dict(
        spec=SPEC,
        train=s.TRAIN,
        geometry=s.GEOMETRY,
        history=pilot.RAW,
        audit=AUDIT,
        code={
            "/".join(Path(f).parts[-2:]): c.digest(f)
            for f in (
                __file__,
                kernel.__file__,
                k.__file__,
                s.__file__,
                features.__file__,
                metrics.__file__,
            )
        },
        regularization=list(REGULARIZATION),
        scales=list(kernel.SCALES),
        radii=list(kernel.RADII_Z),
        force_scale=k.SCALE,
    )


def inputs(history, audit):
    d = pilot.load(history)
    y = labels.load(history, "fit", s.TRAIN)
    fit.validate_pose_labels(d, y, "fit")
    mask, removed, record = s.inclusion(d, y, c.read(audit / "records/geometry.json", s.GEOMETRY))
    train = y["indices"][mask]
    checked(
        len(train) == 7245 and record["used_graphs"] == 319 and not d["dev"][train].any(),
        "Unexpected graph selection",
    )
    proj, site = features.descriptors(dict(d, site_dev=d["site_dev"] | removed))
    previous = c.read(audit / "records/sensitivity.json", AUDIT)
    weights = audit / "records/coefficients.npz"
    checked(c.digest(weights) == previous["weights"], "Different graph transform")
    with np.load(weights, allow_pickle=False) as fixed:
        for key, value in proj.items():
            np.testing.assert_array_equal(fixed[key], value)
    base = metrics.baseline(d)
    j = y["coulomb"][mask]
    t = d["target"][train]
    np.testing.assert_allclose(t - j, y["remainder"][mask], atol=1.0e-10, rtol=0)
    target = np.stack(
        (j - base["j72"][train], t - 0.5 * (base["s78"][train] + base["p78"][train])), axis=-1
    )
    checked(target.shape == (7245, 4, 2) and np.isfinite(target).all(), "Wrong training target")
    return d, site, train, target, proj, record


def dense(d, site, idx, fn):
    x = np.concatenate(list(features.blocks(d, site, idx, fn)))
    checked(x.shape == (len(idx), 4, k.FEATURES) and np.isfinite(x).all(), "Invalid feature matrix")
    return x
