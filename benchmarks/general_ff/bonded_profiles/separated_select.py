"""Select a common harmonic calibration rule on the original 192 development graphs."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import moment_projection as mp
from bonded_profiles import moment_trial, separated
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from bonded_profiles import representability as rep
from field_response.common import digest, read, require, save

SPEC = "e33ba4d34b6c708fcb403c94011ced663003fb8a8e6b839f71bd2bca32bfab63"
CHOICE = "88990fc8d5fa876418fb19bbd6b92b069bdb2f3fa51a20c02199dd3f0719d424"
PARENT = "c55f03b62f91f733330e59997d5fba2c684729401f206d888f1bdcf1bdf536f4"
ORDER = ("140-gaff2", "140-opls-aa", "144-gaff2", "144-opls-aa")


def rules():
    return [
        separated.Rule(*v)
        for v in product(
            separated.STRENGTH, separated.GRAPH, separated.VARIANCE, separated.STIFFNESS
        )
    ]


def arguments(doc):
    parser = moment_trial.parser(doc)
    parser.add_argument("experiment", type=Path)
    return parser


def setup(a):
    net, nets, table, alt, config, stamp = moment_trial.load(a)
    require(
        stamp == PARENT
        and tuple(k + "-" + key for k in nets for key in rep.PROFILES) == ORDER
        and digest(a.experiment / "evidence/spec.md") == SPEC
        and digest(a.experiment / "evidence/selection.md") == CHOICE,
        "Changed design or settings",
    )
    identity = dict(
        program=digest(__file__),
        solver=digest(separated.__file__),
        parent=stamp,
        tests=CHOICE,
        plan=SPEC,
        reference=digest(mp.__file__),
        source=digest(moment_trial.__file__),
    )
    return net, nets, table, alt, config, identity


def grid(problem, model, opts):
    """Stack 300 coefficient changes. Four nonbonded fits share the same 75 radial changes."""
    size = len(opts) // len(separated.STRENGTH)
    block = opts[:size]
    values = separated.radial(problem.solver, model, problem.measured, block)
    changes = []
    for strength in separated.STRENGTH:
        new = problem.compensate(strength)
        coeff = np.tile(new, (size, 1))
        coeff[:, : problem.bare.size] = problem.add_radial(new, values)
        changes.append(coeff)
    result = np.concatenate(changes)
    require(
        result.shape == (300, len(problem.standard)) and np.isfinite(result).all(),
        "Candidate count",
    )
    solver = problem.solver
    b = result[:, : problem.bare.size].reshape(len(result), -1, 2)
    ratio = b[:, :, 0] / solver.base_k
    diff = solver.seed - b[:, :, 1] / (2 * b[:, :, 0]) - solver.base_r
    require(
        np.min(ratio) >= 0.65 - 1e-12
        and np.max(ratio) <= 1.35 + 1e-12
        and np.max(abs(diff)) <= 0.025 + 1e-12,
        "Harmonic guard",
    )
    return result


def costs(problem, coeff, test, truth):
    """Only the bond columns vary within a regularization group."""
    mat, rhs = p.system(problem.target, test, problem.standard, problem.profile, truth)
    n = problem.bare.size
    grouped = coeff.reshape(len(separated.STRENGTH), -1, len(problem.standard))
    outcomes = []
    for batch in grouped:
        require(np.all(batch[:, n:] == batch[0, n:]), "Non-radial change inside group")
        residual = rhs - mat @ batch[0]
        diff = mat[:, :n] @ (batch[:, :n] - batch[0, :n]).T
        outcomes.append(np.linalg.norm(residual[:, None] - diff, axis=0))
    return np.concatenate(outcomes)


def check(g, c, problem, coeff, model, alt, settings, test, truth, scores, opts):
    v = problem.target
    profile = problem.profile
    x = problem.calibration
    deltas = {}
    for j in (0, 74, 75, 188, 299):
        selected = problem.apply(model, opts[j])
        np.testing.assert_allclose(selected, coeff[j], atol=5e-12, rtol=0)
        value = p.metrics(truth, h.evaluate(v, test, selected, profile))[-1]
        deltas["direct"] = max(deltas.get("direct", 0.0), abs(float(value - scores[j])))
    rng = np.random.default_rng(154)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    shifted = x[::-1] @ (-q) + [1.2, -3.1, 0.7]
    rotated = separated.Conversion.prepare(g, c, profile, alt, settings, shifted)
    deltas["rigid_and_order"] = float(abs(rotated.apply(model, opts[0]) - coeff[0]).max())
    # Difference to the temporary reference must contain only radial work.
    raw, force = h.evaluate(g, x, c)
    temp, ft = problem.reference
    b = h.split(g, c)[0]
    owner = g.bond.owner
    diff = np.zeros_like(force)
    en = np.zeros(len(x))
    for convention, part, sign in ((h.INTERNAL, b, 1.0), (separated.SURROGATE, problem.bare, -1.0)):
        group, values, slope, gradient = next(h.basis(g, x, convention))
        df = sign * np.einsum("mjc,jc->mj", slope, part[owner])
        en += sign * (
            np.einsum("mjc,jc->m", values, part[owner])
            + np.sum(part[owner, 1] ** 2 / (4 * part[owner, 0]))
        )
        for atom in range(2):
            np.add.at(
                diff.transpose(1, 0, 2),
                group.index[:, atom],
                (df[..., None] * gradient[:, :, atom]).transpose(1, 0, 2),
            )
    deltas["only_radial"] = max(
        float(abs(raw[:, 1:] - temp[:, 1:]).max()),
        float(abs(raw[:, 0] - temp[:, 0] - en).max()),
        float(abs(force - ft - diff).max()),
    )
    require(
        deltas["direct"] < 1e-8
        and deltas["rigid_and_order"] < 2e-7
        and deltas["only_radial"] < 1e-8,
        ("Invalid separation", deltas),
    )
    return deltas


def select(a):
    torch.set_num_threads(1)
    out = a.experiment / "records/lock.json"
    require(not out.exists(), "Selection already complete")
    net, nets, table, alt, config, proof = setup(a)
    opts = rules()
    baseline, results = [], []
    checks = {}
    for j, (g, x, model, coeffs) in enumerate(moment_trial.samples(a, "dev", nets, table, net)):
        cal, test = x[::2], x[1::2]
        means = []
        prior = []
        for tag, c in coeffs.items():
            truth = h.evaluate(g, test, c)
            for key in rep.PROFILES:
                profile = h.PROFILES[key]
                settings = p.Settings(**nets[tag][1][key])
                panel = separated.Conversion.prepare(g, c, profile, alt, settings, cal)
                coeff = grid(panel, model, opts)
                values = costs(panel, coeff, test, truth)
                v, old, _ = mp.project(g, c, profile, alt, settings, net, config, cal)
                prior.append(p.metrics(truth, h.evaluate(v, test, old, profile))[-1])
                means.append(values)
                if j < 3:
                    tests = check(
                        g, c, panel, coeff, model, alt, settings, test, truth, values, opts
                    )
                    for name, err in tests.items():
                        checks[name] = max(checks.get(name, 0.0), err)
        results.append(means)
        baseline.append(prior)
        if not (j + 1) % 16:
            print(j + 1, checks, flush=True)
    matrix = np.asarray(results)
    require(
        matrix.shape == (192, 4, 300) and np.isfinite(matrix).all(),
        "Incomplete development coverage",
    )
    old = np.asarray(baseline).mean(0)
    ctrl = read(a.root / "records/lock.json", PARENT)["trials"][-1]
    np.testing.assert_allclose(old, np.array(ctrl["means"])[:, ctrl["selected"]], atol=1e-9, rtol=0)
    means = matrix.mean(0)
    best = int(np.argmin(means.mean(0)))
    group = means.reshape(4, len(separated.STRENGTH), -1).mean(axis=0)
    summary = dict(
        source=proof,
        order=ORDER,
        graphs=len(results),
        trials=len(opts),
        chosen=best,
        grid=dict(
            strength=separated.STRENGTH,
            graph=separated.GRAPH,
            variance=separated.VARIANCE,
            stiffness=separated.STIFFNESS,
        ),
        rule=asdict(opts[best]),
        previous=old.tolist(),
        selected=means[:, best].tolist(),
        best_by_strength=group.min(1).tolist(),
        checks=checks,
    )
    print(summary, save(out, summary), flush=True)


def load(a, stamp):
    net, nets, table, alt, config, identity = setup(a)
    lock = read(a.experiment / "records/lock.json", stamp)
    require(
        lock["source"] == identity
        and lock["graphs"] == 192
        and lock["trials"] == 300
        and lock["rule"] == asdict(rules()[lock["chosen"]])
        and tuple(lock["order"]) == ORDER,
        "Unverified conversion rule",
    )
    return net, nets, table, alt, config, separated.Rule(**lock["rule"])


if __name__ == "__main__":
    select(arguments(__doc__).parse_args())
