"""Fit bounded atom-type parameters to neutral, frozen-charge gas dimer energies."""

from __future__ import annotations

import argparse
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from bonded_profiles import pairs, vdw
from field_response.common import digest, read, require, save

DOMAIN = "3b921d9185063e580fdc516a03fe290b6f35f9fd5483ac89ffe32adc31dc7c3a"
# Absolute log scale limits. Keep the two H-bond donor radii small.
LIMIT = np.array([0.095, 0.85])
GRID = ((0.25, 0.003), (0.75, 0.003), (0.75, 0.020), (3.0, 0.003), (0.25, 0.020))
N = len(vdw.NAMES)
I, J = pairs.I, pairs.J
L = len(I)


def parameters(x):
    return vdw.INITIAL * np.exp(LIMIT * x.reshape(N, 2))


def coefficients(x, rule="arithmetic"):
    size, well = parameters(x).T
    sigma = vdw.mix(size[I], size[J], rule)
    eps = (well[I] * well[J] / (vdw.INITIAL[I, 1] * vdw.INITIAL[J, 1])) ** 0.5
    sr6 = (sigma / pairs.REF) ** 6
    coeff = np.r_[eps * sr6**2, eps * sr6]

    def backward(d):
        hi, lo = (coeff * d).reshape(2, L)
        power = 12 * hi + 6 * lo
        alpha = size[I] / (size[I] + size[J]) if rule == "arithmetic" else 0.5
        radius = np.bincount(I, power * alpha, minlength=N) + np.bincount(
            J, power * (1 - alpha), minlength=N
        )
        energy = 0.5 * (hi + lo)
        depth = np.bincount(I, energy, minlength=N) + np.bincount(J, energy, minlength=N)
        return (np.stack([radius, depth], axis=1) * LIMIT).ravel()

    return coeff, backward


def raw_energy(x, controls, rule="arithmetic"):
    val = parameters(x)
    out = []
    for _, coords, a, b in controls:
        n = len(a["q"])
        s, t = val[a["types"]], val[b["types"]]
        d = np.linalg.norm(coords[:, :n, None] - coords[:, None, n:], axis=-1)
        sigma = vdw.mix(s[None, :, None, 0], t[None, None, :, 0], rule)
        eps = np.sqrt(s[None, :, None, 1] * t[None, None, :, 1])
        term = (sigma / d) ** 6
        q = vdw.COULOMB * np.outer(a["q"], b["q"])
        out.extend((q / d + 4 * eps * term * (term - 1)).sum((1, 2)))
    return np.array(out)


def objective(A, y, weight, reg, width, reverse=None):
    """Log parameters, pseudo-Huber data error and independent quadratic shrinkage."""
    if reverse is None:
        reverse = A.T

    def joint(x):
        coeff, backward = coefficients(x)
        residual = A @ coeff - y
        length = np.hypot(residual, width)
        loss = width * np.dot(weight, length - width) + 0.5 * np.dot(x, reg * x)
        grad = backward(reverse @ (weight * residual * width / length)) + reg * x
        return loss, grad

    return joint


def bounds(frequencies):
    return [(-1.0, 1.0) if n >= 12 else (0.0, 0.0) for n in np.repeat(frequencies, 2)]


def solve(fun, x, bnd, steps=250):
    res = minimize(
        fun,
        x,
        jac=True,
        bounds=bnd,
        method="L-BFGS-B",
        options=dict(maxiter=steps, maxls=50, maxcor=18, gtol=1e-9, ftol=3e-13),
    )
    require(
        np.isfinite(res.fun) and np.isfinite(res.jac).all() and np.isfinite(res.x).all(),
        "Non-finite fit",
    )
    return res


class Problem:
    def __init__(self, raw):
        self.A, self.v, self.ptr, self.rows, self.controls = raw
        self.y = self.v[:, 1] - self.v[:, 0]
        self.weight = np.repeat(1.0 / np.diff(self.ptr), np.diff(self.ptr)) / len(self.rows)
        require(len(set(r["pair"] for r in self.rows)) == len(self.rows), "Expected unique pairs")

    def score(self, x, rule="arithmetic"):
        return self.A @ coefficients(x, rule)[0] - self.y

    def losses(self, e):
        return np.stack(
            [
                np.add.reduceat(abs(e), self.ptr[:-1]) / np.diff(self.ptr),
                np.sqrt(np.add.reduceat(e * e, self.ptr[:-1]) / np.diff(self.ptr)),
            ],
            axis=1,
        )


def summary(e):
    return dict(
        n=len(e),
        mae=float(np.mean(abs(e))),
        rmse=float(np.sqrt(np.mean(e**2))),
        bias=float(np.mean(e)),
        p95=float(np.quantile(abs(e), 0.95)),
        max=float(np.max(abs(e))),
    )


def evaluate(problem, x, rule="arithmetic"):
    r = problem.score(x, rule)
    t = problem.losses(r)
    novel = np.array([q["novel"] for q in problem.rows])
    out = dict(
        whole=summary(r),
        groups=len(t),
        pair_mae=float(t[:, 0].mean()),
        pair_rmse=float(t[:, 1].mean()),
        p95_rmse=float(np.quantile(t[:, 1], 0.95)),
        worst=problem.rows[int(t[:, 1].argmax())]["pair"],
    )
    if novel.any():
        out["novel"] = dict(groups=int(novel.sum()), means=t[novel].mean(0).tolist())
    return out


def parity(p, indices, x, controls, rule):
    a = p.A[indices]
    e = a @ coefficients(x, rule)[0] + p.v[indices, 0]
    direct = raw_energy(x, controls, rule)
    np.testing.assert_allclose(e, direct, atol=2e-10, rtol=1e-11)
    return float(abs(e - direct).max())


def inspect(p, support):
    rng = np.random.default_rng(141)
    x = rng.uniform(-0.25, 0.25, 2 * N)
    h = 2e-5
    zero = np.zeros_like(x)
    flags = np.repeat(support >= 12, 2)
    records = {}
    # Independent dense contact evaluator and central parameter derivative.
    idx = np.concatenate([p.ptr[i] + np.arange(len(c)) for i, c, _, _ in p.controls])
    err = {rule: parity(p, idx, x, p.controls, rule) for rule in ("arithmetic", "geometric")}
    w = np.ones(len(idx)) / len(idx)
    y = p.y[idx]
    fun = objective(p.A[idx], y, w, zero, 0.75)

    def reference(z):
        d = raw_energy(z, p.controls) - p.v[idx, 1]
        return 0.75 * np.dot(w, np.hypot(d, 0.75) - 0.75)

    s, g = fun(x)
    fd = np.array([(reference(x + d) - reference(x - d)) / (2 * h) for d in np.eye(len(x)) * h])
    np.testing.assert_allclose(reference(x), s, atol=1e-10, rtol=0)
    np.testing.assert_allclose(fd, g, atol=2e-8, rtol=2e-6)
    x2 = np.clip(x - 0.25 * g, -1, 1)
    np.testing.assert_allclose(x2, np.clip(x - 0.25 * fd, -1, 1), atol=5e-9, rtol=1e-6)
    records["controls"] = dict(
        frames=len(idx),
        rules=err,
        loss=s,
        gradient_max_error=float(abs(fd - g).max()),
        gradient_norm=float(np.linalg.norm(g)),
        step=fun(x2)[0],
    )
    require(fun(x2)[0] < s, "No descent")
    # One synthetic length and depth probe at four separations for each active species.
    use = np.flatnonzero(support >= 12)
    a = np.zeros((4 * len(use), 2 * L))
    for k, i in enumerate(use):
        j = pairs.LOOKUP[i, i]
        t = np.array([0.98, 1.07, 1.15, 1.3]) ** -6
        a[4 * k : 4 * k + 4, j] = 4 * t**2
        a[4 * k : 4 * k + 4, j + L] = -4 * t
    truth = np.sin(np.arange(len(x)) + 0.5) * 0.15 * flags
    virtual = a @ coefficients(truth)[0]
    toy = objective(a, virtual, np.ones(len(a)) / len(a), zero, 1.0)
    opt = solve(toy, zero, bounds(support))
    require(opt.success and abs(opt.x - truth).max() < 1e-4, "Synthetic scales")
    records["synthetic"] = dict(
        rows=len(a),
        parameters=int(flags.sum()),
        start=toy(zero)[0],
        final=opt.fun,
        worst=float(abs(opt.x - truth).max()),
    )
    speed = {}
    for span in (256, 2048, 16384, len(p.y)):
        m = p.A[:span]
        measurements = {}
        for mode, b in (("direct", m.T), ("transposed", m.T.tocsr())):
            probe = objective(m, p.y[:span], p.weight[:span], zero, 0.75, b)
            u, v = probe(x)
            if mode == "direct":
                expected = u, v
            else:
                np.testing.assert_allclose(expected[1], v, rtol=1e-9, atol=1e-10)
            t0 = perf_counter()
            for _ in range(5):
                probe(x)
            measurements[mode] = 1000 * (perf_counter() - t0) / 5
        speed[str(span)] = measurements
    records["ms"] = speed
    # Bounded real pilot. Test serialized continuation and fail closed on corruption.
    objective_small = objective(p.A[:1024], p.y[:1024], p.weight[:1024], zero, 0.75)
    first = solve(objective_small, zero, bounds(support), steps=4)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "point.json"
        sig = save(checkpoint, dict(theta=first.x.tolist()))
        v = np.array(read(checkpoint, sig)["theta"])
        replay = solve(objective_small, v, bounds(support), steps=5)
        exact = solve(objective_small, first.x, bounds(support), steps=5)
        np.testing.assert_array_equal(exact.x, replay.x)
        checkpoint.write_text("{}")
        try:
            read(checkpoint, sig)
        except ValueError:
            pass
        else:
            raise ValueError("Damaged checkpoint accepted")
    require(replay.fun < first.fun < objective_small(zero)[0], "No pilot movement")
    records["pilot"] = dict(
        initial=objective_small(zero)[0],
        stopped=first.fun,
        restarted=replay.fun,
        validation=summary(p.score(replay.x)[1024:2048]),
        corruption_rejected=True,
    )
    return records


def decision(metrics):
    return np.mean([metrics["pair_mae"], metrics["pair_rmse"]])


def run(root, data):
    support = np.array(
        [read(root / "records/domain.json", DOMAIN)["stats"]["support"][k] for k in vdw.NAMES]
    )
    p, d = (Problem(pairs.dataset(root, data, DOMAIN, split)) for split in ("fit", "dev"))
    require(not {r["pair"] for r in p.rows}.intersection(r["pair"] for r in d.rows), "Overlap")
    setup = dict(
        domain=DOMAIN,
        program=digest(__file__),
        features=digest(pairs.__file__),
        grid=GRID,
        bounds=LIMIT.tolist(),
        machine=platform.machine(),
        cpu=platform.processor(),
        entries=p.A.nnz,
        frames=len(p.y),
        numpy=np.__version__,
    )
    proof = inspect(p, support)
    print("checks", proof, flush=True)
    out = root / "records"
    receipt = save(out / "verified.json", dict(config=setup, checks=proof))
    reverse = p.A.T
    if proof["ms"][str(len(p.y))]["transposed"] < proof["ms"][str(len(p.y))]["direct"]:
        reverse = p.A.T.tocsr()
    zero = np.zeros(2 * N)
    base = evaluate(d, zero)
    rows = [dict(fit=evaluate(p, zero), dev=base, method="prior")]
    best = zero
    chosen = 0
    print("prior", base, flush=True)
    for width, lam in GRID:
        reg = lam * np.repeat(np.maximum(1.0, np.sqrt(110 / np.maximum(1, support))), 2) / N
        f = objective(p.A, p.y, p.weight, reg, width, reverse)
        result = solve(f, zero, bounds(support), steps=600)
        row = dict(
            method="fit",
            width=width,
            penalty=lam,
            steps=result.nit,
            status=result.message,
            accepted=result.success,
            initial=f(zero)[0],
            value=result.fun,
            fit=evaluate(p, result.x),
            dev=evaluate(d, result.x),
        )
        rows.append(row)
        print(width, lam, result.message, result.nit, row["dev"], flush=True)
        if (
            result.success
            and row["dev"]["whole"]["max"] <= base["whole"]["max"] * 1.1
            and decision(row["dev"]) < decision(rows[chosen]["dev"])
        ):
            best = result.x
            chosen = len(rows) - 1
    value = parameters(best)
    params = dict(zip(vdw.NAMES, value.tolist(), strict=True))
    np.testing.assert_array_equal(value, vdw.decode(params))
    model = save(
        out / "table.json",
        dict(
            domain=DOMAIN,
            types=digest(vdw.__file__),
            parameters=params,
            support=dict(zip(vdw.NAMES, support.tolist(), strict=True)),
            rule="arithmetic",
            energy="kcal/mol",
            sigma="angstrom",
            electrostatic=vdw.COULOMB,
        ),
    )
    print(
        "lock",
        chosen,
        save(
            out / "lock.json",
            dict(
                model=model,
                preflight=receipt,
                domain=DOMAIN,
                candidates=rows,
                program=digest(__file__),
                selected=chosen,
                replicates=4096,
                seed=141,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    run(**vars(p.parse_args()))
