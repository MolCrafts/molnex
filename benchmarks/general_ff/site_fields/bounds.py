"""Sharp empirical bounds for reciprocal linear response to fixed three-site fields."""

from __future__ import annotations

import numpy as np

from field_response.common import require


def mirrors():
    """O, H+, H- Cartesian polar vectors. Molecular plane xz, bisector z."""
    exchange = np.eye(3)[[0, 2, 1]]
    x = np.kron(exchange, np.diag([-1.0, 1.0, 1.0]))
    y = np.kron(np.eye(3), np.diag([1.0, -1.0, 1.0]))
    return np.stack((np.eye(9), x, y, x @ y))


def average(v, group):
    return np.mean(group @ v @ group.transpose(0, 2, 1), axis=0)


def sym_basis(group):
    rows = []
    n = group.shape[1]
    eye = np.eye(n)
    for j in range(n):
        for i in range(j + 1):
            v = np.outer(eye[i], eye[j])
            rows.append(average(v + v.T, group).ravel())
    _, s, vh = np.linalg.svd(np.stack(rows), full_matrices=False)
    return vh[s > 1e-10].reshape(-1, n, n)


def norm_blocks(fields, targets):
    require(len(fields) == len(targets) > 0, "Missing field or reference")
    scales = []
    for f, k in zip(fields, targets, strict=True):
        require(
            f.shape[0] == 9
            and k.shape == (f.shape[1],) * 2
            and np.isfinite(f).all()
            and np.isfinite(k).all()
            and np.linalg.norm(k) > 0,
            "Invalid input to fixed-field fit",
        )
        np.testing.assert_allclose(k, k.T, atol=1e-11, rtol=0)
        scales.append(np.sqrt(len(targets)) * np.linalg.norm(k))
    return tuple(f / np.sqrt(s) for f, s in zip(fields, scales, strict=True)), tuple(
        k / s for k, s in zip(targets, scales, strict=True)
    )


def report(b, fields, targets):
    out = []
    for f, k in zip(fields, targets, strict=True):
        v = f.T @ b @ f
        e = v - k
        diag = np.diag(np.diag(e))
        kd = np.diag(np.diag(k))
        full = np.linalg.norm(k)

        def sub(arr, base):
            return float(np.linalg.norm(arr) / np.linalg.norm(base)) if np.any(base) else None

        out.append(
            dict(
                relative=float(np.linalg.norm(e) / full),
                diagonal=sub(diag, kd),
                off_diagonal=sub(e - diag, k - kd),
                diagonal_sq=float(np.sum(diag**2) / full**2),
                cross_sq=float(np.sum((e - diag) ** 2) / full**2),
            )
        )
    return dict(
        rms=float(np.sqrt(np.mean([x["relative"] ** 2 for x in out]))),
        blocks=out,
        eigenvalues=np.linalg.eigvalsh(b).tolist(),
        operator=b.tolist(),
    )


def positive(v):
    d, u = np.linalg.eigh((v + v.T) * 0.5)
    return (u * np.maximum(d, 0.0)) @ u.T


class Design:
    """Whiten by congruence within the chosen symmetry. All matrix variables in Å³."""

    def __init__(self, fields, targets, symmetric=True):
        self.group = mirrors() if symmetric else np.eye(9)[None]
        self.fields, self.targets = fields, targets
        f, k = norm_blocks(fields, targets)
        self.y = np.concatenate([b.ravel() for b in k])
        self.identity = np.concatenate([np.eye(b.shape[0]).ravel() for b in k])
        self.axes = sym_basis(self.group)
        # The identity in data space maps to the invariant field covariance.
        t = average(sum(x @ x.T for x in f), self.group)
        lam, u = np.linalg.eigh(t)
        require(lam.min() > 1e-12 * lam.max() and lam.max() > 0, "Insufficient shared field span")
        self.transform = (u / np.sqrt(lam)) @ u.T
        scaled = [self.transform @ x for x in f]
        self.a = np.column_stack(
            [np.concatenate([(x.T @ b @ x).ravel() for x in scaled]) for b in self.axes]
        )
        self.raw = self.axes.reshape(len(self.axes), -1)
        self.gram = self.a.T @ self.a
        self.c = self.a.T @ self.y
        self.dual_step = self.adjoint(self.identity)
        np.testing.assert_allclose(self.dual_step, np.eye(9), rtol=0, atol=1e-10)

    def matrix(self, x):
        return (x @ self.raw).reshape(9, 9)

    def vector(self, b):
        return self.raw @ b.ravel()

    def adjoint(self, r):
        return self.matrix(self.a.T @ r)

    def describe(self, x):
        b = self.transform @ self.matrix(x) @ self.transform.T
        violation = max(float(np.max(abs(b - u @ b @ u.T))) for u in self.group)
        require(violation < 1e-9 * max(np.linalg.norm(b), 1.0), "Broken water exchange")
        result = report(b, self.fields, self.targets)
        err = self.a @ x - self.y
        np.testing.assert_allclose(result["rms"], np.linalg.norm(err), atol=1e-10, rtol=1e-10)
        return dict(result, symmetry_error=violation)

    def unrestricted(self):
        x, _, rank, s = np.linalg.lstsq(self.a, self.y, rcond=1e-12)
        derivative = np.linalg.norm(self.gram @ x - self.c)
        require(derivative < 1e-10, "Unconverged linear fit")
        return dict(
            self.describe(x),
            rank=int(rank),
            dimension=len(s),
            gradient=float(derivative),
            spectrum=s.tolist(),
        )

    def certificate(self, x):
        # Primal 0.5 ||Ax-y||², dual -0.5 ||r||²-<r,y>, A*r positive.
        r = self.a @ x - self.y
        shift = (
            max(0.0, 1e-13 - np.linalg.eigvalsh(self.adjoint(r)).min())
            / np.linalg.eigvalsh(self.dual_step).min()
        )
        witness = r + shift * self.identity
        if np.linalg.norm(witness):
            witness = witness * max(0.0, -witness @ self.y / (witness @ witness))
        minimum = np.linalg.eigvalsh(self.adjoint(witness)).min()
        lower = -float(witness @ witness) - 2 * float(witness @ self.y)
        rms = float(np.linalg.norm(r))
        require(minimum >= -1e-12 and lower <= rms**2 + 1e-11, "Infeasible response bound")
        bound = float(np.sqrt(max(lower, 0.0)))
        return dict(
            upper=rms, lower=bound, gap=rms - bound, heigen=float(minimum), dual=witness.tolist()
        )

    def constrained(self, tol=1e-8, maxiter=60000):
        require(maxiter > 0 and tol > 0, "Nonpositive tolerance or iteration count")
        lipschitz = float(np.linalg.eigvalsh(self.gram).max())

        def step(z):
            grad = self.gram @ z - self.c
            return self.vector(positive(self.matrix(z - grad / lipschitz)))

        x = np.zeros(len(self.axes))
        z = x
        q = 1.0
        for i in range(1, maxiter + 1):
            new = step(z)
            beta = 0.5 * (1 + np.sqrt(1 + 4 * q * q))
            # Restart on overshoot of the projected gradient.
            if (z - new) @ (new - x) > 0:
                z = new
                q = 1.0
            else:
                z = new + ((q - 1) / beta) * (new - x)
                q = beta
            x = new
            if i % 20 == 0 or i == maxiter:
                cert = self.certificate(x)
                if cert["gap"] < tol:
                    result = self.describe(x)
                    stat = float(lipschitz * np.linalg.norm(x - step(x)))
                    require(
                        min(result["eigenvalues"]) > -1e-9 and stat < 1e-6,
                        "Infeasible polarizability",
                    )
                    return dict(result, certificate=cert, stationarity=stat, iterations=i)
        raise ValueError(("Uncertified semidefinite optimum", maxiter, cert["gap"]))
