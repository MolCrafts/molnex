"""Calibration of a projected harmonic table against a registered set of poses.

For small ensembles use the original dense reduction order. For long series
accumulate one Gram matrix across frame blocks with a common energy offset.
No fit data or pose derivatives are retained across requests.
"""

from __future__ import annotations

import numpy as np

from . import physics as h
from .validation import require

MATRIX_BUDGET = 128 << 20


def calibration_plan(g, frames, *, matrix_budget=MATRIX_BUDGET):
    """Report work blocks for any harmonic projection of this graph.

    Apply the budget separately to the two tall float64 matrices together and
    to estimated geometry scratch. Count six harmonics for both profiles.
    Input coordinates, full outputs and square normal equations cost extra.
    A block always holds at least one complete frame.
    """
    require(type(frames) is int and frames > 0, "Invalid frame count")
    require(type(matrix_budget) is int and matrix_budget > 0, "Invalid matrix budget")
    per_frame = 2 * (1 + 3 * len(g.z)) * h.width(g, h.INTERNAL) * 8
    workspace = h.workspace_bytes_per_frame(g)
    limit = max(1, matrix_budget // max(per_frame, workspace))
    blocks = (frames + limit - 1) // limit
    return dict(
        frames=frames,
        blocks=blocks,
        max_block_frames=(frames + blocks - 1) // blocks,
        dense_matrix_bytes=frames * per_frame,
        workspace_bytes_per_frame=workspace,
        matrix_budget=matrix_budget,
    )


def metrics(source, projected):
    e = h.centered(projected[0].sum(1) - source[0].sum(1))
    f = projected[1] - source[1]
    a, b = float(np.sqrt(np.mean(e**2))), float(np.sqrt(np.mean(f**2)))
    return np.array((a, b, np.sqrt(3) * b, np.hypot(a, b)))


def _normalized(energy, force):
    """Scale so the Euclidean norm gives joint RMSE, independent of frame count."""
    return np.concatenate(
        [h.centered(energy) / np.sqrt(len(energy)), force.ravel() / np.sqrt(force.size)]
    )


def _basis(poses, profile):
    """Assemble unscaled energy and Cartesian force rows in one buffer."""
    n = len(poses.x)
    cols = h.width(poses.graph, profile)
    mat = np.zeros((n + poses.x.size, cols))
    energy = mat[:n]
    h.fill_design(poses, profile, energy, mat[n:].reshape(*poses.x.shape, cols))
    return mat


def _matrix(poses, profile):
    n = len(poses.x)
    mat = _basis(poses, profile)
    energy = mat[:n]
    energy -= energy.mean(0, keepdims=True)
    energy /= np.sqrt(n)
    mat[n:] /= np.sqrt(poses.x.size)
    return mat


def _response(g, poses, profile, ref):
    pair, force = poses.nonbonded(g, profile)
    return _normalized(ref[0].sum(1) - pair.sum(1), ref[1] - force)


def system(g, x, c, profile, ref):
    require(len(c) == h.width(g, profile), "Wrong coefficient count")
    poses = h.Geometry(g, x)
    return _matrix(poses, profile), _response(g, poses, profile, ref)


def floor(g, x, c, profile, ref):
    """Relax positivity to get a lower bound with charge, LJ and symmetry fixed."""
    from scipy.linalg import lstsq

    mat, rhs = system(g, x, c, profile, ref)
    answer, _, rank, _ = lstsq(mat, rhs, cond=1e-11, lapack_driver="gelsd")
    d = mat @ answer - rhs
    e, f = np.linalg.norm(d[: len(x)]), np.linalg.norm(d[len(x) :])
    return np.array((e, f, np.sqrt(3) * f, np.hypot(e, f))), rank


def _scale(g, profile):
    # Coefficients are coupled curvature and slope corrections around the projected
    # reference geometry. Use physical units before adding the ridge term.
    b, a, t, i = g.counts
    return np.concatenate(
        (
            np.tile([40.0, 10.0], b),
            np.tile([12.0, 3.0], a),
            np.full(t * profile.orders, 0.4),
            np.full(i, 0.9),
        )
    )


def _bounded(g, c, profile, update, scale):
    b, a, _, _ = h.split(g, c, profile)
    res = h.split(g, c + np.clip(update, -2.0, 2.0) * scale, profile)
    for old, new, rad, group in ((b, res[0], 0.025, g.bond), (a, res[1], 0.06, g.angle)):
        new[:, 0] = np.clip(new[:, 0], old[:, 0] * 0.65, old[:, 0] * 1.35)
        r0, _ = h.equilibrium(group, old, False)
        r1, _ = h.equilibrium(group, new, False)
        if group is g.angle:
            rad = np.where(group.seed[:, 2] == 0, 0.0, rad)
        new[:, 1] = 2 * new[:, 0] * (group.seed[:, 0] - np.clip(r1, r0 - rad, r0 + rad))
    res[3][:] = np.clip(res[3], 0.0, None)
    return np.concatenate([part.ravel() for part in res])


class Ensemble(h.Geometry):
    """One graph and a snapshot of its calibration positions.

    Reuse across readouts only on the same graph. Group calls by target profile
    to reuse the design and Gram matrix. Changing profile evicts both matrices.
    No source coefficients, references or target pair parameters are cached.
    """

    def __init__(self, graph, positions, *, batched=False, matrix_budget=MATRIX_BUDGET):
        super().__init__(graph, np.array(positions, dtype=float, copy=True))
        self.x.flags.writeable = False
        self.plan = calibration_plan(graph, len(self.x), matrix_budget=matrix_budget)
        self.blocked = self.plan["blocks"] > 1
        self.batched = batched
        self._design = None

    @classmethod
    def for_graph(cls, g, calibration):
        if isinstance(calibration, cls):
            require(calibration.graph is g, "Unrelated calibration graph")
            return calibration
        return cls(g, calibration)

    def chunks(self):
        """Drop per-block coordinate derivatives before loading the next block."""
        n = len(self.x)
        count = self.plan["blocks"]
        for i in range(count):
            rows = slice(n * i // count, n * (i + 1) // count)
            yield rows, h.Geometry(self.graph, self.x[rows])

    def evaluate(self, g, coeff, profile):
        if not self.blocked:
            return super().evaluate(g, coeff, profile)
        energy, force = np.empty((len(self.x), 6)), np.empty_like(self.x)
        for rows, block in self.chunks():
            energy[rows], force[rows] = block.evaluate(g, coeff, profile)
        return energy, force

    def radial_difference(self, morse, harmonic):
        if not self.blocked:
            return super().radial_difference(morse, harmonic)
        energy, force = np.empty(len(self.x)), np.empty_like(self.x)
        for rows, block in self.chunks():
            energy[rows], force[rows] = block.radial_difference(morse, harmonic)
        return energy, force

    def design(self, profile):
        if self._design is None or self._design.profile != profile:
            self._design = None
            self._design = _Design(self, profile, self.batched)
        return self._design


def _local_gram(matrix, frames, graph, profile):
    """Add Cartesian row blocks only where the two coefficients share an atom.

    Energy rows are dense. A force row for atom i can only depend on paths
    touching i, including every path tied to a coefficient by symmetry.
    """
    cols = matrix.shape[1]
    touched = np.zeros((len(graph.z), cols), dtype=bool)
    start = 0
    groups = graph.bond, graph.angle, graph.proper, graph.improper
    for group, n in zip(groups, (2, 2, profile.orders, 1), strict=True):
        ix = start + n * group.owner[:, None, None] + np.arange(n)
        touched[group.index[:, :, None], ix] = True
        start += n * group.count
    normal = matrix[:frames].T @ matrix[:frames]
    blocks = matrix[frames:].reshape(frames, len(graph.z), 3, cols).transpose(1, 0, 2, 3)
    for mask, block in zip(touched, blocks, strict=True):
        ids = np.flatnonzero(mask)
        if len(ids):
            local = block[:, :, ids].reshape(-1, len(ids))
            normal[np.ix_(ids, ids)] += local.T @ local
    return normal


class _Design:
    """Quantities independent of the source readout and regularization strength."""

    def __init__(self, poses, profile, batched=False):
        self.graph = poses.graph
        self.profile = profile
        self.frames = len(poses.x)
        self.mat = (
            None if isinstance(poses, Ensemble) and poses.blocked else _matrix(poses, profile)
        )
        self.scale = _scale(self.graph, profile)
        self.batched = batched
        self._gram = None

    def gram(self, matrix, frames):
        if self.batched and matrix.shape[1] >= 192 and matrix.shape[0] >= 1024:
            return _local_gram(matrix, frames, self.graph, self.profile)
        return matrix.T @ matrix

    def blocked_equations(self, poses, target, ref, c):
        """Merge centered energy covariances and independent Cartesian rows.

        Centering every block independently would fit one arbitrary offset per
        block. The mean-difference term restores the single global offset of
        the dense problem, including its contribution to the right-hand side.
        """
        scale = self.scale
        projected = np.zeros_like(scale)
        mean_row = np.zeros_like(scale)
        mean_value = 0.0
        normal = self._gram
        compute_gram = normal is None
        if normal is None:
            normal = np.zeros((len(c), len(c)))
        norm_e, norm_f = np.sqrt(self.frames), np.sqrt(poses.x.size)
        for rows, block in poses.chunks():
            n = len(block.x)
            matrix = _basis(block, self.profile)
            pair, force = block.nonbonded(target, self.profile)
            values = ref[0][rows].sum(1) - pair.sum(1)
            energy = matrix[:n]
            row, value = energy.mean(0), values.mean()
            fraction = n / rows.stop
            dr, dv = row - mean_row, value - mean_value
            if rows.start:
                weight = np.sqrt(rows.start * fraction) / norm_e
                offset = weight * dr
                scaled = offset * scale
                projected += scaled * (weight * dv - offset @ c)
                if compute_gram:
                    normal += np.outer(scaled, scaled)
            mean_row += fraction * dr
            mean_value += fraction * dv

            energy -= row
            energy /= norm_e
            matrix[n:] /= norm_f
            residual = np.concatenate(
                ((values - value) / norm_e, (ref[1][rows] - force).ravel() / norm_f)
            )
            residual -= matrix @ c
            # This block will never be used unscaled again.
            matrix *= scale
            projected += matrix.T @ residual
            if compute_gram:
                normal += self.gram(matrix, n)
            del energy, matrix
        self._gram = normal
        return normal.copy(order="F"), projected

    def equations(self, residual):
        # Keep the original product order on the default path. Materializing
        # the scaled matrix only during this reduction bounds resident memory.
        correction = self.mat * self.scale
        if self._gram is None:
            self._gram = self.gram(correction, self.frames)
        projected = correction.T @ residual
        # Drop the tall matrix before copying the square one. Give LAPACK
        # a disposable column-major buffer so the shared Gram stays unchanged.
        del correction
        return self._gram.copy(order="F"), projected


class Calibration:
    """Least-squares system local to one registered ensemble.

    Dense systems report diagnostics directly from their residuals. Blocked
    systems discard each rectangular matrix and rescore the final coefficients
    in small groups of poses. Further solves can reuse the same Gram matrix.
    """

    def __init__(self, target, profile, poses, ref):
        require(len(poses.x) >= 2 and profile in (h.GAFF2, h.OPLS), "Insufficient calibration")
        self.g = target
        self.profile = profile
        self.frames = len(poses.x)
        self.design = (
            poses.design(profile) if isinstance(poses, Ensemble) else _Design(poses, profile)
        )
        self.mat = self.design.mat
        if self.mat is None:
            self.poses, self.ref = poses, ref
        else:
            self.rhs = _response(target, poses, profile, ref)

    def refine(self, c, strength=0.012):
        from scipy.linalg import solve

        require(np.isfinite(strength) and strength > 0, "Invalid regularization")
        scale = self.design.scale
        if self.mat is None:
            normal, projected = self.design.blocked_equations(self.poses, self.g, self.ref, c)
        else:
            residual = self.rhs - self.mat @ c
            normal, projected = self.design.equations(residual)
        normal.flat[:: len(normal) + 1] += strength
        update = solve(normal, projected, assume_a="pos", overwrite_a=True)
        candidate = _bounded(self.g, c, self.profile, update, scale)
        if self.mat is None:
            # Apply the same one-dimensional line search in the Gram metric.
            step = (candidate - c) / scale
            numerator = projected @ step
            denominator = step @ self.design._gram @ step
        else:
            change = self.mat @ (candidate - c)
            numerator, denominator = change @ residual, change @ change
        fraction = np.clip(numerator / max(1e-14, denominator), 0.0, 1.0)
        return c + fraction * (candidate - c)

    def metrics(self, coeff, *, source_shift=None):
        if self.mat is None:
            result = self.poses.evaluate(self.g, coeff, self.profile)
            if source_shift is not None:
                # Subtract the radial source change before energy centering.
                result[0][:, 0] -= source_shift[0]
                result[1][...] -= source_shift[1]
            return metrics(self.ref, result)
        d = self.mat @ coeff - self.rhs
        if source_shift is not None:
            # The separated fit uses a harmonic surrogate. Score it against
            # the actual Morse source, never against that training surrogate.
            d -= _normalized(*source_shift)
        a, b = np.linalg.norm(d[: self.frames]), np.linalg.norm(d[self.frames :])
        return np.array((a, b, np.sqrt(3) * b, np.hypot(a, b)))


def refine(g, x, c, profile, ref, *, strength=0.012):
    """Regularized fitting with a reference computed by the caller."""
    return Calibration(g, profile, Ensemble.for_graph(g, x), ref).refine(c, strength)
