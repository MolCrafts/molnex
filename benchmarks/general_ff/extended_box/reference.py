"""Explicit Ewald validation of stored configurations, including distant intragroup terms."""

from __future__ import annotations

import numpy as np
import torch

import chemistry
from native_rank import reference as moments
from native_rank.validation import peak
from native_tables import oracle
from nonbonded.identity import explicit
from nonbonded.induction import ELECTRIC
from polar_box.reference import modes
from rank_box import ewald, reference


def topology(tables):
    blocks = []
    for row in tables.values():
        m = explicit(row["smiles"])
        index = chemistry.map_order(m)
        counts = chemistry.distance_matrix(m)[index][:, index]
        if counts.shape != (len(row["z"]), len(row["z"])) or np.max(counts) > len(counts):
            raise ValueError("Invalid paths in rigid template")
        blocks.append(torch.from_numpy(counts))
    return torch.block_diag(*blocks)


def radial(tables, depth):
    rows = [(a, j) for a in tables.values() for j in range(len(a["q"]))]
    i, j = torch.triu(depth >= 4, diagonal=1).nonzero(as_tuple=True)

    def fields(l, r):
        a, u = rows[l]
        b, v = rows[r]
        active = dict(zip(a["blocks"], a["abcd"][u], strict=True))
        return (a["q"][u], a["core"][u], a["grid"][u], *active[b["category"][v]])

    def pack(l, r):
        return torch.tensor(
            [fields(a, b) for a, b in zip(l.tolist(), r.tolist(), strict=True)],
            dtype=torch.double,
        ).reshape(-1, 7)

    return (i, j, pack(i, j), pack(j, i))


def electrostatic(x, q, m, t, box, alpha, inside, far, split, k, c):
    base, polar, solution = ewald.energy(x, q, m, t, box, alpha, inside, split, k, c)
    r = x[:, None] - x[None, :]
    r = r - box * torch.round(r / box)
    # The unwrapped diameter was checked. Only the primary image contributes here.
    d = (ewald.dot(r, r) + torch.eye(len(x), dtype=x.dtype, device=x.device)).sqrt()
    _, bare = ewald.radial(d, split)
    permanent = ELECTRIC * ewald.direct(r, q, m, t, [far * v for v in bare])
    work = None
    shift = torch.zeros_like(polar)
    if solution is not None:
        matrix, rhs, induced = solution
        source, _ = ewald.real_response(
            r, d, q, m, t, alpha, far, torch.zeros_like(inside), bare, bare
        )
        # The molecular direct field omits all on-body partners. The work field includes
        # the Thole-damped sources whose graph distance exceeds four.
        rhs_work = rhs + source.flatten()
        second = torch.linalg.solve(matrix, rhs_work)
        work = matrix, rhs_work, second
        shift = -0.5 * ELECTRIC * (source.flatten() @ induced)
    return torch.stack((base + permanent, polar + shift)), permanent, shift, solution, work


def values(params, xyz, *, original=False, split=0.36, grad=True, check_graph=False):
    tables = reference.expand(params)
    box = params["box_A"]
    args, contacts = oracle.inputs(params["templates"], params["instances"], box, xyz[None])
    x = torch.tensor(xyz, dtype=torch.double, requires_grad=grad)
    q = x.new_tensor([v for row in tables.values() for v in row["q"]])
    mol = x.new_tensor([k for k, row in tables.items() for _ in row["z"]])
    if len(mol) != len(x) or abs(q.sum().item()) > 1e-9:
        raise ValueError("Atom count or charge mismatch")
    inside = (mol[:, None] == mol[None, :]).double()
    depth = topology(tables)
    far = (depth > 4).double()
    if torch.any(far > inside):
        raise ValueError("Inconsistent topology")
    a = None
    if params["polarization"]:
        a = x.new_tensor([p for row in tables.values() for p in row["alpha"]])
    m, t = moments.moments(tables, x[None], original=original)
    inputs = (x, q, m[0], t[0], box, a, inside, far, split, *modes(box, split))
    el, permanent, shift, sol, work = electrostatic(*inputs)
    terms = radial(tables, depth)
    pair = oracle.short(x[None], *args[1:], electric=ELECTRIC)[0]
    self_pair = oracle.short(x[None], box, *terms, electric=ELECTRIC)[0]
    energy = torch.cat((el, (pair + self_pair).view(1)))
    checks = dict(
        permanent=permanent.item(),
        radial=self_pair.item(),
        nonlocal_work=shift.item(),
        direct=reference.check_matrix(sol),
        work=reference.check_matrix(work),
        permanent_pairs=int(far.sum().item()) // 2,
        radial_pairs=len(terms[0]),
        contact=contacts,
    )
    if sol is not None:
        by_work = -0.5 * ELECTRIC * (sol[1] @ work[2])
        torch.testing.assert_close(by_work, el[1], rtol=0.0, atol=1e-10)
    if check_graph:
        info = torch._dynamo.explain(electrostatic)(*inputs)
        if info.graph_count != 1 or info.graph_break_count:
            raise ValueError("Unexpected split of static electrostatic graph")
        compiled = torch.compile(electrostatic, backend="eager", fullgraph=True)(*inputs)[0]
        torch.testing.assert_close(compiled, el, rtol=0.0, atol=1e-10)
        delta = torch.autograd.grad((compiled - el).sum(), x, retain_graph=True)[0]
        torch.testing.assert_close(delta, torch.zeros_like(delta), rtol=0.0, atol=1e-9)
        checks["compiled"] = [info.graph_count, info.graph_break_count]
    force = -torch.autograd.grad(energy.sum(), x)[0].numpy() if grad else None
    if not torch.isfinite(energy).all() or (grad and not np.isfinite(force).all()):
        raise ValueError("Nonfinite reference")
    return energy.detach().numpy(), force, checks


def derivative(params, x, energy, force):
    u, f, _ = values(params, x, split=0.415)
    axis = np.sin(np.arange(x.size, dtype=float) + 1).reshape(x.shape)
    axis /= np.linalg.norm(axis)
    h = 0.0002
    a, b, c, d = [values(params, x + w * h * axis, grad=False)[0].sum() for w in (-2, -1, 1, 2)]
    return dict(
        split_energy=peak(u - energy),
        split_force=peak(f - force),
        difference=peak((axis * force).sum() + (a - 8 * b + 8 * c - d) / (12 * h)),
    )
