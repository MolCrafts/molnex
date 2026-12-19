"""Optional native nonperiodic electrostatic component tests with physical charges."""

from __future__ import annotations

import native_moments as bent
import native_spherical as spherical
import response_native as response
import torch

from axes import BISECT, ZX
from medium.batch import infer
from predict import axes_for


def selection(spec):
    profile = spec["profile"]
    if profile == bent.PROFILE:
        rank, _, names = bent.validate(spec)
        elements = sorted({1, *(bent.SPECIES[k][1] for k in names)})
        return elements, ("point", "dipole", "quadrupole")[rank]
    if profile == response.PROFILE:
        on, templates = response.check_request(spec)
        task = "response" if on else "point"
    elif profile == spherical.PROFILE:
        on, templates = spherical.validate(spec)
        task = "cloud" if on else "point"
    else:
        raise ValueError("Invalid Medium cluster profile")
    return sorted({z for s in templates.values() for z in response.parse(s)[1]}), task


def moments(g, raw, rank):
    charge = raw["charge"]
    if (
        not torch.isfinite(charge).all()
        or abs(float(charge.sum())) > 1e-10
        or abs(float(charge[1] - charge[2])) > 1e-12
    ):
        raise ValueError("Unexpected XH2 charge or symmetry")
    values = charge.new_zeros(3, 5)
    if rank:
        axes = axes_for(g)
        if axes[:, 0].tolist() != [BISECT, ZX, ZX] or axes[1:, 1:3].tolist() != [[0, 2], [0, 1]]:
            raise ValueError("Unsupported XH2 frame")
        width = 2 if rank == 1 else 5
        c = raw["coefficients"]
        if c.shape != (3, width) or not torch.isfinite(c).all():
            raise ValueError("Incorrect molecular coefficients")
        values[:, :width] = c
        # The central site has no signed transverse direction.
        values[0, 0] = values[0, 4] = 0
        torch.testing.assert_close(values[1], values[2], rtol=0, atol=1e-12)
    return dict(q_e=charge.tolist(), coefficients=values.tolist())


def outputs(model, graphs):
    batches = 0
    rows = []
    for _, tables in infer(model, graphs):
        rows.extend(t["physical"] for t in tables)
        batches += 1
    if len(rows) != len(graphs):
        raise ValueError("Missing cluster rows")
    return rows, batches


@torch.inference_mode()
def export(spec, adapter, summary, output, weights):
    form = spec["profile"]
    source = summary["source"]
    if form == bent.PROFILE:
        rank, _, names = bent.validate(spec)
        graphs = [bent.molecule(k) for k in names]
        values, n = outputs(adapter.model, graphs)
        tables = {k: moments(g, row, rank) for k, g, row in zip(names, graphs, values, strict=True)}
        result = bent.emit(spec, tables, output, network=source)
    elif form == response.PROFILE:
        on, templates = response.check_request(spec)
        head = response.reader(weights.parent / "response.pt") if on else None
        parsed = [response.parse(s) for s in templates.values()]
        values, n = outputs(adapter.model, [v[2] for v in parsed])
        tables = {
            name: response.parameter_rows(m, s, v["charge"], v.get("hidden"), head)
            for (name, s), m, v in zip(templates.items(), parsed, values, strict=True)
        }
        result = response.emit(spec, tables, output, parent_hash=source)
        if on:
            summary = dict(
                summary,
                response=response.CHOSEN,
                response_parameters=sum(p.numel() for p in head.parameters()),
                response_bytes=(weights.parent / "response.pt").stat().st_size,
            )
    elif form == spherical.PROFILE:
        on, templates = spherical.validate(spec)
        tables = {k: spherical.predict_sites(s, adapter, on) for k, s in templates.items()}
        n = adapter.batches
        result = spherical.store(spec, tables, output, parent_hash=source)
    else:
        raise ValueError("Invalid cluster profile")
    return dict(result, subnetwork=summary, inference_batches=n)
