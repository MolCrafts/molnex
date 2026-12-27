"""Compile fixed graphs once, then branch by readout and physical convention."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from . import assets
from .schedule import Source, blocks, check_options
from .spec import Target, validate_request
from .supervision import Labels
from .validation import require

if TYPE_CHECKING:
    from .readout import Readout
    from .training import Sample


def _prepare(templates):
    """Merge exact, map-preserving identities only. Never group by a scaffold."""
    from . import chemistry

    text_cache = {}
    sources = {}
    elements = set()
    for name in sorted(templates):
        text = templates[name]
        if text not in text_cache:
            mapped, molecule = chemistry.prepare(text)
            if mapped not in sources:
                sources[mapped] = Source(mapped, molecule)
                elements.update(chemistry.numbers(molecule))
            text_cache[text] = sources[mapped]
        text_cache[text].names.append(name)
    return list(sources.values()), sorted(elements)


def _calibration(geometry, n, frames):
    import numpy as np

    require(isinstance(frames, list) and len(frames) >= 2, "Supply two or more calibration frames")
    xyz = np.asarray(frames)
    require(
        xyz.dtype.kind in "iuf" and xyz.shape == (len(frames), n, 3) and np.isfinite(xyz).all(),
        "Expected finite coordinates in angstrom in atom map order",
    )
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    geometry.validate(xyz)
    return xyz


def _graphs(block, model, lj, capacity, batched):
    """Encode a disjoint atom block for inference or for the training statistics."""
    from . import chemistry, encoder, graph

    mols = [src.molecule for src in block]
    features = [chemistry.features(mol) for mol in mols]
    states = encoder.encode(model, mols, capacity, features=features, batched=batched)
    return [
        graph.build(mol, state, lj, node=feat["node"])
        for mol, state, feat in zip(mols, states, features, strict=True)
    ]


def _store(rows, names, row):
    rows[names[0]] = row
    for name in names[1:]:
        rows[name] = deepcopy(row)


class _Projection:
    """Resolve settings once per requested output, not once per molecule."""

    def __init__(self, target, params, geo, models):
        from . import physics, projection
        from .tables import header

        self.target = target
        self.data = header(target.profile, params[2])
        self.profile = physics.PROFILES[target.profile]
        self.geo = geo
        self.method = projection.calibrated
        self.extra = ()
        if target.profile != "internal":
            self.settings = projection.Settings(**params[1][target.profile])
        if target.projection != "standard":
            from . import moment_projection, separated

            self.data["moment_source"] = assets.MOMENTS
            net, rules = models.moments
            if target.projection == "moments":
                self.method = moment_projection.project
                self.extra = (net, rules)
            else:
                self.data["separated_source"] = assets.SEPARATED
                self.method = separated.project
                self.extra = (net, models.separated)

    def add(self, template, g, coeff, names, xyz):
        if self.target.profile == "internal":
            graph, values, proof = g, coeff, {}
        else:
            graph, values, proof = self.method(
                g, coeff, self.profile, self.geo, self.settings, *self.extra, xyz
            )
        row = template.row(graph, values, self.profile, proof)
        _store(self.data["templates"], names, row)


class Parameterizer:
    """A reusable CPU compiler for one frozen directory release.

    Use one instance per worker. Model tensors persist between calls. Molecular
    features, poses and calibrated coefficients are request-local. A single
    molecule is never split, even when larger than the requested atom limit.
    The optional batched schedule may change floating-point reduction order.
    """

    def __init__(self, kit: str | Path, *, atom_limit: int = 1024, batched: bool = False):
        check_options(atom_limit, batched)
        self._models = assets.Models(Path(kit).resolve(strict=True))
        self.atom_limit = atom_limit
        self.batched = batched

    def build(
        self, request: dict, target: Target = Target(), *, calibration: dict | None = None
    ) -> dict:
        """Return one independently renderable table in the research format."""
        return self.build_many(request, (target,), calibration=calibration)[target]

    def initial_readout(self) -> Readout:
        """Return a trainable copy of the frozen SPICE readout."""
        return deepcopy(self._models.head("spice")[0].primary).train().requires_grad_(True)

    def training_samples(self, request: dict, labels: dict[str, Labels]) -> dict[str, Sample]:
        """Reduce force and energy labels without changing any frozen coefficients."""
        templates = validate_request(request, (Target(),), None)
        require(
            type(labels) is dict
            and set(templates) == set(labels)
            and all(isinstance(v, Labels) for v in labels.values()),
            "Supply one Labels object per template",
        )
        sources, elements = _prepare(templates)
        net = self._models.encoder(elements)
        lj = self._models.pair_tables[0]
        samples = {}
        for block in blocks(sources, self.atom_limit):
            graphs = _graphs(block, net, lj, self.atom_limit, self.batched)
            for src, g in zip(block, graphs, strict=True):
                for name in src.names:
                    samples[name] = labels[name].reduce(src.molecule, g)
        return {name: samples[name] for name in templates}

    def build_candidate(self, request: dict, model: Readout) -> dict:
        """Export an explicitly marked local internal readout for validation.

        The candidate only supplies bonded coefficients. The LJ table, graph
        rules and effective charges still come from this session's release.
        """
        from . import physics, readout
        from .supervision import fingerprint
        from .tables import Template, header

        templates = validate_request(request, (Target(),), None)
        stamp = fingerprint(model)
        table = header("internal", stamp)
        table["experimental"] = True
        table["prior"] = assets.INDEX
        table["contact"] = assets.CONTACT
        sources, elements = _prepare(templates)
        net = self._models.encoder(elements)
        lj, _, support = self._models.pair_tables
        for block in blocks(sources, self.atom_limit):
            graphs = _graphs(block, net, lj, self.atom_limit, self.batched)
            values = readout.predict(readout.Heads(model), graphs, batched=self.batched)
            for src, g, coeff in zip(block, graphs, values, strict=True):
                row = Template(src.smiles, g, support).row(g, coeff, physics.INTERNAL, {})
                _store(table["templates"], src.names, row)
        return table

    def build_many(
        self, request: dict, targets: Iterable[Target], *, calibration: dict | None = None
    ) -> dict[Target, dict]:
        """Share preparation and inference across targets, preserving every template ID.

        Calibration is accepted only for harmonic targets. It is checked
        independently for each name, including names sharing the same graph.
        """
        from . import physics, projection, readout, render
        from .tables import Template

        targets = tuple(targets)
        templates = validate_request(request, targets, calibration)
        sources, elements = _prepare(templates)
        models = self._models
        lj, geo, support = models.pair_tables
        net = models.encoder(elements)
        params = {name: models.head(name) for name in dict.fromkeys(t.readout for t in targets)}
        heads = {name: p[0] for name, p in params.items()}
        outputs = [_Projection(t, params[t.readout], geo, models) for t in targets]
        # The calibration ensemble keeps only the current profile's design matrix.
        calibrated = sorted(outputs, key=lambda o: o.target.profile)
        for block in blocks(sources, self.atom_limit):
            graphs = _graphs(block, net, lj, self.atom_limit, self.batched)
            values = readout.predict_many(heads, graphs, batched=self.batched)
            for i, (src, g) in enumerate(zip(block, graphs, strict=True)):
                template = Template(src.smiles, g, support)
                if calibration is None:
                    for out in outputs:
                        out.add(template, g, values[out.target.readout][i], src.names, None)
                else:
                    # One graph may be calibrated against different ensembles.
                    # Geometry checks depend on connectivity and linear sites,
                    # which are invariant across the two frozen readouts.
                    base = template.row(g, values[targets[0].readout][i], physics.INTERNAL, {})
                    geometry = render.Geometry(base)
                    for name in src.names:
                        xyz = _calibration(geometry, len(g.z), calibration[name])
                        view = projection.Ensemble(g, xyz, batched=self.batched)
                        for out in calibrated:
                            out.add(template, g, values[out.target.readout][i], (name,), view)
        return {out.target: out.data for out in outputs}
