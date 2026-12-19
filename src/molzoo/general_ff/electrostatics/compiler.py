"""Share the compact encoder across the requested ranks and motion variants."""

from __future__ import annotations

from pathlib import Path

from .. import assets
from ..schedule import blocks, check_options
from ..validation import read, require
from .spec import WIDTHS, Mode


class Electrostatics:
    """Compile isolated intermolecular electrostatics, independently of classical targets.

    A minimal request contains a templates mapping of explicit mapped SMILES.
    Full research requests may also include the five matching physical switches.
    This class never combines effective charges with physical multipoles.
    """

    def __init__(self, kit: str | Path, *, atom_limit: int = 1024, batched: bool = False):
        check_options(atom_limit, batched)
        self.weights = Path(kit).resolve(strict=True) / assets.COMPACT / "weights"
        self.atom_limit = atom_limit
        self.batched = batched
        self._key = None
        self._net = None

    def plan(self, request: dict, modes=(Mode(),)) -> dict:
        """Return the shard union and the effective parameters per table without torch."""
        from .topology import SiteGraph, prepare

        modes = tuple(modes)
        graphs = prepare(request, modes)
        if any(m.rank for m in modes):
            for src in graphs.sources.values():
                SiteGraph.create(graphs, src, True)
        index = read(self.weights / "index.json", assets.INDEX)["shards"]
        selected = {}
        outputs = {}
        for mode in modes:
            names = mode.shards(graphs.elements)
            selected.update({name: index[name] for name in names})
            budget = mode.metadata(graphs.elements)["budget"]
            require(
                sum(index[k]["slots"] for k in names) == budget["combined"] + budget["buffers"],
                "Unexpected model capacity",
            )
            outputs[mode.key] = dict(files=names, **budget)
        return dict(
            elements=graphs.elements,
            graphs=len(graphs.sources),
            outputs=outputs,
            files=selected,
            slots=sum(s["slots"] for s in selected.values()),
        )

    def _model(self, elements, modes):
        from .inference import Inference

        key = (tuple(elements), modes)
        if key != self._key:
            self._net = Inference(self.weights, elements, modes)
            self._key = key
        return self._net

    def build(self, request: dict, mode: Mode = Mode()) -> dict:
        return self.build_many(request, (mode,))[mode]

    def build_many(self, request: dict, modes) -> dict[Mode, dict]:
        """Compute each ordered graph once per block, then emit independent tables."""
        from . import tables
        from .topology import SiteGraph, prepare

        modes = tuple(modes)
        graphs = prepare(request, modes)
        net = self._model(graphs.elements, modes)
        output = {
            m: dict(tables.header(graphs, m, graphs.elements), permanent={}, response={})
            for m in modes
        }
        axes = any(m.rank for m in modes)
        motion = any(m.responsive for m in modes)
        for group in blocks(graphs.sources.values(), self.atom_limit):
            sites = [SiteGraph.create(graphs, src, axes) for src in group]
            raw = net.predict(
                [s.molecule for s in group], [g.features for g in sites], batched=self.batched
            )
            for i, graph in enumerate(sites):
                if motion:
                    from .response import Response

                    response = Response(group[i].molecule, graph.features, graph.recipe)
                for mode, book in output.items():
                    y = raw[mode][i]
                    row = dict(
                        q=y[:, 0].tolist(),
                        z=graph.z.tolist(),
                        bonds=graph.features["pairs"].tolist(),
                    )
                    if mode.rank:
                        row["recipe"] = graph.recipe.tolist()
                        row["coeff"] = y[:, 1 : 1 + WIDTHS[mode.rank]].tolist()
                    correction = None
                    if mode.responsive:
                        correction = response.export(y, mode.rank, net.rules(mode), mode.motion)
                        book["response"][graph.key] = correction
                    tables.check_row(graph, mode, row, correction)
                    book["permanent"][graph.key] = row
        return output
