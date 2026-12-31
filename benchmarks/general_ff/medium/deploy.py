"""Select the verified configuration before reading any network weights."""

from __future__ import annotations

from periodic_cloud import FULL_PROFILE, choice, emit

from medium.batch import infer
from medium.shards import load
from specialize import requested_elements


class Predictor:
    def __init__(self, model):
        self.model = model
        self.pending = None
        self.batches = 0

    def prepare(self, graphs):
        if self.pending is not None:
            raise ValueError("Repeated evaluation")

        def results():
            for group, values in infer(self.model, graphs):
                self.batches += 1
                yield from zip(group, values, strict=True)

        self.pending = results()

    def take(self, g):
        if self.pending is None:
            self.batches += 1
            return self.model(g, reference=True)
        graph, value = next(self.pending, (None, None))
        if graph is not g:
            raise ValueError("Incorrect template order")
        return value

    @property
    def slots(self):
        if self.model.profile != "cloud":
            raise ValueError("Only cloud tables contain shell indices")
        return self.model.physical.slots

    def direct(self, g):
        out = self.take(g)
        if self.model.profile == "effective":
            return out["effective"]
        if self.model.profile != "point":
            raise ValueError("Expected a fixed charge profile")
        return out["physical"]["charge"]

    def __call__(self, g):
        if self.model.profile != "cloud":
            raise ValueError("Missing cloud weights")
        return self.take(g)["physical"]


def selection(spec, model):
    if model not in ("b8m", "b8m-physical"):
        raise ValueError("Wrong Medium deployment")
    if spec["profile"] != FULL_PROFILE:
        if model != "b8m-physical":
            raise ValueError("Use the physical branch for nonperiodic components")
        from medium.cluster import selection as cluster_selection

        return cluster_selection(spec)
    cloud, explicit = choice(spec)
    profile = "cloud" if cloud else "point" if model == "b8m-physical" else "effective"
    return requested_elements(explicit), profile


def export(source, request, spec, weights, output, *, model, compact, expected_hash):
    selected, profile = selection(spec, model)
    net, summary = load(weights, selected, profile, expected_hash=expected_hash)
    if spec["profile"] != FULL_PROFILE:
        from medium.cluster import export as cluster_export

        return cluster_export(spec, Predictor(net), summary, output, weights)
    record = emit(
        source,
        request,
        Predictor(net),
        output,
        split_control=False,
        compact=compact,
        arm="b8m",
        parent_hash=summary["source"],
        subnetwork=summary,
    )
    if profile != "cloud":
        record["files"] = record["engine_files"]
    return record
