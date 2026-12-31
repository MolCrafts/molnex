"""Strict provenance boundary around the unchanged 65A batcher."""

from coupled_fit import kernel, oracle
from fixed_fit.contract import load, require
from medium_fit.training import Samples as Parent


class Samples(Parent):
    model = kernel
    reference = oracle.reference
    independent = oracle.independent

    def __init__(self, root, device):
        meta, a = load(root, device)
        require(
            meta["schema"] == kernel.NAME
            and len(meta["records"]) == len(set(meta["records"])) == 9604
            and meta["static"]["branch"] == "r2_joint"
            and meta["static"]["approved"] is True
            and len(meta["static"]["weights"]) == 64
            and len(meta["parent"]) == 64,
            "Unmatched electrostatics or pair catalogue",
        )
        self.prepare(a, device)
