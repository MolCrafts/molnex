"""Label-blind inventory and geometry extraction of the original Fig. 2a panel."""

import argparse
from pathlib import Path

import numpy as np
import torch

from nonbonded.identity import adj, digest, flush, register

SOURCE = "c316628a2185cd029542cebd40dcb5754ab0bb2bd841060a7b7c4140a0bd5e7f"


def extract(root, base):
    file = base / "data/validation/processed_data_shard0.pkl"
    if digest(file) != SOURCE:
        raise ValueError("Wrong panel")
    raw = torch.load(file, weights_only=True, map_location="cpu")
    catalog = {}
    pos = 0
    items = []
    coords = []
    qm = []
    for i, record in enumerate(raw):
        l, r = [register(catalog, s) for s in record["mapped_smiles"]]
        a, b = catalog[l], catalog[r]
        n, m = len(a["z"]), len(b["z"])
        mask = record["confmask_cluster"].numpy()[0]
        if not np.isin(mask, [0.0, 1.0]).all() or not np.array_equal(
            record["confmask"].numpy(), np.broadcast_to(mask, (2, len(mask)))
        ):
            raise ValueError("Different masks")
        if (
            record["counts"][:, 0].tolist() != [n, m]
            or (record["node_features"][:, 0] + 1).tolist() != a["z"] + b["z"]
        ):
            raise ValueError("Atom order mismatch")
        if adj(record["inc_node_bond"].tolist()) != adj(
            a["bonds"] + [[x + n, y + n] for x, y in b["bonds"]]
        ):
            raise ValueError("Bond mismatch")
        charge = record["node_features"][:, 2].numpy()
        if (charge[:n].sum(), charge[n:].sum()) != (a["net"], b["net"]):
            raise ValueError("Different charge")
        ids = np.flatnonzero(mask > 0.5)
        x = record["coords"].numpy().transpose(1, 0, 2)[ids].astype(float)
        q = record["total_int_energy"].numpy()[0, ids].astype(float)
        if x.shape != (len(ids), n + m, 3) or not len(ids):
            raise ValueError("Missing frame")
        items.append(
            dict(
                left=l,
                right=r,
                n=len(ids),
                name=record["name"],
                index=i,
                start=pos,
                ids=ids.tolist(),
            )
        )
        coords.append(x.reshape(-1, 3))
        qm.append(q)
        pos += len(ids)
    if pos != 75951 or len(items) != 3799:
        raise ValueError("Unexpected sample count")
    flush(
        root,
        "fig",
        items,
        catalog,
        dict(coords=np.concatenate(coords), total=np.concatenate(qm)),
        SOURCE,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    extract(a.root, a.base)
