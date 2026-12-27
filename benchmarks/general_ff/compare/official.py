"""Official CPU inference. Run in the external byteff2 environment, isolated from MolNex."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import byteff2
import molpy as mp
import numpy as np
import torch
from byteff2.data import GraphData
from byteff2.train.utils import load_pretrained_model

import chemistry

RELEASE = "af96702b423dd0b1c0b6e717d2101e15a503797a"
CHECKOUT = "663451d65c72d6c1d556494ab8c0897bbdc0383a"
VERSIONS = {"ff": "ByteFF-26", "pol": "ByteFF-Pol-25"}
FIELDS = {
    "ff": {"q": "PreLJEs.charges", "sigma": "PreLJEs.sigma", "epsilon": "PreLJEs.epsilon"},
    "pol": {
        "q": "PreChargeVolume.charges",
        **{
            k: "PreExp6Pol." + k
            for k in (
                "alpha",
                "pol_damping",
                "rvdw",
                "lambda",
                "eps",
                "c6",
                "ct_eps",
                "ct_lamb",
            )
        },
    },
}
MODELS = {}


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance(root):
    source = Path(byteff2.__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    edits = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=source, text=True
    )
    if commit != CHECKOUT or edits:
        raise ValueError(f"Unexpected source {source}, {edits}")
    release = json.loads((root / "resources/hf.json").read_bytes())
    if release["sha"] != RELEASE or release["id"].lower() != "bytedance-seed/byteff2":
        raise ValueError("Different weight revision")
    assets = Path(os.environ["BYTEFF2_ASSET_ROOT"])
    hashes = {}
    for data in release["siblings"]:
        k = data["rfilename"]
        if not k.startswith(("ByteFF-26/models/member-", "ByteFF-Pol-25/model/")):
            continue
        p = assets / k
        check = digest(p)
        if "lfs" in data:
            ok = check == data["lfs"]["sha256"]
        else:
            # Git blob identifiers are over a length-prefixed object.
            ok = (
                hashlib.sha1(
                    f"blob {p.stat().st_size}\0".encode() + p.read_bytes(),
                    usedforsecurity=False,
                ).hexdigest()
                == data["blobId"]
            )
        if not ok or data["size"] != p.stat().st_size:
            raise ValueError("Different asset " + k)
        hashes[k] = check
    if len(hashes) != 12:
        raise ValueError("Expected six checkpoints and six configurations")
    return dict(
        commit=commit,
        release=RELEASE,
        assets=hashes,
        torch=torch.__version__,
        rdkit=version("rdkit"),
        molpy=mp.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        code=digest(Path(__file__)),
    )


def edges(values):
    return sorted(tuple(sorted((int(i), int(j)))) for i, j in values)


def check_mapping(row, g):
    mol = chemistry.read_graph(row["smiles"])
    mol = mp.core.AtomMap.from_molecule(mol).reorder(mol)
    if chemistry.numbers(mol) != row["z"]:
        raise ValueError("Wrong mapped elements")
    bonds = mol.topology().bonds().tolist()
    if (
        edges(row["bonds"]) != edges(bonds)
        or edges(bonds) != edges(g.inc_node_bond.tolist())
        or (g.node_features[:, 0] + 1).tolist() != row["z"]
        or int(g.node_features[:, 2].sum()) != row["net"]
        or chemistry.net_charge(mol) != row["net"]
    ):
        raise ValueError("Graph, charge or element order mismatch")


def load():
    torch.set_num_threads(1)
    meta = {}
    for name, tag in VERSIONS.items():
        m = load_pretrained_model(tag, device="cpu")
        models = m.models if name == "ff" else [m]
        domain = models[0].supported_elements
        if len(models) != (5 if name == "ff" else 1) or any(
            s.supported_elements != domain or s.training for s in models
        ):
            raise ValueError("Wrong model selection")
        meta[name] = dict(
            elements=domain, parameters=[sum(p.numel() for p in s.parameters()) for s in models]
        )
        MODELS[name] = (m, set(domain))
    op = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
    meta["pol"]["constants"] = dict(
        ind14=op.ind14,
        ind15=op.ind15,
        a=op.dipole_solver.a,
        combining_rule=op.combining_rule,
        s12=op.s12,
        disp_damping=op.disp_damping_factor,
    )
    return meta


def one(item):
    uid, row = item
    z = set(row["z"])
    out = {}
    supported = []
    for name, (_, domain) in MODELS.items():
        if z <= domain:
            supported.append(name)
        else:
            out[name] = dict(missing=sorted(z - domain))
    if not supported:
        return uid, out
    try:
        g = GraphData(
            uid, row["smiles"], record_nonbonded_all=False, confdata=None, max_n_confs=1
        )
    except (RuntimeError, ValueError, AssertionError, KeyError, IndexError) as ex:
        for name in supported:
            out[name] = dict(error=f"{type(ex).__name__}: {ex}")
        return uid, out
    check_mapping(row, g)
    for name in supported:
        model = MODELS[name][0]
        with torch.no_grad():
            p = model(g, skip_ff=True, do_patch=False)["ff_parameters"]
        vals = {key: p[src].detach().flatten().double() for key, src in FIELDS[name].items()}
        if any(v.shape != (len(row["z"]),) or not v.isfinite().all() for v in vals.values()):
            raise ValueError(f"{uid} invalid nonbonded fields")
        drift = abs(float(vals["q"].sum()) - row["net"])
        if drift > 1e-5:
            raise ValueError(f"{uid} charge drift {drift}")
        result = dict(params={k: v.tolist() for k, v in vals.items()}, drift=drift)
        if name == "pol" and row["frames"]:
            # The released solver computes forces with autograd even for a dipole-only request.
            g.coords = (
                torch.tensor(list(row["frames"].values()), dtype=torch.float64)
                .transpose(0, 1)
                .contiguous()
            )
            op = model.ff_block.ff_layers["Exp6Pol"]
            _, mu, e, _, _, _, _ = op.calc_induction(
                g, vals["q"], vals["alpha"], pol_damping=vals["pol_damping"]
            )
            if not torch.isfinite(mu).all() or not torch.isfinite(e).all():
                raise ValueError(uid)
            result["induced"] = dict(
                zip(row["frames"], mu.detach().transpose(0, 1).tolist(), strict=True)
            )
            result["energy"] = dict(
                zip(row["frames"], e.detach().flatten().tolist(), strict=True)
            )
        out[name] = result
    return uid, out


def main(a):
    start = time.monotonic()
    if not (1 <= a.workers <= 20):
        raise ValueError(a.workers)
    meta = provenance(a.root)
    meta["models"] = load()
    print(meta["models"], flush=True)
    folder = a.root / "records"
    catalog = folder / (a.name + ".json")
    rows = json.loads(catalog.read_bytes())
    meta.update(catalog=digest(catalog), workers=a.workers, templates=len(rows))
    records = {}
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, (uid, result) in enumerate(pool.map(one, rows.items(), chunksize=4), 1):
            records[uid] = result
            if i % 256 == 0 or i == len(rows):
                print(i, round(time.monotonic() - start, 2), flush=True)
    for name in MODELS:
        cov = Counter(
            "missing" if "missing" in r[name] else "error" if "error" in r[name] else "ok"
            for r in records.values()
        )
        meta["models"][name].update(
            coverage=cov,
            max_drift=max(
                (r[name]["drift"] for r in records.values() if "params" in r[name]),
                default=None,
            ),
        )
    if len(records) != len(rows):
        raise ValueError("Reused keys")
    output = folder / (a.name + "-official.json")
    output.write_text(
        json.dumps(records, sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
    meta.update(seconds=time.monotonic() - start, records=digest(output))
    output.with_suffix(".meta.json").write_text(
        json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(meta["models"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--name", default="catalog")
    main(p.parse_args())
