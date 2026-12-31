"""Register the selected Fugue as a local MolHub model version and reload it (item 11).

Writes two files and publishes them with :class:`molhub.release.LocalRelease`
under ``model:molcrafts/fugue@<version>``:

* ``weights``: ``fugue.pt``, a ``torch.save`` mapping of ``spec`` and ``model``
  (the state dict), the format :meth:`molzoo.fugue.Fugue.load` reads;
* ``card``: ``card.json``, the provenance — molnex commit, training
  configuration, data coordinate and output digests, seed, initial-parameter
  digest, selected step, weight digest, dev metrics, the holdout evaluation
  and the measured speed.

Acceptance: the version is fetched back by coordinate through ``Molhub`` (no
path is passed around), loaded with ``Fugue.load``, and its dev metrics must
reproduce those recorded at evaluation.

Usage::

    python benchmarks/fugue/release.py --run-dir runs/fugue/<run> \\
        --coordinate model:molcrafts/fugue@0.1.0 --title ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from molhub.molhub import Molhub  # noqa: E402
from molhub.release import LocalRelease  # noqa: E402
from molhub.sources.blobs import BlobStore  # noqa: E402
from molhub.sources.fetcher import Fetcher  # noqa: E402
from train import Evaluator, FugueData  # noqa: E402

from molix.compile import Compiler  # noqa: E402
from molix.data.conformer_store import ConformerStore  # noqa: E402
from molzoo.fugue import Fugue  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--coordinate", required=True, help="e.g. model:molcrafts/fugue@0.1.0")
    p.add_argument("--title", required=True)
    p.add_argument("--registry", type=Path, default=None, help="default $MOLHUB_HOME/registry")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    home = Path(os.environ["MOLHUB_HOME"])
    registry = args.registry or home / "registry"
    device = torch.device(args.device)

    evaluation = json.loads((args.run_dir / "evaluation.json").read_text())
    log = [json.loads(line) for line in (args.run_dir / "log.jsonl").open()]
    init = log[0]
    best = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    with tempfile.TemporaryDirectory() as tmp:
        weights = Path(tmp) / "fugue.pt"
        torch.save({"spec": best["spec"], "model": best["model"]}, weights)
        card = Path(tmp) / "card.json"
        card.write_text(
            json.dumps(
                {
                    "coordinate": args.coordinate,
                    "architecture": "molzoo.fugue.Fugue",
                    "spec": best["spec"],
                    "molnex_commit": commit,
                    "training": init["args"],
                    "seed": int(init["args"]["seed"]),
                    "init_sha256": init["init_sha256"],
                    "data": init["data"],
                    "data_outputs": init["data_outputs"],
                    "selected_step": int(best["step"]),
                    "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                    "dev": evaluation["trained"]["dev"]["by_source"],
                    "holdouts": {
                        split: {
                            key: value
                            for key, value in result.items()
                            if key in ("by_source", "by_scaffold")
                        }
                        for split, result in evaluation["trained"].items()
                        if split.startswith("holdout")
                    },
                    "speed": evaluation["speed"],
                    "device": evaluation["device"],
                    "torch": evaluation["torch"],
                },
                indent=1,
            )
        )
        blobs = BlobStore(home)
        manifest = LocalRelease(registry, blobs).publish(
            args.coordinate,
            {"weights": weights, "card": card},
            title=args.title,
            description=(
                "Learnable Class-I force field trained from scratch on "
                f"{init['data']}; selected by the dev score at step {best['step']}. "
                "Local version: the bytes are in this machine's MolHub cache only."
            ),
            formats={"weights": "torch-state-dict", "card": "json"},
        )
    print(f"registered {manifest.coordinate.canonical} in {registry}")

    # Acceptance: back by coordinate alone, and the dev predictions reproduce.
    fetched = Molhub(registry, fetcher=Fetcher(blobs=BlobStore(home))).fetch(args.coordinate)
    model = Fugue.load(fetched["weights"], dtype=torch.float32).to(device)
    data = FugueData(home, init["args"]["data"])
    capacity = data.capacity()
    K, B = 16, 96
    store = ConformerStore(
        data.split("dev"), capacity, conformers=K, device=device, dtype=torch.float32
    )
    metrics = Evaluator.aggregate(
        Evaluator(store, Compiler(fullgraph=True, dynamic=False)(model), B).rows()
    )
    recorded = evaluation["trained"]["dev"]["by_source"]
    worst = max(
        abs(metrics[k] - recorded[k]) / max(abs(recorded[k]), 1e-12)
        for k in recorded
        if not k.endswith("/molecules")
    )
    print(f"reloaded by coordinate: dev metrics reproduce to {worst:.2e} (relative)")
    if worst > 1e-4:
        raise SystemExit("the reloaded model does not reproduce the recorded dev metrics")


if __name__ == "__main__":
    main()
