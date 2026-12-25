"""Evaluate the selected Fugue checkpoint once on dev and every holdout (checklist item 10).

The candidate is ``<run-dir>/best.pt``, chosen by the dev score during
training; no holdout label was read before this script. It writes
``<run-dir>/evaluation.json`` and refuses to run again when that file exists,
so each holdout is scored exactly once.

Reported, per split: per-molecule relative-energy MAE / RMSE (each molecule's
conformer energies centred on their own mean, label and prediction alike) and
per-atom force-component MAE / RMSE, averaged over molecules within a source.
An external holdout is also split by whether a molecule's scaffold occurs in
training. Energies are reported in meV, forces in meV/Å.
The same metrics for the untrained model (every head on its physical
reference) give the scale of what training bought. Compiled inference speed on
the accelerator is measured at the training batch shape and at one molecule.

Usage::

    python benchmarks/fugue/evaluate.py --run-dir runs/fugue/<run>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import MEV_PER_KCAL_MOL, Evaluator, FugueData, _subset  # noqa: E402

from molix.compile import Compiler  # noqa: E402
from molix.data.conformer_store import ConformerStore  # noqa: E402
from molzoo.fugue import Fugue, FugueSpec  # noqa: E402


class SpeedProbe:
    """Compiled inference throughput of a model on one store at a fixed batch shape."""

    def __init__(self, store: ConformerStore, forward, molecules: int, repeats: int) -> None:
        self.store, self.forward, self.B, self.repeats = store, forward, molecules, repeats

    def measure(self) -> dict[str, float]:
        store, B, K = self.store, self.B, self.store.K
        dev = store.device
        g = torch.Generator(device=dev).manual_seed(0)
        molecules = torch.arange(B, device=dev) % store.n_molecules
        local, live = store.sample_conformers(molecules, g)
        batch = store.batch(molecules, local, live)
        with torch.no_grad():
            for _ in range(3):
                self.forward(batch.clone())
            _sync(dev)
            t = time.perf_counter()
            for _ in range(self.repeats):
                self.forward(batch.clone())
            _sync(dev)
        seconds = (time.perf_counter() - t) / self.repeats
        conformers = float(live.sum())
        atoms = float(batch["atoms", "mask"].sum())
        return {
            "molecules": B,
            "conformers_per_molecule": K,
            "ms_per_batch": 1e3 * seconds,
            "conformers_per_s": conformers / seconds,
            "atoms_per_s": atoms / seconds,
        }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def pick(arrays: dict, sources: list[str] | None, per_source: int) -> dict:
    """The molecules of *sources* (all when None), at most *per_source* each (all when 0)."""
    if sources is None and per_source == 0:
        return arrays
    keep, seen = [], {}
    for m, s in enumerate(arrays["source"]):
        s = str(s)
        seen[s] = seen.get(s, 0) + 1
        if (sources is None or s in sources) and (per_source == 0 or seen[s] <= per_source):
            keep.append(m)
    return _subset(arrays, keep)


def evaluate(
    model, data, capacity, splits, K, B, train_scaffolds, device, sources=None, per_source=0
) -> dict:
    """Every split's per-source metrics, THEMol 046 also by scaffold seen in training."""
    forward = Compiler(fullgraph=True, dynamic=False)(model)
    results: dict = {}
    for split in splits:
        arrays = pick(data.split(split), sources, per_source)
        store = ConformerStore(arrays, capacity, conformers=K, device=device, dtype=torch.float32)
        evaluator = Evaluator(store, forward, B)
        rows = evaluator.rows()
        for row in rows:
            if sources is not None or per_source > 0:
                # Diagnostic: each conformer's centred energy residual (meV), in stored order.
                o = int(store.conformer_offset[row["molecule"]])
                sl = slice(o, o + row["conformers"])
                dp = evaluator.energy_pred[sl] - evaluator.energy_pred[sl].mean()
                dr = store.energy[sl] - store.energy[sl].mean()
                row["e_residual"] = (MEV_PER_KCAL_MOL * (dp - dr)).tolist()
            scaffold = str(arrays["scaffold"][row["molecule"]])
            row["scaffold_seen"] = "seen" if scaffold in train_scaffolds else "unseen"
            row["identity"] = str(arrays["identity"][row["molecule"]])
        results[split] = {"by_source": Evaluator.aggregate(rows, "source"), "rows": rows}
        if split.startswith("holdout-"):
            results[split]["by_scaffold"] = Evaluator.aggregate(rows, "scaffold_seen")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--molecules", type=int, default=96)
    p.add_argument("--conformers", type=int, default=16)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--device", default="cuda", help="cpu only for a dry run of the script")
    p.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="default dev and every holdout (train is not scored); a dry run passes dev",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="default <run-dir>/evaluation.json; another name for a dev or train diagnostic",
    )
    p.add_argument("--sources", nargs="+", default=None, help="diagnostic: these sources only")
    p.add_argument(
        "--per-source", type=int, default=0, help="diagnostic: at most N molecules per source"
    )
    args = p.parse_args()
    out = args.out or args.run_dir / "evaluation.json"
    diagnostic = args.sources is not None or args.per_source > 0 or "train" in (args.splits or [])
    if args.out is not None and not set(args.splits or ["holdouts"]) <= {"dev", "train"}:
        raise SystemExit(
            "--out is for dev / train diagnostics; holdouts go to evaluation.json once."
        )
    if diagnostic and args.out is None:
        raise SystemExit("--sources, --per-source and the train split are diagnostics: give --out.")
    if out.exists():
        raise SystemExit(f"{out} exists: the holdouts were scored already; they are scored once.")
    device = torch.device(args.device)

    log0 = json.loads((args.run_dir / "log.jsonl").open().readline())
    data = FugueData(Path(os.environ["MOLHUB_HOME"]), log0["args"]["data"])
    args.splits = args.splits or ["dev", *data.holdouts]
    capacity = data.capacity()
    train_scaffolds = {str(s) for s in data.split("train")["scaffold"]}
    checkpoint = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    model = Fugue.load(args.run_dir / "best.pt", dtype=torch.float32).to(device)
    torch.manual_seed(int(log0["args"]["seed"]))
    reference = Fugue(FugueSpec.model_validate(checkpoint["spec"]), dtype=torch.float32).to(device)

    started = time.time()
    report = {
        "candidate": str(args.run_dir / "best.pt"),
        "selected_step": int(checkpoint["step"]),
        "dev_at_selection": checkpoint["dev"],
        "data": data.metadata["coordinate"],
        "data_outputs": data.metadata["output_sha256"],
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "trained": evaluate(
            model,
            data,
            capacity,
            args.splits,
            args.conformers,
            args.molecules,
            train_scaffolds,
            device,
            args.sources,
            args.per_source,
        ),
        "untrained_reference": evaluate(
            reference,
            data,
            capacity,
            args.splits,
            args.conformers,
            args.molecules,
            train_scaffolds,
            device,
            args.sources,
            args.per_source,
        ),
    }
    forward = Compiler(fullgraph=True, dynamic=False)(model)
    dev = ConformerStore(
        data.split("dev"), capacity, conformers=args.conformers, device=device, dtype=torch.float32
    )
    single = ConformerStore(
        data.split("dev"), capacity, conformers=1, device=device, dtype=torch.float32
    )
    report["speed"] = {
        "training_batch": SpeedProbe(dev, forward, args.molecules, args.repeats).measure(),
        "one_conformer": SpeedProbe(
            single, Compiler(fullgraph=True, dynamic=False)(model), 1, args.repeats
        ).measure(),
    }
    report["seconds"] = time.time() - started
    out.write_text(json.dumps(report, indent=1))
    for split in args.splits:
        m = report["trained"][split]["by_source"]
        r = report["untrained_reference"][split]["by_source"]
        print(
            f"{split:20s} E RMSE {m['all/e_rmse']:6.2f} (ref {r['all/e_rmse']:6.2f}) meV"
            f"   F RMSE {m['all/f_rmse']:6.2f} (ref {r['all/f_rmse']:6.2f}) meV/Å"
        )
    print(json.dumps(report["speed"], indent=1))


if __name__ == "__main__":
    main()
