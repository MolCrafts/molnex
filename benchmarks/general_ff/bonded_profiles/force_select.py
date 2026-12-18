"""Choose one global readout using only the two force and two energy development scores."""

from __future__ import annotations

import subprocess

import torch

from bonded_profiles import balanced, balanced_select, force_training, joint, mixture, models
from field_response.common import digest, read, require, save


def pool(a):
    folder = a.experiment / "records"
    proof = read(folder / "preflight.json")
    key = digest(folder / "preflight.json")
    source = force_training.identity(a)
    require(
        proof["identity"] == source and all(r["exact_resume"] for r in proof["checks"].values()),
        "Unverified input",
    )
    files = {k: (a.root / "models" / k, h) for k, h in source["reference"].items()}
    for tag, (_, _, _, cfg) in force_training.TRIALS.items():
        row = read(folder / (tag + ".json"))
        name = "b" + tag + "e.pt"
        require(
            row["stamp"] == dict(preflight=key, run=tag)
            and row["epochs"] == cfg.iterations
            and set(row["models"]) == {name},
            "Missing EMA weights",
        )
        files[name] = (a.scratch / name, row["models"][name])
    return files, proof["reference"], key


def select(a):
    torch.set_num_threads(1)
    folder = a.experiment / "models"
    lock = a.experiment / "records/lock.json"
    require(not lock.exists(), "Already selected")
    sources, baseline, key = pool(a)
    nets = {k: models.network(*v) for k, v in sources.items()}
    dev = joint.prepare(a, "dev", 64)
    chosen, results = balanced_select.decide(dev, nets, baseline)
    del dev
    print("leading", chosen, "eligible", results["passing"], flush=True)
    old = read(a.root / "records/lock.json", balanced.PARENT)
    params = dict(fractions=chosen["fractions"], models={}, settings=old["settings"])

    def transfer(path, token):
        dest = folder / path.name
        require(
            digest(path) == token and (not dest.exists() or digest(dest) == token),
            "Conflicting weights",
        )
        subprocess.run(["rsync", "-pc", "--", str(path), str(dest)], check=True)
        require(digest(dest) == token, "Transfer failed")

    for name in chosen["fractions"]:
        path, token = sources[name]
        transfer(path, token)
        params["models"][name] = token
    transfer(a.lj, old["lj"])
    rebuilt = mixture.networks(folder, params)
    raw = balanced_select.direct(a, rebuilt, chosen["metrics"])
    again = balanced_select.judge({k: v["eligible"] for k, v in raw.items()}, baseline)
    require(again["checks"] == chosen["checks"], "Raw coordinates changed selection")
    table = folder / "settings.json"
    if table.exists():
        require(read(table) == params, "Conflicting table settings")
    else:
        save(table, params)
    note = dict(
        preflight=key,
        program=digest(__file__),
        plan=force_training.PLAN,
        panel=digest(a.experiment / "records/fresh-panel.json"),
        parent=balanced.PARENT,
        candidates={k: v[1] for k, v in sources.items()},
        development=results,
        reference=baseline,
        fields=["force_component", "energy"],
        direct=raw,
        passed=chosen["accepted"],
        table=digest(table),
        mixture=digest(mixture.__file__),
        lj=old["lj"],
        **params,
    )
    print(save(lock, note), flush=True)


if __name__ == "__main__":
    select(force_training.arguments(__doc__).parse_args())
