"""Fixed native controls, solver changes and ranks. No numerical time integration."""

from __future__ import annotations

from pathlib import Path

from nonbonded.identity import digest, read

SPEC = "b20fa0237bc30168169f585396c82b2b1d4b2ed2b5eb3b0363c820f719fea7f9"
BASE = "7cfdaed41f196bbb03706b5658e0d06b080086676587c79d33e2f635625f98a9"
RESULTS = "2474b2a02c751ee375fa201373893c612c008c95d6f1ef9b031edfdd26fcdbad"
TIMING = "f2b181f9cd66f9a5f6d2c7e4e8bfdf799647804070ad7c2ff7e6e4c7f8924505"
MODES = ("r0-S", "r2-S", "r2-P")
SEEDS = (137, 1137, 2137)


def roster(source, original):
    stats = read(original / "evidence/stats1.json", TIMING)
    if not stats["passed"] or stats["source"] != BASE or stats["results"] != RESULTS:
        raise ValueError("Changed baseline")
    rows = read(source / "set1/index.json", BASE)["stages"]["time"]
    values = read(source / "timed1/index.json", RESULTS)["records"]
    out = {}
    for row in rows:
        name = row["tag"]
        record = values[name]
        if not record["passed"] or row["steps"] != 64 or row["network_calls_per_step"]:
            raise ValueError("Unverified timing deck")
        for file, h in row["files"].items():
            if (
                digest(source / "set1" / name / file) != h
                or digest(source / "timed1" / name / file) != h
            ):
                raise ValueError(("Changed input", file))
        for k, f in (("log", "log.lammps"), ("dump", "frames.dump")):
            if digest(source / "timed1" / name / f) != record[k]:
                raise ValueError("Changed observations")
        out[name] = row
    return out


def configs(mode):
    yield "strict"
    if mode == "r2-P":
        for mesh in (36, 48, 64):
            for method in ("default", "gear", "aspc"):
                yield str(mesh) + "-" + method
    elif mode == "r2-S":
        yield from ("36-default", "48-default")
    elif mode != "r0-S":
        raise ValueError("Unsupported mode")


def parameters(mode, config):
    if config not in set(configs(mode)):
        raise ValueError("Unregistered option")
    if config == "strict":
        return 64, 8, "default", "1e-10"
    mesh, guess = config.split("-")
    return int(mesh), 8 if int(mesh) == 64 else 7, guess, "1e-6"


def content(source, row, config):
    mode = row["mode"]
    mesh, order, guess, eps = parameters(mode, config)
    deck = {name: (source / "set1" / row["tag"] / name).read_bytes() for name in row["files"]}
    if config != "strict":
        text = (
            deck["system.key"]
            .decode()
            .replace("pme-order 8", f"pme-order {order}")
            .replace("pme-grid 64", f"pme-grid {mesh}")
        )
        if mode.endswith("-P"):
            text = text.replace("polar-eps 1e-10", f"polar-eps {eps}")
            if guess != "default":
                text += "polar-predict " + guess + "\n"
        deck["system.key"] = text.encode()
    return deck


def trial(mode, config, seed, ranks):
    parameters(mode, config)
    source = f"{mode}-{seed}"
    return dict(
        mode=mode,
        config=config,
        seed=seed,
        ranks=ranks,
        source=source,
        name=f"{source}-np{ranks}-{config}",
    )


def runs(choices=None):
    if choices is None:
        for m in MODES:
            for option in configs(m):
                yield trial(m, option, SEEDS[0], 4)
        return
    if set(choices) != set(MODES):
        raise ValueError("Missing mode")
    for i, seed in enumerate(SEEDS):
        for m in (*MODES[i:], *MODES[:i]):
            variants = [("strict", 1), ("strict", 4)]
            if choices[m] != "strict":
                variants.append((choices[m], 4))
            for key, n in variants[i:] + variants[:i]:
                yield trial(m, key, seed, n)


def selection(root, which, sha):
    if which is None:
        if sha:
            raise ValueError("Unexpected SHA")
        return None
    proof = read(root / "evidence" / (which + ".json"), sha)
    if (
        not sha
        or proof["spec"] != SPEC
        or proof["phase"] != "pilot"
        or not proof["passed"]
        or proof["series"] != digest(Path(__file__))
    ):
        raise ValueError("Missing pilot verification")
    return proof["choice"]
