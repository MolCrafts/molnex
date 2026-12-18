"""Bounded CPU parity, graph-break, rank and exact-fit checks on six real poses."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nonbonded.identity import digest, read, save
from split_readout import features, linear, source
from split_readout import kernel as k
from split_readout.kernel import checked

RAW = "cb46329dddae47f493a05e865333fb37c2866e12e787722ef14e48ffcae9d18d"
VERIFIED = "48f2969ebaa907e254a2893aaa7128d944703b84c6ca51d9c496ffad6f8d33f9"


def load(root):
    doc = read(root / "cache/medium.json", RAW)
    file = root / "cache/medium.npz"
    checked(
        digest(file) == doc["arrays"]
        and doc["program"] == digest(Path(source.__file__))
        and doc["kernel"] == digest(Path(k.__file__))
        and doc["source"] == {str(i): v for i, v in source.PARENTS.items()}
        and doc["plan"] == source.PLAN == digest(root / "evidence/spec.md"),
        "Changed input assembly",
    )
    with np.load(file, allow_pickle=False) as raw:
        return dict(raw)


def signature():
    return dict(
        raw=RAW,
        checks=VERIFIED,
        plan=source.PLAN,
        programs={
            n: digest(Path(__file__).with_name(n + ".py"))
            for n in ("source", "pilot", "kernel", "features", "linear")
        },
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        dtype="float64",
    )


def probes(root, d):
    approval = read(root / "evidence/approval.json", VERIFIED)
    indices = []
    values = []
    for ix in range(6):
        entry = approval["cases"][str(ix)]
        out = read(root / "pilot" / entry["file"], entry["sha256"])
        checked(
            out["passed"] and out["index"] == ix and out["origin"]["kind"] == "fit",
            "Not a fit probe",
        )
        i, j = out["origin"]["index"], out["origin"]["pose"]
        pos = np.flatnonzero(d["indices"] == i)
        checked(len(pos) == 1 and 0 <= j < 3, "Unregistered probe")
        loc = 3 * int(pos[0]) + j
        ref = out["result"]["raw"]
        checked(
            not d["dev"][loc] and abs(d["jref"][loc] - ref["energy"]) < 2e-6,
            "Different probe geometry",
        )
        indices.append(loc)
        values.append([ref["energy"], *ref["force"]])
    return np.array(indices), np.array(values)


def overfit(x, y):
    # SVD pseudoinverse avoids squaring the condition number for this unregularized check.
    a = x.reshape(-1, k.FEATURES)
    b = y.reshape(-1, 5)
    w, _, rank, sv = np.linalg.lstsq(a, b, rcond=1e-13)
    err = float(abs(a @ w - b).max())
    checked(rank == len(a) and err < 1e-7, ("Real-sample interpolation failed", rank, err))
    return dict(rank=int(rank), error=err, minimum=float(sv[-1]), maximum=float(sv[0]))


def graph(fn, args):
    explain = torch._dynamo.explain(fn)(*args)
    checked(explain.graph_count == 1 and explain.graph_break_count == 0, explain.break_reasons)
    target = fn(*args)
    start = perf_counter()
    compiled = torch.compile(fn, dynamic=False, fullgraph=True)
    result = compiled(*args)
    t = perf_counter()
    err = float(abs(result - target).max())
    checked(err < 1e-9, ("Compiler mismatch", err))
    for _ in range(3):
        torch.testing.assert_close(compiled(*args), target, rtol=0, atol=1e-9)
    return dict(
        graphs=explain.graph_count,
        breaks=explain.graph_break_count,
        maximum=err,
        cold=t - start,
        hot=(perf_counter() - t) / 3,
    )


def run(root, probe, label):
    path = root / "pilot" / (label + ".json")
    checked(not path.exists(), "Refuse to replace evidence")
    d = load(root)
    proj, z = features.descriptors(d)
    ids, coulomb = probes(probe, d)
    args = features.pack(d, z, ids, features.cuts(d))
    whole = k.design(*args).numpy()
    dense = whole[: len(ids)]
    checked(np.count_nonzero(whole[len(ids) :]) == 0, "Padding leaked")
    test = features.compare(d, z, ids, dense)
    initial = linear.baseline(d)[ids]
    y = linear.targets(d["target"][ids], coulomb, initial)
    fit = overfit(dense, y)
    w, solve = linear.solve(dense, y)
    change = linear.null_test(dense, w, initial)
    print("real sample", test, fit, solve, change, flush=True)
    compiled = {"design": graph(k.design, args)}
    print(compiled, flush=True)
    enc = tuple(
        torch.as_tensor(a, dtype=torch.float64)
        for a in (
            k.channels(d["element"][:64]),
            d["q"][:64],
            d["h"][:64],
            proj["centers"],
            proj["transform"],
        )
    )
    compiled["encode"] = graph(k.encode, enc)
    u, v, norm = k.constants()[1:]
    compiled["coefficients"] = graph(
        k.coefficients,
        (args[0][0, :, None, :], args[1][0, None, :, :], torch.tensor(w[:, :3].copy()), u, v, norm),
    )
    print(
        save(
            path,
            dict(
                signature=signature(),
                probes=ids.tolist(),
                fit=fit,
                comparison=test,
                solver=solve,
                null=change,
                compile=compiled,
                passed=True,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("label")
    run(**vars(p.parse_args()))
