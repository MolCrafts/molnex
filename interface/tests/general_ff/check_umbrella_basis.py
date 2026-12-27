"""Match a synthetic dipole response and its 12 by 9 Jacobian to an independent C++ path."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from axis_balance import umbrella as u
from axis_balance import umbrella_overlay as overlay
from axis_balance import umbrella_panel, umbrella_qm
from field_response.common import digest, require, save
from three_axis import forecast

PROGRAM = r"""
#include "mnx_umbrella.h"
#include <iomanip>
#include <iostream>
int main() {
  using mnx_umbrella::Star;
  std::cout << std::setprecision(17);
  double radius;
  while (std::cin >> radius) {
    Star s;
    double coeff[100]{};
    for (auto &e : s.edge) for (double &v:e) std::cin >> v;
    for (double &v : coeff) std::cin >> v;
    if (!std::cin || !s.evaluate(radius, coeff)) return 2;
    for (const auto &site:s.increment) for (const auto &j:site) {
      std::cout << j.v << " ";
      for (double d:j.d) std::cout << d << " ";
    }
    std::cout << "\n";
  }
  return 0;
}
"""


def test_cases(root):
    rng = np.random.default_rng(153)
    data = umbrella_qm.rows(root, False)
    items = []
    for name in umbrella_panel.SPECIES:
        records = [r for r in data if r["band"] == name and r["split"] == "fit"]
        for i in (0, 48, 93, 96, 97, 144, 186, 191):
            x = np.array(records[i]["x"])[1:]
            radius = np.linalg.norm(x, axis=1).mean()
            items.append((radius, x))
    for h in (0.0, 1e-7, -1e-7, -1 / 3, 1 / 3, 0.49):
        items.append((1.8, forecast.shape(1.8, h)[1:]))
    for j, (radius, xyz) in enumerate(items):
        weights = rng.normal(0, [0.001, 0.05, 0.2][j % 3], u.WIDTH)
        yield float(radius), xyz, weights


def cpp(folder, src, items):
    source = folder / "probe.cpp"
    source.write_text(PROGRAM)
    exe = folder / "probe"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(src),
            str(source),
            "-o",
            str(exe),
        ],
        check=True,
    )
    data = "".join(
        " ".join(str(float(x)) for x in np.r_[r, xyz.ravel(), w]) + "\n" for r, xyz, w in items
    )
    out = subprocess.run([str(exe)], input=data, capture_output=True, text=True, check=True)
    return np.fromstring(out.stdout, sep=" ").reshape(len(items), 4, 3, 10)


def compare(root, src, out):
    torch.set_num_threads(1)
    require(digest(overlay.HEADER) == digest(src / overlay.HEADER.name), "Header mismatch")
    items = list(test_cases(root))
    with tempfile.TemporaryDirectory(prefix="umbrella-basis-") as work:
        native = cpp(Path(work), src, items)
    errors = {}

    def record(name, value):
        v = float(abs(value).max())
        require(np.isfinite(v), name + " nonfinite")
        errors[name] = max(v, errors.get(name, 0.0))

    rng = np.random.default_rng(1153)
    for i, (radius, xyz, weights) in enumerate(items):
        w = torch.from_numpy(weights)
        x = torch.from_numpy(xyz)

        def evaluate(t):
            return u.changes(u.basis(t[None], radius), w)[0]

        result = evaluate(x)
        total, site = u.basis(x[None], radius)
        record("zero", u.changes((total, site), 0 * w))
        record("partition", result.sum(0) - u.cap(total[0] @ w[: u.TOTAL], 0.45))
        record("cpp", result - torch.from_numpy(native[i, :, :, 0]))
        jac = torch.autograd.functional.jacobian(evaluate, x, vectorize=True).reshape(4, 3, 9)
        record("jacobian", jac - torch.from_numpy(native[i, :, :, 1:]))
        v = torch.tensor(rng.normal(size=(3, 3)))
        v /= v.norm()
        eps = 2e-6
        diff = (evaluate(x + eps * v) - evaluate(x - eps * v)) / (2 * eps)
        record("fd", (jac @ v.flatten() - diff) / (1 + abs(diff)))
        require(
            result[1:].norm(dim=-1).max() <= 0.18000001 and result.sum(0).norm() <= 0.45000001,
            "Dipole bound",
        )
        q = torch.tensor(np.linalg.qr(rng.normal(size=(3, 3)))[0])
        for j, perm in enumerate(permutations(range(3))):
            a = q if j % 2 else -q
            reordered = evaluate(x[list(perm)] @ a)
            record("O3_and_permutation", reordered - result[[0, *[k + 1 for k in perm]]] @ a)
    require(all(e < (2e-6 if k == "fd" else 2e-10) for k, e in errors.items()), str(errors))
    print(errors)
    print(
        save(
            out,
            dict(
                program=digest(__file__),
                implementation=digest(u.__file__),
                header=digest(overlay.HEADER),
                panel=umbrella_qm.PANEL,
                examples=len(items),
                derivatives=len(items) * 108,
                transforms=6 * len(items),
                errors=errors,
            ),
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "src", "out"):
        cli.add_argument(key, type=Path)
    compare(**vars(cli.parse_args()))
