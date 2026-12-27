"""Finite work of fixed amplitude coefficients under local and homogeneous displacements."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_graph_work as work
import native_nitrogen_axis as check
from field_response import common as c
from native_rank.validation import peak
from native_scans import table
from nitrogen_axis import encode
from pyramidal import atoms, geometry, rigid

TAGS = ("amide-1-6-7-8", "conjugated-1-6-7-8-14", "amine-1-5-7-8")
STEP = 1.0e-5


def flatten(x, site):
    _, a, b, u, v = site
    n = geometry.directions(torch.from_numpy(x), [site]).normal[0].numpy()
    delta = x[[u, v]] - x[a]
    height = np.linalg.norm(delta, axis=1)
    plane = delta - (delta @ n)[:, None] * n[None]
    y = x.copy()
    y[[u, v]] = x[a] + plane * (height / np.linalg.norm(plane, axis=1))[:, None]
    c.require(
        abs(geometry.directions(torch.from_numpy(y), [site]).projection.item()) < 1.0e-12,
        "Not coplanar",
    )
    return y


def directions(x):
    out = list(np.eye(x.size).reshape(x.size, *x.shape))
    rel = x - x.mean(0)
    for a, b in work.COMPONENTS:
        d = np.zeros_like(x)
        d[:, a] += 0.5 * rel[:, b]
        d[:, b] += 0.5 * rel[:, a]
        out.append(d)
    return np.asarray(out)


def probes(d):
    rng = np.random.default_rng(119137)
    x = np.array(d["initial"])
    (site,) = d["source"][0]["sites"]
    p = x + rng.uniform(-0.02, 0.02, x.shape)
    n = geometry.directions(torch.from_numpy(p), [site]).normal[0].numpy()
    coplanar = flatten(p, site)
    poses = []
    chosen = []
    for state in (p, coplanar):
        chosen.append(len(poses))
        poses.append(state)
        v = directions(state)
        poses.extend(state + STEP * np.stack([v, -v], axis=1).reshape(-1, *x.shape))
    # Perturb the normal height continuously and independently of frame sign.
    trace = []
    for h in (-0.27, -0.08, -0.001, 0.0, 0.001, 0.08, 0.27):
        trial = coplanar.copy()
        trial[list(site[3:])] += h * n
        trace.append(len(poses))
        poses.append(trial)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    move = np.array([0.7, -0.3, 0.2])
    poses.extend([p @ q + move, -p @ q + move])
    return np.asarray(poses), chosen, trace, q


def inputs(files, positions):
    out = dict(files)
    s = out["system.in"]
    c.require(
        s.count("run 0\n") == 1
        and s.count("thermo_style custom") == 1
        and s.count("c_parts[5]\n") == 1,
        "Unrecognized script",
    )
    s = s.replace(
        "thermo_style custom", "compute stress all pressure NULL virial\nthermo_style custom"
    )
    s = s.replace(
        "c_parts[5]\n",
        "c_parts[5] vol " + " ".join(f"c_stress[{i}]" for i in range(1, 7)) + "\n",
    )
    out["system.in"] = s.replace("run 0\n", "rerun poses.dump dump x y z box no\n")
    sections = None
    if "mpole/mnx153" in s:
        from axis_balance.umbrella_codec import SECTIONS

        sections = SECTIONS
    elif "mpole/mnx129" in s:
        from deformation_native.codec import SECTIONS

        sections = SECTIONS
    box = table.bounds(files["system.data"], atom_sections=sections)
    out["poses.dump"] = table.dump(positions, box)
    return out


def native(exe, path, files, poses):
    path.mkdir()
    hashes = check.write(path / "input", inputs(files, poses))
    text, proof = check.runner.engine_case(
        exe, path / "input", path / "output", hashes, len(poses)
    )
    return work.decode(path / "output", text, poses), dict(files=hashes, proof=proof)


def verify(d, data, centers, trace, q):
    x, f, t, w = data
    rel = x - x.mean(axis=1, keepdims=True)
    m = np.einsum("kni,knj->kij", rel, f)
    tensor = np.stack([0.5 * (m[:, a, b] + m[:, b, a]) for a, b in work.COMPONENTS], axis=1)
    errors = dict(
        virial=peak(tensor - w),
        total=peak(f.sum(1)),
        torque=peak(np.cross(rel, f).sum(1)),
        rotation=peak(f[0] @ q - f[-2]),
        reflection=peak(-f[0] @ q - f[-1]),
        covariant=peak(t[0, 1] - t[-2:, 1]),
    )
    scalars = []
    for i in centers + trace + [-2, -1]:
        e, force = check.audit.geometric(d, x[[i]])
        scalars.append((peak(e - t[i, 1]), peak(force - f[i])))
    errors.update(energy=max(v[0] for v in scalars), force=max(v[1] for v in scalars))
    for k, index in zip(("bent", "plane"), centers, strict=True):
        count = x[index].size + 6
        series = t[index + 1 : index + 1 + 2 * count, 1]
        derivative = -(series[::2] - series[1::2]) / (2.0 * STEP)
        errors[k + "_atoms"] = peak(f[index].ravel() - derivative[:-6])
        errors[k + "_strain"] = peak(w[index] - derivative[-6:])
    c.require(
        all(v < (1.0e-5 if k == "energy" else 1.0e-4) for k, v in errors.items()),
        ("Derivative failed", errors),
    )
    return errors


def both(folder, book, rank):
    first, files = encode.get(folder, book, TAGS[1] + f"-r{rank}-on")
    second, _ = encode.get(folder, book, TAGS[2] + f"-r{rank}-on")
    a = first["source"][0]
    b = second["source"][0]
    x = np.array(first["initial"])[: len(a["z"])]
    y = np.array(second["initial"])[: len(b["z"])]
    y[:, 2] += x[:, 2].max() - y[:, 2].min() + 2.85
    xyz = np.concatenate([x, y])
    tables = dict(left=rigid.place(a, x), right=rigid.place(b, y))
    d = dict(first, molecules=tables, initial=xyz.tolist(), source=[a, b])
    files["system.data"] = atoms.data(tables, xyz, True)
    files["system.prm"] = encode.convert_prm(atoms.permanent(tables), d["source"], xyz)
    c.require(files["system.prm"].count("multipole-mnx-nh2 ") == 2, "Both sides needed")
    return d, files


def run(a):
    torch.set_num_threads(1)
    exe = check.engine(a.build)
    folder, _, book = encode.sources(a.study)
    a.dest.mkdir()
    records = {}
    for rank in (1, 2):
        for tag in (*TAGS, "both"):
            key = tag + f"-r{rank}-on"
            d, files = (
                both(folder, book, rank) if tag == "both" else encode.get(folder, book, key)
            )
            poses, indices, trace, q = probes(d)
            data, proof = native(exe, a.dest / key, files, poses)
            errors = verify(d, data, indices, trace, q)
            amplitude = None
            frame_count = len(poses)
            if tag != "both":
                plane = indices[1]
                off, old = encode.get(folder, book, tag + f"-r{rank}-off")
                null, control = native(exe, a.dest / (key + "-control"), old, poses[[plane]])
                constant = abs(null[2][0, 1] - data[2][plane, 1])
                response = peak(null[1][0] - data[1][plane])
                c.require(
                    constant < 1.0e-9 and response > 1.0e-6,
                    ("Missing amplitude work", constant, response),
                )
                amplitude = dict(energy=float(constant), force=response, control=control)
                frame_count += 1
            records[key] = dict(**proof, errors=errors, n=frame_count, amplitude=amplitude)
            print(
                key, frame_count, max(errors.values()), amplitude["force"] if amplitude else "-"
            )
    largest = {k: max(v["errors"][k] for v in records.values()) for k in errors}
    print(largest)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                program=c.digest(__file__),
                reader=c.digest(work.__file__),
                build=check.BUILD,
                records=records,
                maximum=largest,
                step=STEP,
                frames=sum(v["n"] for v in records.values()),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "build", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
