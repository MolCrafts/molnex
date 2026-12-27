"""Cross-check 34, 51 and 38 arrays and build the offline native water comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from liquid_check import structure as st
from liquid_check import system
from nonbonded.identity import digest, read
from water_control import analysis, control

SEEDS = system.SEEDS
MODES = system.MODELS
SOURCES = Path(__file__).resolve().parent
FIELDS = (
    "temperature_K",
    "pressure_atm",
    "raw_atm",
    "raw_minus_com_atm",
    "potential_kcal_mol",
    "hvap_kcal_mol",
    "peak_A",
    "height",
    "neighbors_3_3",
    "Smin",
    "oxygen_msd_4ps_A2",
    "minimum_A",
    "samples",
    "frames",
)


def one_run(source, proof, mode, seed, archive, short):
    label = f"{mode}-{seed}"
    if short:
        return {k: archive[label + "_" + k] for k in ("thermo", "counts", "wave", "minimum", "msd")}
    f = source / "records" / (label + ".npz")
    if digest(f) != proof["metadata"][label]["arrays"]:
        raise ValueError("Changed arrays")
    with np.load(f, allow_pickle=False) as a:
        return dict(a)


def verify(rows, curve, summary, begin, end, nblocks):
    """Recalculate every time block, RDF and aggregate without using rounded numbers."""
    for a in rows:
        t = a["thermo"]
        if t.shape != (end // 64 + 1, 17) or a["counts"].shape != ((end - begin) // 256, 600):
            raise ValueError("Missing rows")
        np.testing.assert_array_equal(t[:, 0], np.arange(0, end + 1, 64))
        if not all(np.isfinite(v).all() for v in a.values()):
            raise ValueError("Incomplete arrays")
    rc = st.rdf(np.concatenate([q["counts"] for q in rows]))
    np.testing.assert_allclose(rc, curve, rtol=0, atol=1e-12)
    peak = {}
    for name, data in summary.items():
        if name == "all":
            l, r = 0, nblocks
        elif name in ("first", "last"):
            l, r = (0, nblocks // 2) if name == "first" else (nblocks // 2, nblocks)
        elif name.startswith("block_"):
            r = int(name[6:])
            l = r - 1
        else:
            raise ValueError(name)
        cols = []
        for k in ("thermo", "counts", "wave", "minimum", "msd"):
            pieces = []
            for a in rows:
                v = a[k][1 + begin // 64 :] if k == "thermo" else a[k]
                n, rem = divmod(len(v), nblocks)
                if rem:
                    raise ValueError("Partial block")
                pieces.append(v[l * n : r * n])
            cols.append(np.concatenate(pieces))
        obs = st.summary(*cols)
        for k, v in obs.items():
            if k != "minus_reference":
                np.testing.assert_allclose(v, data[k], rtol=0, atol=2e-10)
        peak[name] = {field: data[field] for field in FIELDS}
    if set(peak) != {"all", "first", "last", *[f"block_{i + 1:02}" for i in range(nblocks)]}:
        raise ValueError("Incomplete interval")
    return dict(
        summary=peak,
        rdf=rc.tolist(),
        startup=[
            dict(
                maximum=float(np.max(a["thermo"][:, 1])),
                step=int(a["thermo"][np.argmax(a["thermo"][:, 1]), 0]),
            )
            for a in rows
        ],
    )


def read_section(source, proof, modes, short, raw):
    begin, end, n = (32768, 65536, 8) if short else (65536, 262144, 12)
    file = source / "records" / ("matched.npz" if short else "rdf.npz")
    if (
        proof["reference"] != st.REF
        or digest(file) != proof["records" if short else "curves"]
        or set(proof["average"]) != set(modes)
    ):
        raise ValueError("Record mismatch")
    if set(proof["items"]) != {f"{m}-{s}" for m in modes for s in SEEDS}:
        raise ValueError("Missing seeds")
    all_series = {}
    with np.load(file, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["radius_A"], st.MID)
        for m in modes:
            parts = []
            results = {}
            suffix = "_rdf" if short else ""
            for seed in SEEDS:
                key = f"{m}-{seed}"
                row = one_run(source, proof, m, seed, f, short)
                parts.append(row)
                results[str(seed)] = verify(
                    [row], f[key + suffix], proof["items"][key], begin, end, n
                )
                for t in row["thermo"]:
                    raw.append(
                        (
                            "short" if short else "long",
                            m,
                            seed,
                            int(t[0]),
                            int(t[0] > begin),
                            *t[[1, 14, 5, 3]],
                        )
                    )
            results["all"] = verify(parts, f[m + suffix], proof["average"][m], begin, end, n)
            all_series[m] = results
    return dict(start=begin, end=end, blocks=n, series=all_series)


def table(headers, rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(headers)
    w.writerows(rows)
    return out.getvalue().encode()


def write_result(base, output, extra=None, side=None, matched=None, other=None):
    primary = read(base / "evidence/liquid.json", control.SOURCE)
    raw = []
    sections = {"long": read_section(base, primary, MODES, False, raw)}
    sources = {"34": control.SOURCE}
    diffs = {}
    if bool(extra) != bool(side) or bool(matched) != bool(other):
        raise ValueError("Both a path and a digest are required")
    if extra:
        ex = read(extra / "evidence/liquid.json", side)
        if (
            ex["source"] != control.SOURCE
            or ex["preflight"] != analysis.CHECK
            or ex["program"] != digest(Path(analysis.__file__))
        ):
            raise ValueError("Unverified controls")
        rows = read_section(extra, ex, control.MODELS, False, raw)
        merged = sections["long"]["series"]
        merged.update(rows["series"])
        for key in ("all", *map(str, SEEDS)):
            diffs[key] = analysis.contrasts(
                {k: v[key]["summary"]["all"] for k, v in merged.items()}
            )
            if diffs[key] != (ex["differences"]["all"] if key == "all" else ex["seeds"][key]):
                raise ValueError("Swapped control mismatch")
        sources["51"] = side
    if matched:
        full = read(matched / "evidence/matched.json", other)
        if (
            full["static_long"] != control.SOURCE
            or [full[k] for k in ("start_exclusive", "end_inclusive", "block")]
            != [32768, 65536, 4096]
            or full["seeds"] != list(SEEDS)
        ):
            raise ValueError("Unmatched interval")
        sections["short"] = read_section(matched, full, (*MODES, "mutual"), True, raw)
        sources["38"] = other
        for m in MODES:
            for seed in SEEDS:
                key = f"{m}-{seed}"
                with (
                    np.load(base / "records" / (key + ".npz"), allow_pickle=False) as a,
                    np.load(matched / "records/matched.npz", allow_pickle=False) as b,
                ):
                    np.testing.assert_array_equal(a["thermo"][:1025], b[key + "_thermo"])
    payload = dict(
        reference=st.REF, seeds=SEEDS, sections=sections, sources=sources, contrasts=diffs
    )
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    output.mkdir()
    page = (SOURCES / "view.html").read_text()
    for name, content in (
        ("CSS", (SOURCES / "view.css").read_text()),
        ("SCRIPT", (SOURCES / "view.js").read_text()),
        ("JSON", data),
    ):
        if page.count("@@" + name + "@@") != 1:
            raise ValueError("Missing page marker")
        page = page.replace("@@" + name + "@@", content)
    file = output / "water.html"
    file.write_text(page, encoding="utf-8")
    metrics = []
    curves = []
    for window, values in sections.items():
        for approach, rows in values["series"].items():
            for key, val in rows.items():
                for stat, x in val["summary"].items():
                    metrics.append((window, approach, key, stat, *[x[k] for k in FIELDS]))
                for mid, v in zip(st.MID, val["rdf"], strict=True):
                    curves.append((window, approach, key, f"{mid:.2f}", v))
    heading = ("window", "model", "seed")
    files = {
        "water.html": file.read_bytes(),
        "water.json": (data + "\n").encode(),
        "curves.csv": table((*heading, "radius_A", "g_OO"), curves),
        "summary.csv": table((*heading, "interval", *FIELDS), metrics),
        "thermo.csv": table(
            (
                *heading,
                "step",
                "kept",
                "temperature_K",
                "molecular_atm",
                "raw_atm",
                "box_potential_kcal_mol",
            ),
            raw,
        ),
    }
    if diffs:
        files["swaps.csv"] = table(
            ("seed", "property", "change", "difference"),
            [
                (seed, p, k, v)
                for seed, vals in diffs.items()
                for p, d in vals.items()
                for k, v in d.items()
            ],
        )
    files["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(files.items())
    ).encode()
    z = output / "water.zip"
    with zipfile.ZipFile(z, "x") as a:
        for name, v in sorted(files.items()):
            a.writestr(
                zipfile.ZipInfo(name, (2026, 12, 14, 2, 0, 0)),
                v,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(z) as a:
        if a.testzip() or any(a.read(k) != v for k, v in files.items()):
            raise ValueError("Damaged export")
    print(len(metrics), len(curves), len(raw), digest(file), digest(z))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "output"):
        p.add_argument(arg, type=Path)
    for name in ("extra", "matched"):
        p.add_argument("--" + name, type=Path)
    for name in ("side", "other"):
        p.add_argument("--" + name)
    write_result(**vars(p.parse_args()))
