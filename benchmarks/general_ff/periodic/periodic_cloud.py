"""Export a periodic GAFF2-style example with optional static penetration tables.

Input dialect: orthogonal real-unit full-style data with type labels, harmonic
bonded terms, LJ + long-range Coulomb, arithmetic mixing and AMBER 1-4 rules.
No neural inference occurs inside the native engine.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import re
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from pair_panel import digest, read, write
from spherical import GRID

from export_lammps import apply_templates
from native_tables import frames
from overlay import FULL_PROFILE, patch, read_system
from parameterize import deck_files, expand
from predict import load_model
from short_table import COUL14, CUTOFF, INNER, LENGTH, REAL, TAPER, table

PARENT = "dfb7eb9dba28ca47025874c2dea3e5cb7c5c18752d48ddbaafa2f462bd1e2659"
PAIR = "lj/cut/coul/long"
COMPACT_LENGTH = 2049


def choice(spec):
    if (
        not isinstance(spec, dict)
        or spec.get("mode") != "direct"
        or spec.get("profile") != FULL_PROFILE
    ):
        raise ValueError("Need the direct fixed-topology physical charge profile")
    args = spec.copy()
    flags = args.pop("electrostatics", None)
    if (
        args.pop("interactions", None) != ["electrostatics"]
        or not isinstance(flags, dict)
        or set(flags) != {"permanent_rank", "polarization", "penetration"}
        or flags["polarization"] is not False
        or type(flags["permanent_rank"]) is not int
        or flags["permanent_rank"] != 0
        or type(flags["penetration"]) is not bool
        or type(args.get("net_charge")) is not int
        or args.get("net_charge") != 0
    ):
        raise ValueError(
            "Only a neutral cell with rank 0 and optional penetration is supported"
        )
    return flags["penetration"], args


class PhysicalSites:
    """One evaluation per unique mapped graph, preserving the charge assembler's order."""

    def __init__(self, model, cloud):
        self.net = model
        self.cloud = cloud
        self.tables = []

    @torch.inference_mode()
    def __call__(self, g):
        if self.cloud:
            raw = self.net(g)
            q = raw["charge"]
            core = q + raw["valence"]
            k = (
                raw["shell_inverse_width"]
                .gather(1, self.net.slots[g["z"]][:, None] - 1)
                .flatten()
            )
            grid = torch.round(k / GRID) * GRID
            if not (
                torch.isfinite(core).all()
                and torch.isfinite(grid).all()
                and (core > 0).all()
                and (raw["valence"] > 0).all()
                and (grid > 0).all()
            ):
                raise ValueError("Nonphysical valence table")
            sites = [
                dict(q_e=a, core_e=b, k_inv_A=c)
                for a, b, c in zip(q.tolist(), core.tolist(), grid.tolist(), strict=True)
            ]
        else:
            q = self.net.direct(g)
            sites = [dict(q_e=a) for a in q.tolist()]
        equivalents = {}
        for group, site in zip(g["equivalent"].tolist(), sites, strict=True):
            if equivalents.setdefault(group, site) != site:
                raise ValueError("Inconsistent equivalent sites")
        self.tables.append(sites)
        return q


def nonempty(raw):
    return [
        t.split() for line in raw.decode().splitlines() if (t := line.partition("#")[0].strip())
    ]


class Input:
    def __init__(self, folder):
        self.files = deck_files(folder)
        self.raw = (folder / "system.data").read_bytes()
        self.frame = mp.io.read_lammps_data(self.raw, atom_style="full")
        a = self.frame["atoms"]
        counts = frames.counts(self.frame)
        self.n = counts["atoms"]
        self.nt = counts["atom_types"]
        if (
            self.nt <= 0
            or self.n < self.nt
            or len(a["id"]) != self.n
            or not np.array_equal(np.sort(a["id"]), np.arange(1, self.n + 1))
            or not {"mass", "type", "type_id", "mol_id", "charge"} <= set(a.keys())
        ):
            raise ValueError("Invalid atom counts, labels or site identities")
        cell = self.frame.box
        if (
            cell is None
            or not np.isfinite(cell.matrix).all()
            or not np.isfinite(cell.origin).all()
            or not np.array_equal(cell.matrix, np.diag(np.diag(cell.matrix)))
            or np.min(np.diag(cell.matrix)) <= 2 * CUTOFF
            or "lammps_coeffs_text" in self.frame.meta
            or self.frame.meta.get("lammps_units", "real") != "real"
        ):
            raise ValueError("Require an orthogonal real-unit box and external coefficients")
        self.box = np.column_stack((cell.origin, cell.origin + np.diag(cell.matrix))).tolist()
        frames.sites(self.frame, images="ix" in a)
        self.names = {}
        masses = {}
        for id_, label, mass in zip(
            a["type_id"].tolist(), a["type"].tolist(), a["mass"].tolist(), strict=True
        ):
            if (
                self.names.setdefault(id_, label) != label
                or not math.isfinite(mass)
                or mass <= 0
                or masses.setdefault(id_, mass) != mass
            ):
                raise ValueError("Ambiguous type or mass")
        if len(set(self.names.values())) != self.nt or set(self.names) != set(
            range(1, self.nt + 1)
        ):
            raise ValueError("Duplicate or unused type")
        self._parse()

    def _parse(self):
        hdr = nonempty(self.files["system.in.init"])
        body = nonempty(self.files["system.in"])
        lines = self.files["system.in.settings"].decode()
        part, sep, tail = lines.partition("bond_style ")
        rows = nonempty(part.encode())
        self.bonded = sep + tail
        if not sep or any(
            t[0]
            not in (
                "bond_style",
                "bond_coeff",
                "angle_style",
                "angle_coeff",
                "dihedral_style",
                "dihedral_coeff",
                "improper_style",
                "improper_coeff",
            )
            for t in nonempty(self.bonded.encode())
        ):
            raise ValueError("Non-bonded or unknown terms in inherited tail")
        if (
            len(body) != 9
            or len(hdr) != 4
            or hdr[:3]
            != [["units", "real"], ["atom_style", "full"], ["boundary", "p", "p", "p"]]
            or hdr[3][0] != "neighbor"
            or len(body[3]) != 2
            or body[3][0] != "dielectric"
            or body[4] != ["pair_modify", "shift", "yes", "table", "0"]
            or body[5] != ["kspace_style", "ewald", "1e-7"]
            or body[6:]
            != [
                ["thermo_style", "custom", "step", "atoms", "pe", "ecoul", "elong"],
                ["thermo_modify", "norm", "no", "format", "float", "%.17g"],
                ["run", "0"],
            ]
        ):
            raise ValueError("Expected the periodic single-point input profile")
        self.dielectric = float(body[3][1])
        if not np.isfinite(self.dielectric) or self.dielectric <= 0:
            raise ValueError("Invalid dielectric")
        if (
            len(rows) != 3 + self.nt
            or rows[1] != ["pair_style", PAIR, "10"]
            or rows[2] != ["pair_modify", "mix", "arithmetic"]
            or len(rows[0]) != 9
            or rows[0][:2] != ["special_bonds", "lj"]
            or rows[0][5] != "coul"
            or list(map(float, rows[0][2:5] + rows[0][6:9]))
            != [0.0, 0.0, 0.5, 0.0, 0.0, COUL14]
        ):
            raise ValueError("Expected arithmetic LJ mixing and AMBER 1-4 exclusions")
        self.special = " ".join(rows[0])
        self.lj = {}
        for r in rows[3:]:
            if len(r) != 5 or r[0] != "pair_coeff" or r[1] != r[2] or r[1] in self.lj:
                raise ValueError("Expected one unmixed term per original type")
            coeff = tuple(map(float, r[3:]))
            if not np.isfinite(coeff).all() or min(coeff) <= 0:
                raise ValueError("Invalid LJ parameters")
            self.lj[r[1]] = coeff
        if set(self.lj) != set(self.names.values()):
            raise ValueError("LJ parameter set incomplete")

    def split(self, mapping, params):
        types = {}
        frame = self.frame.copy()
        atoms = frame["atoms"]
        sites = {}
        kinds = []
        charges = []
        for atom, original in zip(atoms["id"].tolist(), atoms["type_id"].tolist(), strict=True):
            bind = mapping["atoms"][str(atom)]
            v = params[bind["template"]][bind["site"]]
            spec = (original, v["q_e"], v["core_e"], v["k_inv_A"])
            k = types.setdefault(spec, len(types) + 1)
            sigma = self.names[original]
            eps, rad = self.lj[sigma]
            sites[k] = dict(**v, base=original, label=sigma, epsilon=eps, sigma=rad)
            kinds.append(k)
            charges.append(v["q_e"])
        del atoms["type"]
        atoms["type_id"] = np.asarray(kinds, dtype=np.uint64)
        atoms["charge"] = np.asarray(charges, dtype=np.float64)
        for key in ("atom_type_labels", "lammps_type_masses", "lammps_counts"):
            if key in frame.meta:
                del frame.meta[key]
        labels = {"atoms": [f"cloud{k}" for k in sites]}
        return frames.encode(frame, amoeba=False, type_labels=labels), sites

    def settings(self, sites, target, cloud, *, length=LENGTH):
        active = cloud
        if length not in (LENGTH, COMPACT_LENGTH) or not active and length != LENGTH:
            raise ValueError("Unsupported native spline grid")
        style = f"hybrid/overlay {PAIR} 10 table spline {length}" if active else f"{PAIR} 10"
        commands = [self.special, f"pair_style {style}"]
        if active:
            commands.append(f"pair_modify pair table special lj 0 0 {COUL14:.17g}")
            (target / "tables").mkdir()
        records = []
        for i, j in itertools.combinations_with_replacement(sites, 2):
            a, b = sites[i], sites[j]
            eps = math.sqrt(a["epsilon"] * b["epsilon"])
            radius = (a["sigma"] + b["sigma"]) / 2
            suffix = PAIR + " " if active else ""
            commands.append(f"pair_coeff {i} {j} {suffix}{eps:.17g} {radius:.17g}")
            record = dict(i=i, j=j, epsilon=eps, sigma=radius)
            if active:
                name = f"tables/{i}-{j}.table"
                n = table(target / name, a, b, self.dielectric)
                record.update(file=name, knots=n)
                commands.append(f"pair_coeff {i} {j} table {name} CLOUD")
            records.append(record)
        (target / "system.in.settings").write_text("\n".join(commands) + "\n\n" + self.bonded)
        text = self.files["system.in"].decode()
        if active:
            text, count = re.subn(
                r"(?m)^[ \t]*pair_modify[ \t]+shift[ \t]+yes[ \t]+table[ \t]+0(?=[ \t]*(?:#|$))",
                f"pair_modify pair {PAIR} shift yes table 0",
                text,
            )
            if count != 1:
                raise ValueError("Expected exactly one LJ shift declaration")
        (target / "system.in").write_text(text)
        (target / "system.in.init").write_bytes(self.files["system.in.init"])
        return records


def verify(source, data, expected, sites):
    original = mp.io.read_lammps_data(source, atom_style="full")
    back = mp.io.read_lammps_data(data, atom_style="full")
    for name in original.keys():
        if name not in back.keys():
            raise ValueError("Lost data section")
        if name != "atoms":
            if name in {"bonds", "angles", "dihedrals", "impropers", "pairs"}:
                for col in original[name].keys():
                    np.testing.assert_array_equal(original[name][col], back[name][col])
            continue
        cols = original[name]
        restored = back[name]
        for col in cols.keys():
            if col == "charge":
                np.testing.assert_array_equal(restored[col], expected)
            elif col == "type" and sites:
                np.testing.assert_array_equal(
                    restored[col], [f"cloud{i}" for i in restored["type_id"]]
                )
                np.testing.assert_array_equal(
                    [sites[int(i)]["label"] for i in restored["type_id"]], cols[col]
                )
            elif col == "type_id" and sites:
                np.testing.assert_array_equal(
                    [sites[int(i)]["base"] for i in restored[col]], cols[col]
                )
            else:
                np.testing.assert_array_equal(restored[col], cols[col])


def export(source, request, parent, dest, *, split_control=False, compact=False):
    if digest(parent) != PARENT:
        raise ValueError("Need the selected B5-all checkpoint")
    net, kind = load_model(parent)
    if kind != "b5":
        raise ValueError("Wrong physical parent")
    return emit(
        source,
        request,
        net,
        dest,
        split_control=split_control,
        compact=compact,
        arm="b5all",
        parent_hash=PARENT,
        subnetwork=None,
    )


def emit(source, request, net, dest, *, split_control, compact, arm, parent_hash, subnetwork):
    """Emit the same native dialect for a verified physical or fixed-charge predictor."""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    active, args = choice(read(request))
    if split_control and not active:
        raise ValueError("A split control requires the cloud request")
    if compact and (not active or split_control):
        raise ValueError("Only the active penetration table has a spline grid")
    length = COMPACT_LENGTH if compact else LENGTH
    deck = Input(source)
    expanded = expand(deck.raw, args)
    frame, req, rows, groups = read_system(deck.raw, expanded)
    collector = PhysicalSites(net, active)
    q, mapping = apply_templates(
        frame, req, collector, rows, groups, prepare=getattr(net, "prepare", None)
    )
    if len(collector.tables) != len(mapping["templates"]):
        raise ValueError("Unexpected number of encoder calls")
    for template, sites in zip(mapping["templates"], collector.tables, strict=True):
        if template["q"] != [v["q_e"] for v in sites]:
            raise ValueError("Template order")
    if active:
        data, sites = deck.split(mapping, collector.tables)
    else:
        data = patch(deck.raw, {k: float(q[v]) for k, v in rows.items()})
        sites = {}
    verify(deck.raw, data, q, sites)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        directory = Path(tmp) / "output"
        directory.mkdir()
        (directory / "system.data").write_bytes(data)
        if active:
            pairs = deck.settings(sites, directory, not split_control, length=length)
        else:
            pairs = []
            for name, raw in deck.files.items():
                (directory / name).write_bytes(raw)
        (directory / "request.json").write_bytes(request.read_bytes())
        write(directory / "mapping.json", mapping)
        write(directory / "sites.json", dict(rows=collector.tables, types=sites, pairs=pairs))
        native = [p for p in directory.rglob("*") if p.is_file() and p.suffix != ".json"]
        summary = dict(
            version=1,
            arm=arm,
            penetration=active and not split_control,
            split_control=split_control,
            offline_shells=active,
            atoms=deck.n,
            molecules=len(mapping["instances"]),
            templates=len(collector.tables),
            charge_sum=float(q.sum()),
            base_types=deck.nt,
            exported_types=len(sites) or deck.nt,
            cross_terms=len(pairs),
            box=deck.box,
            dielectric=deck.dielectric,
            real=REAL,
            cloud_14=COUL14,
            cutoff=CUTOFF,
            inner=INNER if active and not split_control else None,
            taper=TAPER if active and not split_control else None,
            spline_bins=length if active and not split_control else None,
            source=digest(source / "system.data"),
            parent=parent_hash,
            request=digest(request),
            inputs={k: digest(source / k) for k in deck.files},
            engine_files={
                p.relative_to(directory).as_posix(): digest(p) for p in sorted(native)
            },
            mapping=digest(directory / "mapping.json"),
            tables=digest(directory / "sites.json"),
        )
        if subnetwork is not None:
            summary["subnetwork"] = subnetwork
        if hasattr(net, "batches"):
            summary["inference_batches"] = net.batches
        write(directory / "manifest.json", summary)
        os.rename(directory, dest)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "request", "parent", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--split-control", action="store_true")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use the 2049-point spline tested on this mixture",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    r = export(
        args.source,
        args.request,
        args.parent,
        args.dest,
        split_control=args.split_control,
        compact=args.compact,
    )
    print({k: v for k, v in r.items() if not isinstance(v, (dict, list))})
