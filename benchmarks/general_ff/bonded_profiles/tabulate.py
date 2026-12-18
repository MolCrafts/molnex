"""Translate a connected graph to explicit, per-instance classical force-field terms."""

from __future__ import annotations

import re
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from bonded_profiles import mixture, models, render, vdw
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from chemistry import explicit_smiles
from field_response.common import digest, read, require

VERSION = "molnex.classical.1"
ID = re.compile("[A-Za-z0-9_.+-]{1,96}")


def mapped(s):
    """Add explicit H to an unmapped SMILES, retaining input heavy-atom order."""
    smiles = explicit_smiles(s)
    models.parse(smiles)
    return smiles


def rows(group, coeff):
    return [
        [(path + 1).tolist(), v.tolist()]
        for path, v in zip(group.index, coeff[group.owner], strict=True)
    ]


def terms(g, c, profile):
    b, a, t, plane = h.split(g, c, profile)
    r0, d = h.equilibrium(g.bond, b, profile.morse)
    theta, k = h.equilibrium(g.angle, a, False)
    require(
        np.all((r0 > 0) & (r0 < 4)) and np.all((theta > 0) & (theta <= np.pi + 1e-10)),
        "Invalid equilibrium",
    )
    v = (
        np.column_stack([d, g.bond.seed[:, 2], r0])
        if profile.morse
        else np.column_stack([d, r0])
    )
    return dict(
        bond=rows(g.bond, v),
        angle=rows(g.angle, np.column_stack([k, np.rad2deg(theta)])),
        proper=rows(g.proper, t),
        improper=rows(g.improper, plane / 3),
    )


def project(g, c, profile, geo, opts, calibration=None):
    target, y, diagnostics = p.project(g, c, profile, geo, opts)
    if calibration is not None:
        require(profile != h.INTERNAL, "Internal parameters never use input conformations")
        ref = h.evaluate(g, calibration, c)
        y = p.refine(target, calibration, y, profile, ref)
        diagnostics["calibration_frames"] = len(calibration)
        diagnostics["calibration_in_sample_E_F_Fvec_joint"] = p.metrics(
            ref, h.evaluate(target, calibration, y, profile)
        ).tolist()
    return target, y, diagnostics


def templates(mols, profile, support):
    result = {}
    for name, (smiles, g, c, proof) in mols.items():
        labels = [vdw.NAMES[k] for k in g.types]
        unfit = sorted({s for s in labels if not support[s]})
        frame = mp.Frame({"atoms": {"atomic_number": g.z}})
        mp.Element.fill_masses(frame)
        atoms = mp.Atomistic.from_frame(frame)
        result[name] = dict(
            smiles=smiles,
            z=g.z.tolist(),
            charge_e=g.charge.tolist(),
            covalent_A=atoms.covalent_radii().tolist(),
            mass=frame["atoms"]["mass"].tolist(),
            lj_type=labels,
            sigma_A=g.sigma.tolist(),
            epsilon_kcal=g.well.tolist(),
            uncalibrated_lj=unfit,
            one_four=int(g.onefour.sum()),
            projection=proof,
            **terms(g, c, profile),
        )
    return result


def calibration_frames(row, frames):
    """Reject invalid coordinates before fitting, including atom order and unit mistakes."""
    require(
        isinstance(frames, list) and len(frames) >= 2, "Supply two or more calibration frames"
    )
    xyz = np.asarray(frames)
    require(
        xyz.dtype.kind in "iuf"
        and xyz.shape == (len(frames), len(row["z"]), 3)
        and np.isfinite(xyz).all(),
        "Expected finite coordinates in angstrom in atom map order",
    )
    for frame in frames:
        atoms = [[i, z, *r] for i, (z, r) in enumerate(zip(row["z"], frame, strict=True), 1)]
        render.geometry(row, dict(template="calibration", atoms=atoms))
    return xyz.astype(float, copy=False)


def assemble(request, nets, weights, tables, key, settings, calibration=None):
    require(
        set(request) == {"templates"}
        and type(request["templates"]) is dict
        and request["templates"],
        "Expected templates object",
    )
    names = sorted(request["templates"])
    require(all(ID.fullmatch(k) for k in names), "Invalid template name")
    values = [mapped(request["templates"][k]) for k in names]
    table, geo, support = tables
    profile = h.PROFILES[key]
    opts = p.Settings() if key == "internal" else p.Settings(**settings[key])
    if calibration is not None:
        require(
            isinstance(calibration, dict) and set(calibration) == set(names),
            "Calibration names",
        )
    result = {}
    for name, smiles, (_, g) in zip(
        names, values, models.graphs(values, weights, table), strict=True
    ):
        c = models.predict(nets, g)
        x = None
        if calibration is not None:
            row = templates({name: (smiles, g, c, {})}, h.INTERNAL, support)[name]
            x = calibration_frames(row, calibration[name])
        target, y, proof = project(g, c, profile, geo, opts, x)
        result[name] = (smiles, target, y, proof)
    data = dict(
        schema=VERSION,
        profile=key,
        units=["kcal/mol", "angstrom", "e", "degree"],
        scale14=[profile.lj14, profile.coul14],
        mix_sigma=profile.mix,
        mix_epsilon="geometric",
        templates=templates(result, profile, support),
    )
    return data, result


def export(request, weights, folder, key, calibration=None, *, readout="spice"):
    torch.set_num_threads(1)
    folder = Path(folder)
    require(readout in ("spice", "joint"), "Invalid readout")
    path = folder / ("settings.json" if readout == "spice" else "joint.json")
    proof = read(path)
    nets = mixture.networks(folder, proof)
    data, _ = assemble(
        request,
        nets,
        weights,
        models.pair_tables(folder / "contact.json"),
        key,
        proof["settings"],
        calibration,
    )
    data["source"] = digest(path)
    return data
