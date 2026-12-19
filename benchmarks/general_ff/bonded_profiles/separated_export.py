"""Build an optional pose-calibrated harmonic table with separated nonbonded corrections."""

from __future__ import annotations

from pathlib import Path

import torch

from bonded_profiles import moment_export, separated, tabulate
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from field_response.common import digest, read, require

SELECTION = "47b4236bdb387dc9b793d03662e8494b0611d335a69b6ad78afc29178b577e94"
SELECTION_SOLVER = "6705c9ce1664bec095af9ca657d55e51a7c807ced736eb6e14b4f8f3e702111f"
REPLAY_SOLVER = "2aa64aba4a646adcf2d4baf427ac008045a7eb5ececd0bbc9caa2485d66a3a55"


def load(folder, readout):
    settings = read(folder / "separated.json", SELECTION)
    require(
        settings["source"]["parent"] == moment_export.SELECTION
        and settings["source"]["solver"] == SELECTION_SOLVER
        and digest(separated.__file__) == REPLAY_SOLVER,
        "Incompatible separated projection",
    )
    return moment_export.load(folder, readout), separated.Rule(**settings["rule"])


def assemble(request, weights, loaded, key, calibration):
    require(
        key in ("gaff2", "opls-aa") and isinstance(calibration, dict),
        "Separated projection requires a harmonic profile and calibration coordinates",
    )
    (nets, settings, tables, net, _, stamp), rule = loaded
    data, internal = tabulate.assemble(request, nets, weights, tables, "internal", settings)
    require(
        set(calibration) == set(internal), "Supply a calibration ensemble for every template"
    )
    profile = h.PROFILES[key]
    opts = p.Settings(**settings[key])
    converted = {}
    for name, (smiles, g, c, _) in internal.items():
        x = tabulate.calibration_frames(data["templates"][name], calibration[name])
        target, y, proof = separated.project(g, c, profile, tables[1], opts, net, rule, x)
        converted[name] = (smiles, target, y, proof)
    data.update(
        profile=key,
        scale14=[profile.lj14, profile.coul14],
        mix_sigma=profile.mix,
        templates=tabulate.templates(converted, profile, tables[2]),
        source=stamp,
        moment_source=moment_export.SELECTION,
        separated_source=SELECTION,
    )
    return data, converted


def export(request, weights, folder, key, calibration=None, *, readout="spice"):
    torch.set_num_threads(1)
    return assemble(request, weights, load(Path(folder), readout), key, calibration)[0]
