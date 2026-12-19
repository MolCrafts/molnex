"""Optional harmonic projection of an unchanged, authenticated internal topology table."""

from __future__ import annotations

from pathlib import Path

import torch

from bonded_profiles import bond_moments, mixture, models, moment_projection, tabulate
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from field_response.common import digest, read, require

SELECTION = "c55f03b62f91f733330e59997d5fba2c684729401f206d888f1bdcf1bdf536f4"
# Keep the method that produced the frozen rules separate from the MolPy replay.
SELECTION_METHOD = "dbdfedcc639f84821b975775b771754c1b999e298e8469d605a9c7d08bd6562b"
REPLAY_METHOD = "52caeb6f501c554879106393d766011d2a324a3a7e695520916ca0c8e504dc51"
READOUT = {"spice": "settings.json", "joint": "joint.json"}


def load(folder, readout):
    require(readout in READOUT, "Unknown source readout")
    path = folder / READOUT[readout]
    choice = read(folder / "moments.json", SELECTION)
    src = choice["source"]
    require(
        src["method"] == SELECTION_METHOD
        and digest(moment_projection.__file__) == REPLAY_METHOD
        and choice["quadrature"] < 1e-10,
        "Unexpected conversion algorithm",
    )
    net = bond_moments.restore(folder / "moments.pt", src["weights"])
    params = read(path)
    nets = mixture.networks(folder, params)
    tables = models.pair_tables(folder / "contact.json")
    return nets, params["settings"], tables, net, choice["rules"], digest(path)


def assemble(request, weights, loaded, key, calibration=None):
    require(key in ("gaff2", "opls-aa"), "Moments require --profile gaff2 or opls-aa")
    nets, settings, tables, net, rules, stamp = loaded
    data, internal = tabulate.assemble(request, nets, weights, tables, "internal", settings)
    if calibration is not None:
        require(
            isinstance(calibration, dict) and set(calibration) == set(internal),
            "Calibration names",
        )
    profile = h.PROFILES[key]
    opts = p.Settings(**settings[key])
    converted = {}
    for name, (s, g, c, _) in internal.items():
        x = (
            None
            if calibration is None
            else tabulate.calibration_frames(data["templates"][name], calibration[name])
        )
        target, y, proof = moment_projection.project(
            g, c, profile, tables[1], opts, net, rules, x
        )
        converted[name] = (s, target, y, proof)
    data.update(
        profile=key,
        scale14=[profile.lj14, profile.coul14],
        mix_sigma=profile.mix,
        templates=tabulate.templates(converted, profile, tables[2]),
        source=stamp,
        moment_source=SELECTION,
    )
    return data, converted


def export(request, weights, folder, key, calibration=None, *, readout="spice"):
    torch.set_num_threads(1)
    return assemble(request, weights, load(Path(folder), readout), key, calibration)[0]
