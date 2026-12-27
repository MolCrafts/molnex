"""Write the explicit mnx153 extension of a nonperiodic permanent-multipole deck."""

from __future__ import annotations

import molpy as mp
import numpy as np

from axis_balance import panel, static, umbrella
from axis_balance.umbrella_panel import SPECIES
from deformation_native import codec
from field_response.common import require
from native_tables import frames

GROUPS = 13
WIDTH = 8
STAR_SECTIONS = {
    f"MNXstar{k}": [f"mnx_star{k}_{j}" for j in range(WIDTH)] for k in range(GROUPS)
}
SECTIONS = {**codec.SECTIONS, **STAR_SECTIONS}


def payload(rows, tables, settings):
    require(isinstance(settings, dict) and settings.keys() <= set(SPECIES), "Unknown species")
    for key, spec in settings.items():
        umbrella.coefficients(spec)
        require(spec["radius"] == panel.SPECIES[key][-1], "Wrong reference distance")
    chunks = []
    first = 1
    for molecule, (row, table) in enumerate(zip(rows, tables, strict=True), 1):
        n = len(row["z"])
        data = np.zeros((n, GROUPS * WIDTH))
        data[:, 0] = 153
        data[:, 1] = first + np.arange(n)
        data[:, 2] = molecule
        ident = static.identity(row)
        if ident is not None and ident[0] in settings:
            key, center, _ = ident
            spec = settings[key]
            static.extract(row)
            require(
                np.all(table.lengths == spec["radius"])
                and np.array_equal(row["q"], table.charges)
                and np.array_equal(row["bonds"], table.bonds),
                "Wrong deformation table",
            )
            data[center, 3] = spec["radius"]
            data[center, 4:] = umbrella.coefficients(spec)
        chunks.append(data)
        first += n
    require(chunks and GROUPS * WIDTH == umbrella.WIDTH + 4, "Incomplete umbrella layout")
    return np.vstack(chunks)


def inject(files, rows, tables, settings):
    """Use the unmodified 129 fields and separate, full-precision 153 sections."""
    payloads = payload(rows, tables, settings)
    deck = codec.inject(files, rows, tables)
    script, data = deck["system.in"], deck["system.data"]
    commands = [s for s in script.splitlines() if s.startswith("read_data system.data ")]
    require(
        len(commands) == 1 and script.count("mpole/mnx129") == 1 and "mnx_star" not in script,
        "Expected one MNX129 deck",
    )
    frame = mp.io.read_lammps_data(
        data.encode(), atom_style="amoeba", atom_sections=codec.SECTIONS
    )
    atoms = frame["atoms"]
    require(
        np.array_equal(atoms["id"], payloads[:, 1])
        and np.array_equal(atoms["mol_id"], payloads[:, 2]),
        "Unexpected umbrella site identities",
    )
    reader = commands[0]
    fixes = []
    for k, (section, columns) in enumerate(STAR_SECTIONS.items()):
        fixes.append(f"fix star{k} all property/atom d2_mnx_star{k} {WIDTH}")
        reader += f' fix star{k} NULL "{section}"'
        values = payloads[:, k * WIDTH : (k + 1) * WIDTH]
        for field, col in zip(columns, values.T, strict=True):
            atoms[field] = col
    data = frames.encode(frame, amoeba=True, atom_sections=SECTIONS).decode()
    require(max(map(len, data.splitlines())) < 254, "Overlong LAMMPS record")
    script = script.replace(commands[0], "\n".join([*fixes, reader]))
    return {
        **deck,
        "system.in": script.replace("mpole/mnx129", "mpole/mnx153"),
        "system.data": data,
    }
