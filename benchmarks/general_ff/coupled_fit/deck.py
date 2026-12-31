"""Export only a gas16 LAMMPS rerun of supplied snapshots. No MD time steps."""

from __future__ import annotations

import numpy as np

from fixed_fit.contract import require
from native_rank import export, frames
from native_release import finite
from native_scans import table
from nonbonded.identity import digest, save
from nonbonded.pair_export import geometry
from rank_cluster import export as cluster


def prepare(path, row, generator, mode, *, write_curves=finite.write_curves):
    require(
        mode in ("static", "mutual") and row["profile"] == "gas16",
        "Expected a 78A gas-phase comparison",
    )
    xyz = np.asarray(row["x"])
    require(xyz.shape == (3, xyz.shape[1], 3), "Expected three dimer snapshots")
    settings = dict(
        permanent_rank=2,
        polarization=mode == "mutual",
        penetration=True,
        short_range=generator.model,
    )
    req = dict(**settings, profile="gas16", steps=0)
    left, right = np.split(xyz[0], [row["n"]])
    molecules = [
        dict(smiles=s, xyz=u.tolist()) for s, u in zip(row["molecules"], (left, right), strict=True)
    ]
    items = finite.decode(
        dict(molecules=molecules, mode=mode, steps=0, profile="gas16"), dinitrogen=True
    )
    taper, cut = finite.gas_window(req)
    for x in xyz:
        finite.check_distances(x, taper)
    tables = generator.tables(items, mode)
    for name, site in tables.items():
        site["frames"] = frames.project(site, items[name][1][0])
    params = dict(
        settings=settings,
        profile=req["profile"],
        molecules=tables,
        initial=xyz[0].tolist(),
        units=["angstrom", "e", "kcal/mol"],
        dipole_unit="e angstrom",
        quadrupole_unit="e angstrom^2",
        convention="Buckingham",
        paired=generator.info,
    )
    params["interaction"] = cluster.reference_zero(params)
    src = path / "first"
    dst = path / "scan"
    src.mkdir(parents=True)
    dst.mkdir()
    (dst / "system.prm").write_text(export.parameters(tables))
    (dst / "system.key").write_text(
        f"cutoff {cut:g}\ntaper {taper:g}\npolarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
    )
    coeff, curves = write_curves(dst, export.radial(tables), True, taper=taper, cut=cut)
    data = geometry(tables, xyz[0], True, names=tuple(tables))
    (dst / "system.data").write_text(data)
    code = export.program(req, coeff)
    code += (
        f"variable isolated equal {params['interaction']['reference_pe']:.17g}\n"
        "variable interaction equal pe-v_isolated\n"
        'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
    )
    (dst / "system.in").write_text(table.rerun(code))
    (dst / "poses.dump").write_text(table.dump(xyz, table.bounds(data)))
    files = {p.name: digest(p) for p in dst.iterdir()}
    require(
        set(files)
        == {"system.prm", "system.key", "system.table", "system.data", "system.in", "poses.dump"},
        "Wrong engine inputs",
    )
    deck = save(
        src / "deck.json",
        dict(
            parameters=save(src / "parameters.json", params),
            files=files,
            network_calls_per_step=0,
            steps=0,
            curves=len(curves),
            pairs=len(coeff),
            taper=taper,
            cut=cut,
        ),
    )
    sig = save(
        src / "inference.json",
        dict(
            settings=settings,
            deck=deck,
            graph_calls_per_step=0,
            pair=row["pair"],
            mode=mode,
            profile="gas16",
            paired=generator.info,
        ),
    )
    out = dict(
        source=sig,
        files=files,
        frames=len(xyz),
        amoeba=True,
        interaction=params["interaction"],
        network_calls_per_frame=0,
    )
    save(dst / "scan.json", out)
    return out
