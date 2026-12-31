"""Offline compiler for the separately supervised dimer Coulomb observable."""

from __future__ import annotations

import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from axes import recipes
from cloud_fit import sites
from isolated_contact import binding, blocks, mesh
from isolated_contact.blocks import RADII, SCALES, ensure
from native_rank import export as native
from native_rank import frames
from native_release import finite
from native_tables import inference
from nonbonded import pair_export
from nonbonded.identity import digest, save
from rank_cluster import export as cluster
from rank_coulomb import export as static
from rank_coulomb import selection

SIGN = "df97b89834bb1f68c4bd5b4d7496c553273e354c972c96cfaff595ac7d7ab26e"


def decode(req):
    ensure(
        set(req) == {"profile", "steps", "molecules", "permanent_rank"}
        and req["profile"] == "gas16"
        and type(req["permanent_rank"]) is int
        and req["permanent_rank"] == 2
        and type(req["steps"]) is int
        and req["steps"] == 0
        and len(req["molecules"]) == 2,
        "J requires rank-two gas16 single points",
    )
    elements, names, items = static.decode(req)
    ensure(len(set(names)) == 2, "Two different molecular templates required")
    left, right = [np.asarray(coords[0], float) for _, coords in items.values()]
    finite.check_distances(np.concatenate((left, right)), 16.0)
    a, b = [[RADII[e] for e in selection.graph(s)["z"]] for s in names]
    distance = mp.Box(mp.core.Cell.undefined()).pairwise_distances(left, right)
    ratio = float(np.min(distance / np.add.outer(a, b)))
    ensure(
        distance.min() >= 1.40 - 1.0e-9 and 0.60 <= ratio < 1.32,
        "Outside supported contact range",
    )
    binding.validate(items)
    return elements, names, items


def plan(root, extra, items, elements):
    info = selection.plan(root, elements, 2)
    ensure(
        info["static_readout"] == blocks.PARENT
        and info["arm"] == "r2_k_joint"
        and info["step"] == 2048,
        "Incompatible permanent readout",
    )
    files = blocks.plan(extra, elements, SIGN, items)
    for _ in inference.checked_files(root, info):
        pass
    n = 8 + 2 * len(elements)
    return dict(
        info,
        contact=SIGN,
        files=info["files"] | files,
        selected_files=len(info["files"]) + len(files),
        purpose="J only, separate frozen-density interaction",
        profile="gas16",
        md_enabled=False,
        contact_width=n,
        contact_parameters=2 * n * (n + 1),
        contact_transform=256 * (len(elements) + 8),
    )


@torch.inference_mode()
def tables(items, models, details):
    graph, w, proj, rank = models
    ensure(rank == 2 and np.count_nonzero(w[:, 0]) == 0, "Unexpected charge update")
    sites_by_id = {}
    channels = []
    for s, _ in items.values():
        ensure(s not in sites_by_id, "Repeated molecular template")
        elements = tuple(sorted(set(selection.graph(s)["z"])))
        info, g, ties, result, h = inference.evaluate_graph(s, graph(elements))
        base = inference.describe(s, info, ties, result, h)[0]
        hidden, fields = sites.table_input(base, h, proj)
        q, grid = sites.correct(hidden, fields, w, False)
        order = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
        coeff = result["physical"]["coefficients"].numpy()
        ensure(
            info["net"] == 0
            and abs(sum(q)) < 1.0e-10
            and np.allclose(q, base["q"], rtol=0, atol=1.0e-12)
            and all(np.ptp(grid[ties == t]) < 1.0e-10 for t in np.unique(ties))
            and coeff.shape == (len(q), 5)
            and np.isfinite(coeff).all(),
            "Invalid permanent source",
        )
        sites_by_id[s] = dict(
            q=q.tolist(),
            grid=grid.tolist(),
            core=fields[:, 3].tolist(),
            z=base["z"],
            net=0,
            smiles=s,
            bonds=info["bonds"],
            recipe=order.tolist(),
            coeff=coeff.tolist(),
        )
        channels.append(blocks.encode(base["z"], q, hidden, details))
    return sites_by_id, blocks.pair(*channels, details[2])


def adjusted(r, a, b, electric, *, taper, cut):
    ensure(
        len(a) == 12
        and len(b) == 7
        and blocks.SUPPORT < taper < cut
        and a[3] == a[5] == b[3] == b[5] == 0
        and 2 * min(RADII.values()) <= a[7] <= 2 * max(RADII.values())
        and np.isfinite(a).all(),
        "Unexpected radial terms",
    )
    v, f = pair_export.pair_value(r, a[:7], b, electric, taper=taper, cut=cut)
    scale = np.array(SCALES)
    d = np.asarray(r)[..., None]
    radius = a[7] * scale
    factor = 1.0 / (1.0 - (0.67 / scale) ** 2)
    phi = np.maximum(1.0 - (d / radius) ** 2, 0.0) * factor
    return v + phi**4 @ a[8:], f + (8 * d * phi**3 * factor / radius**2) @ a[8:]


def curves(dest, ordered, co, *, taper, cut):
    left, right = native.radial(ordered).values()
    na, nb = len(left["z"]), len(right["z"])
    ensure(co.shape == (na, nb, 4) and np.isfinite(co).all(), "Wrong number of coefficients")
    known = {}
    lines = []
    with (dest / "system.table").open("x") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: J only, isolated observable\n")
        for i, j in np.ndindex((na, nb)):
            x, y = (left, i), (right, j)
            size = RADII[left["z"][i]] + RADII[right["z"][j]]
            a = np.r_[finite.pair(x, y), size, co[i, j]]
            b = finite.pair(y, x)
            key = (*a, *b)
            if key not in known:
                name = f"C{len(known)}"
                mesh.emit_curve(
                    f,
                    name,
                    a,
                    b,
                    finite.ELECTRIC,
                    taper=taper,
                    cut=cut,
                    evaluate=adjusted,
                    refine_first=True,
                )
                known[key] = name
            lines.append(f"pair_coeff {i + 1} {na + j + 1} table system.table {known[key]}")
    return lines, len(known)


def render(dest, req, items, info, tables, co):
    cfg = info["settings"]
    options = dict(cfg, profile="gas16", steps=0, molecules=req["molecules"])
    ensure(cfg == selection.settings(2) == native.selection.flags(options), "Switch altered")
    x = np.concatenate([np.asarray(v[1][0]) for v in items.values()])
    ordered = {
        name: dict(tables[s], frames=frames.project(tables[s], coords[0]))
        for name, (s, coords) in items.items()
    }
    taper, cut = finite.gas_window(options)
    dest.mkdir()
    (dest / "system.prm").write_text(native.parameters(ordered))
    (dest / "system.key").write_text(f"cutoff {cut:g}\ntaper {taper:g}\n")
    lines, n = curves(dest, ordered, co, taper=taper, cut=cut)
    params = dict(
        base=info["base"],
        static_readout=blocks.PARENT,
        short_range_release=None,
        molecules=ordered,
        initial=x.tolist(),
        profile="gas16",
        settings=cfg,
        arm=info["arm"],
        units=["angstrom", "e", "kcal/mol"],
        dipole_unit="e angstrom",
        quadrupole_unit="e angstrom^2",
        convention="Buckingham",
        cluster_spec=cluster.SPEC,
        contact=dict(
            manifest=SIGN,
            observable="J",
            z_radii={str(k): RADII[k] for k in info["elements"]},
            scales=SCALES,
            normal=0.67,
            coefficients=co.tolist(),
        ),
    )
    shift = cluster.reference_zero(params)
    params["interaction"] = shift
    (dest / "system.data").write_text(
        pair_export.geometry(ordered, x, True, names=tuple(ordered))
    )
    (dest / "system.in").write_text(
        native.program(options, lines)
        + f"variable isolated equal {shift['reference_pe']:.17g}\n"
        "variable interaction equal pe-v_isolated\n"
        + 'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
    )
    files = {f.name: digest(f) for f in dest.glob("system.*")}
    ensure(len(files) == 5, "Incomplete J deck")
    stamp = save(
        dest / "deck.json",
        dict(
            parameters=save(dest / "parameters.json", params),
            files=files,
            steps=0,
            network_calls_per_step=0,
            pairs=len(lines),
            curves=n,
            minimum=pair_export.INNER,
            native_grid=pair_export.NATIVE,
            taper=taper,
            cut=cut,
            profile="gas16",
            amoeba=True,
            cluster_spec=cluster.SPEC,
        ),
    )
    record = dict(
        info,
        graphs=len(tables),
        copies=len(items),
        input=save(dest / "input.json", req),
        request=save(dest / "request.json", options),
        deck=stamp,
        graph_calls_per_step=0,
        cluster_spec=cluster.SPEC,
        interaction=shift,
    )
    save(dest / "inference.json", record)
    return record


class External:
    """Uses v3 graph-axis validation and native section handling unchanged."""

    def __init__(self, extra):
        self.extra = extra

    def execute(self, root, req, destination=None, *, slice_only=False):
        el, _, items = decode(req)
        info = plan(root, self.extra, items, el)
        if destination is None:
            return info
        dest = Path(destination)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        parent = selection.plan(root, el, 2)
        if slice_only:
            dest.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                path = Path(temp) / "slice"
                inference.copy_selection(root, path, parent)
                local = blocks.plan(self.extra, el, SIGN, items)
                inference.copy_selection(self.extra, Path(temp) / "contact", dict(files=local))
                (Path(temp) / "contact/114J").rename(path / "114J")
                ensure(plan(path, path, items, el) == info, "Incomplete physical slice")
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError(dest)
                path.rename(dest)
            return info
        values, co = tables(items, selection.load(root, parent), blocks.matrix(self.extra, el))
        return render(dest, req, items, info, values, co)
