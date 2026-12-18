"""A coupled 72A / 78A gas-phase compiler with one graph evaluation per template."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from axes import recipes
from cloud_fit import sites
from native_rank import export as native
from native_rank import frames
from native_release import export as short
from native_release import finite
from native_tables import inference
from nonbonded.identity import digest, parse, read, save
from nonbonded.pair_export import INNER, NATIVE, geometry
from rank_cluster import export as cluster
from rank_coulomb import selection

SPEC = "4795d4036671934e1accecc7e5481ebd1bae299568227561af2b521c69347f41"
SIGNED = "00c2db6bf322a658b76c8ef4797752eaf052811945bda3703b065013aa43310c"
PARENT = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"
PROTOCOL = "3e37120fbf55b2307d0289679b2f0629c91a0bca94d0ddcf2845423d03234ce8"
MODES = {"static": 7168, "mutual": 6656}


def validate(value, message):
    if not value:
        raise ValueError(message)


def settings(polarization):
    validate(type(polarization) is bool, "Use a Boolean polarization switch")
    return dict(short_range="78A", polarization=polarization, penetration=True, permanent_rank=2)


def decode(req):
    validate(
        isinstance(req, dict)
        and set(req) == set(settings(False)) | {"steps", "profile", "molecules"}
        and req.get("profile") == "gas16"
        and type(req.get("steps")) is int
        and req["steps"] == 0
        and type(req["permanent_rank"]) is int
        and req["permanent_rank"] == 2
        and req["penetration"] is True
        and req["short_range"] == "78A",
        "78A needs gas16, fixed rank two, penetration and no parent overrides",
    )
    cfg = settings(req["polarization"])
    items = finite.decode(
        dict(
            mode="mutual" if cfg["polarization"] else "static",
            molecules=req["molecules"],
            profile="gas16",
            steps=0,
        ),
        dinitrogen=True,
    )
    info = [parse(s) for s in dict.fromkeys(s for s, _ in items.values())]
    validate(info and all(row["net"] == 0 for row in info), "Neutral molecular templates only")
    return items, sorted({z for row in info for z in row["z"]})


def chosen(root, mode):
    validate(mode in MODES, "Invalid 78A branch")
    record = read(root / "manifest.json", SIGNED)
    origin = record["origin"]
    parent = origin["static"]
    arm = record["choice"][mode]
    meta = record["tables"][arm]
    validate(
        record["task"] == "78A"
        and record["protocol"] == PROTOCOL
        and record["projection"] == selection.PROJECTION
        and origin["permanent_rank"] == 2
        and parent["approved"] is True
        and parent["arm"] == "r2_k_joint"
        and parent["branch"] == "r2_joint"
        and parent["step"] == 2048
        and parent["weights"] == selection.SIGNED == PARENT
        and arm == "half_" + mode
        and meta["step"] == MODES[mode]
        and meta["shape"] == [1024, 4],
        "Unmatched 78A readout or permanent parent",
    )
    return {"78A/manifest.json": SIGNED, f"78A/{arm}.npy": meta["sha256"]}


def plan(root, elements, polarization):
    cfg = settings(polarization)
    mode = "mutual" if polarization else "static"
    selected = selection.plan(root, elements, 2)
    validate(
        selected["static_readout"] == PARENT
        and selected["arm"] == "r2_k_joint"
        and selected["step"] == 2048
        and selected["development_recommendation"]
        and selected["extra_readout_parameters"] == 256,
        "Wrong 72A branch",
    )
    files = selected["files"] | chosen(root / "78A", mode)
    validate(
        all(digest(root / k) == v for k, v in files.items()),
        "Selected weight does not match the paired release",
    )
    return dict(
        selected,
        spec=SPEC,
        settings=cfg,
        mode=mode,
        purpose="paired research gas16 single points",
        profile="gas16",
        short_range=SIGNED,
        short_arm="half_" + mode,
        short_step=MODES[mode],
        files=files,
        selected_files=len(files),
        short_parameters=4096,
        md_enabled=False,
    )


@torch.inference_mode()
def tables(root, items, info):
    names = dict.fromkeys(s for s, _ in items.values())
    parent = selection.plan(root, info["elements"], 2)
    model, w, t, rank = selection.load(root, parent)
    validate(
        rank == 2 and np.count_nonzero(w[:, 0]) == 0, "78A requires unaltered physical charges"
    )
    matrix = np.load(root / ("78A/" + info["short_arm"] + ".npy"), allow_pickle=False)
    validate(
        matrix.shape == (1024, 4) and matrix.dtype == np.float64 and np.isfinite(matrix).all(),
        "Incorrect short-range table",
    )
    raw = {}
    permanent = {}
    for s in names:
        elements = tuple(sorted(set(parse(s)["z"])))
        entry, g, ties, result, h = inference.evaluate_graph(s, model(elements))
        st = inference.describe(s, entry, ties, result, h)
        raw[s] = st
        base = st[0]
        row = sites.parameters(base, h, t, w, False)
        order = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
        coeff = result["physical"]["coefficients"].numpy()
        fields = np.column_stack([row["q"], row["grid"]])
        validate(
            row["z"] == base["z"]
            and row["core"] == base["core"]
            and entry["net"] == 0
            and np.allclose(row["q"], base["q"], rtol=0, atol=1e-12)
            and abs(sum(row["q"])) < 1.0e-10
            and np.isfinite(fields).all()
            and (fields[:, 1] > 0).all()
            and all(np.ptp(fields[ties == i], axis=0).max() < 1e-10 for i in np.unique(ties))
            and coeff.shape == (len(row["z"]), 5)
            and np.isfinite(coeff).all(),
            "Invalid 72A permanent table",
        )
        permanent[s] = dict(
            q=row["q"], grid=row["grid"], coeff=coeff.tolist(), recipe=order.tolist()
        )
    # Repulsion and dispersion condition on R1, before the 72A exponent change.
    output = short.specialize(items, raw, info["mode"], matrix, t, False, dinitrogen=True)
    for name, (s, _) in items.items():
        row = output[name]
        validate(
            row["z"] == raw[s][0]["z"]
            and row["core"] == raw[s][0]["core"]
            and "abcd" in row
            and ("alpha" in row) == ("thole" in row) == info["settings"]["polarization"],
            "Unmatched short-range or polarization table",
        )
        row.update(permanent[s])
    return output, len(raw)


def render(root, dest, req, items, info):
    ordered, n = tables(root, items, info)
    x = np.concatenate([u[1][0] for u in items.values()])
    taper, cut = finite.gas_window(req)
    finite.check_distances(x, taper)
    for name, t in ordered.items():
        t["frames"] = frames.project(t, items[name][1][0])
    dest.mkdir()
    (dest / "system.prm").write_text(native.parameters(ordered))
    (dest / "system.key").write_text(
        f"cutoff {cut:g}\ntaper {taper:g}\npolarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
    )
    coeff, curves = finite.write_curves(dest, native.radial(ordered), True, taper=taper, cut=cut)
    parent = dict(
        static_readout=PARENT,
        arm=info["arm"],
        short_range_release=SIGNED,
        short_arm=info["short_arm"],
    )
    params = dict(
        base=info["base"],
        **parent,
        molecules=ordered,
        initial=x.tolist(),
        profile="gas16",
        settings=info["settings"],
        units=["angstrom", "e", "kcal/mol"],
        dipole_unit="e angstrom",
        quadrupole_unit="e angstrom^2",
        convention="Buckingham",
        cluster_spec=cluster.SPEC,
    )
    shift = cluster.reference_zero(params)
    params["interaction"] = shift
    (dest / "system.data").write_text(geometry(ordered, x, True, names=tuple(ordered)))
    (dest / "system.in").write_text(
        native.program(req, coeff)
        + f"variable isolated equal {shift['reference_pe']:.17g}\n"
        + "variable interaction equal pe-v_isolated\n"
        + 'print "Rigid interaction kcal/mol $(v_interaction:%.17g)"\n'
    )
    files = {p.name: digest(p) for p in dest.glob("system.*")}
    validate(len(files) == 5, "Incomplete native input")
    layout = save(
        dest / "deck.json",
        dict(
            files=files,
            parameters=save(dest / "parameters.json", params),
            steps=0,
            network_calls_per_step=0,
            pairs=len(coeff),
            curves=len(curves),
            minimum=INNER,
            native_grid=NATIVE,
            taper=taper,
            cut=cut,
            profile="gas16",
            amoeba=True,
            cluster_spec=cluster.SPEC,
        ),
    )
    report = dict(
        info,
        graphs=n,
        copies=len(items),
        request=save(dest / "request.json", req),
        deck=layout,
        cluster_spec=cluster.SPEC,
        interaction=shift,
        graph_calls_per_step=0,
    )
    save(dest / "inference.json", report)
    return report


def execute(root, req, destination=None, *, slice_only=False):
    items, elements = decode(req)
    meta = plan(root, elements, req["polarization"])
    if destination is None:
        return meta
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        tmp = Path(work) / "stage"
        if slice_only:
            inference.copy_selection(root, tmp, meta)
        else:
            meta = render(root, tmp, req, items, meta)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tmp.rename(dest)
    return meta
