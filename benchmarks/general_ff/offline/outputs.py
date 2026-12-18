"""Stage offline LAMMPS exports and atomically install a checked optional layout."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from nonbonded.identity import digest, read, save


def readback(directory):
    info = read(directory / "inference.json")
    deck = read(directory / "deck.json", info["deck"])
    if (
        deck["network_calls_per_step"] != 0
        or info["graph_calls_per_step"] != 0
        or any(digest(directory / k) != v for k, v in deck["files"].items())
    ):
        raise ValueError("Not a verified offline deck")
    return info, deck


def quick(directory):
    from native_flexible.export import fast

    info, deck = readback(directory)
    if (
        deck["solver"] != "amoeba-pme"
        or deck["mesh"] != [64, 8]
        or "system.key" not in deck["files"]
    ):
        raise ValueError("The quick setting needs the default AMOEBA PME input")
    key = directory / "system.key"
    active = info["settings"]["polarization"]
    key.write_text(fast(key.read_text(), active))
    deck["files"]["system.key"] = digest(key)
    deck["mesh"] = [36, 7]
    if "extension" in deck:
        from extended_box.export import SPEC

        if deck["extension"] != SPEC or info.get("extension") != SPEC:
            raise ValueError("Unknown periodic extension")
        deck["numerical_settings"] = dict(
            spec="5f5495c325d3183643868425054233b594cc4827ba528911cdc0016cecc66700",
            solver="P36-6" if active else "S36",
            parent=info["deck"],
        )
    info["deck"] = save(directory / "deck.json", deck)
    save(directory / "inference.json", info)
    return readback(directory)[0]


def compact(source, target):
    from native_sections import tables

    info, deck = readback(source)
    original = deck["files"]
    receipt = tables.compile_deck(source, target)
    if receipt["parent"] != info["deck"] or receipt["original"] != original:
        raise ValueError("Changed curve source")
    # Copy graph, mapping, input and parameter records. Keep the original
    # file hashes in sections.json and the active files in deck.json.
    for p in sorted(source.iterdir()):
        if p.name in original or p.name in ("inference.json", "deck.json"):
            continue
        dest = target / p.name
        if p.is_symlink() or not p.is_file() or dest.exists():
            raise ValueError("Unexpected auxiliary output")
        shutil.copyfile(p, dest)
        if digest(dest) != digest(p):
            raise ValueError("Lost parameter or graph data")
    deck["files"] = receipt["files"]
    deck["sections"] = digest(target / "sections.json")
    info["deck"] = save(target / "deck.json", deck)
    save(target / "inference.json", info)
    return readback(target)[0]


def generate(export, weights, request, dest, *, sections):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        source = Path(temp) / "original"
        export.execute(weights, request, source)
        if sections:
            final = Path(temp) / "compact"
            info = compact(source, final)
        else:
            final = source
            info = quick(final)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        final.rename(dest)
    return info
