"""Build an isolated graph-frame variant of a matching static Ninja LAMMPS build.

Stock source, stock archive and executable are never written. The source
overlay alone can also be applied to a clean source copy for a full rebuild.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

SPEC = "85fe4b5ce01c72be3e7a3af31d70c0e40891a1984f5690fd167d6bc7d55cc4d0"
SOURCE = {
    "amoeba_file.cpp": "28e4311c1f2e27ebfcb5ff268d6711cbd5f647f340760ed2b75a64048f156459",
    "amoeba_utils.cpp": "eabd38c020b3af0f79bd29ea91fb08f613c0f6b29d72630f49391254a08b54d4",
}
HEADER = Path(__file__).with_name("mnx_frame.h")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def once(code, old, new):
    require(code.count(old) == 1, "Missing or ambiguous insertion site")
    return code.replace(old, new)


PARSER = """
  if (mnx_kind) {
    int a=zpole[itype][iframe], b=xpole[itype][iframe], c=ypole[itype][iframe];
    const bool line = mnx_kind == mnx_frame::LINE;
    if (iframe != 0 || a<=0 || b<=0 || a>n_amtype || b>n_amtype || a==b ||
        a==itype || b==itype || (line && words.size()!=14) ||
        (!line && (words.size()!=15 || c<=0 || c>n_amtype || c==a || c==b || c==itype)) ||
        !mnx_frame::permitted(mnx_kind, fpole[itype][iframe]))
      error->all(FLERR,"Invalid graph-frame references or forbidden multipole components");
    mpaxis[itype][iframe] = mnx_kind;
  } else if (iframe>0 && mnx_frame::active(mpaxis[itype][0])) {
    error->all(FLERR,"Ambiguous graph-frame definition");
  }

"""

ROTATE = """
  if (mnx_frame::active(polaxe[i])) {
    mnx_frame::Frame frame;
    if (!frame.geometry(polaxe[i],x,i,iz,ix,iy))
      error->one(FLERR,"Singular AMOEBA graph frame");
    for (int k=0; k<3; ++k) {
      rotate[0][k] = frame.x[k];
      rotate[1][k] = frame.y[k];
      rotate[2][k] = frame.z[k];
    }
    return;
  }

"""

DISTRIBUTE = """
  if (mnx_frame::active(axetyp)) {
    mnx_frame::Frame frame;
    if (!frame.geometry(axetyp,x,ib,ia,ic,id))
      error->one(FLERR,"Singular AMOEBA graph force frame");
    const auto force = frame.forces(mnx_frame::vector(trq));
    for (int k=0; k<3; ++k) {
      f[ia][k] += force[0][k];
      f[ic][k] += force[1][k];
      f[id][k] += force[2][k];
      f[ib][k] -= force[0][k]+force[1][k]+force[2][k];
      // The AMOEBA virial accumulators receive energy derivatives.
      frcz[k] = -force[0][k];
      frcx[k] = -force[1][k];
      frcy[k] = -force[2][k];
    }
    return;
  }

"""


def overlay(src, dest):
    for name, pin in SOURCE.items():
        require(digest(src / name) == pin, "Expected 30 Sep 2026 AMOEBA source: " + name)
    dest.mkdir()
    shutil.copyfile(HEADER, dest / HEADER.name)
    for name in SOURCE:
        code = (src / name).read_text()
        include = '#include "pair_amoeba.h"'
        code = once(code, include, include + '\n#include "mnx_frame.h"')
        if name == "amoeba_file.cpp":
            code = once(
                code,
                '  if (words[0] != "multipole")',
                "  const int mnx_kind = mnx_frame::kind(words[0]);\n"
                '  if (!mnx_kind && words[0] != "multipole")',
            )
            anchor = "  // now reset xyz pole to positive values"
            code = once(code, anchor, PARSER + anchor)
        else:
            for point, addition in (
                ("  // use the identity matrix as the default rotation matrix", ROTATE),
                ("  // construct the three rotation axes for the local frame", DISTRIBUTE),
            ):
                code = once(code, point, addition + point)
        (dest / name).write_text(code)


def command(argv, cwd):
    subprocess.run([str(x) for x in argv], cwd=cwd, check=True)


def rebuild(stock, work):
    require(
        (stock / "liblammps.a").is_file() and (stock / "build.ninja").is_file(),
        "Use a static Ninja build",
    )
    libraries = {p: digest(stock / p) for p in ("liblammps.a", "lmp")}
    commands = subprocess.check_output(
        ["ninja", "-t", "commands", "lmp"], cwd=stock, text=True
    ).splitlines()
    cfg = {}
    for name in SOURCE:
        (line,) = [s for s in commands if s.endswith("/" + name) and " -c " in s]
        parts = shlex.split(line)
        src = Path(parts[-1])
        require(
            src.is_absolute() and src.name == name and "-MD" in parts, "Unexpected compile layout"
        )
        original = stock / parts[parts.index("-o") + 1]
        require(original.name == name + ".o", "Wrong AMOEBA object")
        cfg[name] = (parts[: parts.index("-MD")], src, original)
    (src,) = set(inp.parent for _, inp, _ in cfg.values())
    link = shlex.split(commands[-1])
    require(
        link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"] and "liblammps.a" in link,
        "Unexpected link layout",
    )
    args = [x for x in link[2:-2] if not x.startswith("-Wl,--dependency-file=")]
    require(args[args.index("-o") + 1] == "lmp", "Unexpected executable")
    outputs = {}
    for kind in ("duplicate", "graph"):
        out = work / kind
        out.mkdir()
        if kind == "graph":
            overlay(src, work / "overlay")
        objects = []
        for name, (flags, inp, original) in cfg.items():
            obj = out / (name + ".o")
            overlay_prefix = (
                [] if kind == "duplicate" else [f"-ffile-prefix-map={work / 'overlay'}=mnx-frame"]
            )
            cmd = (
                flags
                + overlay_prefix
                + ["-c", inp if kind == "duplicate" else work / "overlay" / name, "-o", obj]
            )
            command(cmd, stock)
            same = digest(obj) == digest(original)
            require(same == (kind == "duplicate"), ("Failed source isolation", name, kind))
            objects.append(obj)
        target = out / "liblammps.a"
        shutil.copyfile(stock / "liblammps.a", target)
        command(["ar", "rD", target, *objects], out)
        exe = out / "lmp"
        command([exe if x == "lmp" else target if x == "liblammps.a" else x for x in args], stock)
        outputs[kind] = dict(
            executable=digest(exe),
            archive=digest(target),
            objects={o.name: digest(o) for o in objects},
        )
        require(
            (digest(exe) == libraries["lmp"]) == (kind == "duplicate"),
            "Failed original binary reproduction",
        )
        print(kind, outputs[kind])
    require(all(digest(stock / p) == h for p, h in libraries.items()), "Stock build changed")
    return dict(
        spec=SPEC,
        original=libraries,
        builds=outputs,
        source=SOURCE,
        program=digest(__file__),
        header=digest(HEADER),
        overlay={name: digest(work / "overlay" / name) for name in SOURCE},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stock", type=Path)
    mode.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    work = a.out.resolve()
    require(not a.out.exists() and not a.out.is_symlink(), "Use a new output directory")
    if a.source:
        overlay(a.source.resolve(), work)
        return
    work.mkdir()
    manifest = rebuild(a.stock.resolve(), work)
    (work / "build.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(digest(work / "build.json"))


if __name__ == "__main__":
    main()
