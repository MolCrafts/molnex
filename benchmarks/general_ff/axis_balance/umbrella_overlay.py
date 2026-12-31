"""Add the optional umbrella response to an authenticated copy of the AMOEBA overlay."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from deformation_native import overlay as parent
from graph_frame.build import digest, once, require

HERE = Path(__file__).resolve().parent
HEADER = HERE / "mnx_umbrella.h"
EXPECTED = {
    "amoeba_file.cpp": "6e82af2490e487a2a59c66d6ef715c192712b978b29cf896012119e81e7719e1",
    "amoeba_multipole.cpp": "ad05cdf65ced8aa6efbfc0967825a8c066d13701c416d1ecd71ce7ae11be4f74",
    "amoeba_utils.cpp": "9ed4957fb2fa02d5ad89dac36f304d494183c230c2bdf4dc2f80a45e45942d45",
    "mnx_deformation.h": "9cd90a2f54242a3748170d86a3faf07c5e01eedbc0e8147657cda1cfd2c4b54b",
    "mnx_frame.h": "80dbff503e568862f35f96f6f483a99e8dc968cd7a95719707e9cb6b6ab11dbb",
    "mnx_nh2.h": "182584561e192d15ae6c2f20e29230fcbbf298fad47d91a7fa04b10f4c27c318",
    "mnx_three.h": "7d364bb976c26b0242ec79419653f0ce7695b5253f128c28ca15bb4acafeb867",
    "pair_amoeba.cpp": "e701b592cf19c3cfc2e0e1090e84684955c43e0463e38ad08bc67df8dd2c7fc2",
}
MODE = """    else if (strcmp(arg[iarg],"mpole/mnx153") == 0) {
      if (!newvalue || narg!=4 || iarg!=1 || strcmp(arg[2],"bond") || strcmp(arg[3],"dihedral"))
        error->all(FLERR,"Unsupported MNX umbrella configuration");
      mpole_rspace_flag=mnx_umbrella::Mode;
    }
"""
CHECK = """  const bool mnx_use_star=mpole_rspace_flag==mnx_umbrella::Mode;
  for (int group=0;group<mnx_umbrella::Groups;++group) {
    int ftype=0,width=0;
    const std::string property="mnx_star"+std::to_string(group);
    const int slot=atom->find_custom(property.c_str(),ftype,width);
    if ((slot>=0)!=mnx_use_star || (slot>=0 && (ftype!=1 || width!=mnx_umbrella::Width)))
      error->one(FLERR,"MNX umbrella option and data disagree");
  }
  if ((mnx_index>=0) != (mpole_rspace_flag==mnx_deform::WithResponse || mnx_use_star))"""


def rewrite(name, text):
    if name not in ("pair_amoeba.cpp", "amoeba_utils.cpp", "amoeba_multipole.cpp"):
        return text
    text = once(text, '#include "mnx_deformation.h"', '#include "mnx_umbrella.h"')
    if name == "pair_amoeba.cpp":
        previous = '    else if (strcmp(arg[iarg],"mpole/mnx129") == 0) {'
        return once(text, previous, MODE + previous)
    text = once(
        text, "  if ((mnx_index>=0) != (mpole_rspace_flag==mnx_deform::WithResponse))", CHECK
    )
    if name == "amoeba_multipole.cpp":
        marker = "  mnx_deform::Response mnx;"
        text = once(text, marker, marker + "\n  mnx_umbrella::Response mnx_shape;")
        text = once(
            text,
            "!mnx.evaluate<false>(x) || !mnx.add(rpole))",
            "!mnx.evaluate<false>(x) ||\n"
            "        (mnx_use_star && !mnx_shape.read(atom,polaxe,x,mnx)) || !mnx.add(rpole))",
        )
        line = "    mnx.restore(rpole,tq,amplitude_field.data());"
        text = once(
            text,
            line,
            line
            + "\n    mnx_shape.apply(amplitude_field.data(),f,vflag_global ? virmpole : nullptr);",
        )
    return text


def overlay(src, dest):
    require(not dest.exists() and src.resolve() != dest.resolve(), "Need a new overlay folder")
    with tempfile.TemporaryDirectory(prefix="star-parent-") as work:
        stock = src
        if not (src / "mnx_deformation.h").exists():
            stock = Path(work) / "mnx"
            parent.overlay(src, stock)
        require(all(digest(stock / k) == v for k, v in EXPECTED.items()), "Changed parent")
        dest.mkdir()
        for name in EXPECTED:
            (dest / name).write_text(rewrite(name, (stock / name).read_text()))
        shutil.copyfile(HEADER, dest / HEADER.name)
    return {p.name: digest(p) for p in sorted(dest.iterdir())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    print(overlay(args.source, args.dest))
