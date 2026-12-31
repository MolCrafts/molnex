"""Add a separate THREE_C2 frame tag, preserving all existing tag semantics."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from graph_frame.build import digest, once, require
from nitrogen_axis import overlay as previous

SPEC = "a16d15656db6c8c171e3ecdc8e45887c83b2909f1df2fb950abe5cb198a95da0"
HEADER = Path(__file__).with_name("mnx_three.h")
SOURCES = previous.SOURCES
PARENT = "cc679ae48f2bc511961f96bccaeca3a17073a4956bd5357ee10235d847282b02"
NH2 = "182584561e192d15ae6c2f20e29230fcbbf298fad47d91a7fa04b10f4c27c318"

GUARD = """
  if (polaxe[i] == mnx_frame::THREE_C2) {
    if (!amoeba || !mpole_rspace_flag || mpole_kspace_flag || use_ewald ||
        polar_rspace_flag || polar_kspace_flag || comm->nprocs != 1 ||
        domain->xperiodic || domain->yperiodic || domain->zperiodic)
      error->one(FLERR,"THREE_C2 needs nonperiodic serial AMOEBA permanent real space only");
    if (iz<0 || ix<0 || iy<0 || iz>=atom->nlocal || ix>=atom->nlocal || iy>=atom->nlocal ||
        iz==ix || iz==iy || ix==iy || atom->nspecial[i][0]!=3 ||
        atomic_num[amtype[iz]]!=atomic_num[amtype[ix]] ||
        atomic_num[amtype[iz]]!=atomic_num[amtype[iy]])
      error->one(FLERR,"Wrong THREE_C2 atom or references");
    for (int j : {iz,ix,iy}) {
      bool bonded = false;
      for (int k=0;k<3;++k) bonded |= atom->special[i][k] == atom->tag[j];
      if (!bonded) error->one(FLERR,"Unbonded THREE_C2 frame reference");
    }
  }
"""

ROTATE = """
  // Work on copies. The table stores the signed scale, not the current dipole.
  const int mode = atom->ivector[index_polaxe][isite];
  double local_y=pole[isite][2], local_z=pole[isite][3];
  if (mnx_frame::amplitude(mode)) {
    mnx_frame::Frame frame;
    if (!frame.geometry(mode,atom->x,isite,zaxis2local[isite],
                        xaxis2local[isite],yaxis2local[isite]))
      error->one(FLERR,"Singular graph amplitude");
    if (mode==mnx_frame::NH2) local_y *= mnx_frame::height(frame);
    else local_z *= mnx_frame::smooth_amplitude(frame);
  }
"""


def axes(code):
    code = once(code, "THREE, NH2 };", "THREE, NH2, THREE_C2 };")
    code = once(
        code, "  return 0;", '  if (label=="multipole-mnx-three-c2") return THREE_C2;\n  return 0;'
    )
    code = once(code, "k<=NH2", "k<=THREE_C2")
    require(code.count("if (k==NORMAL)") == 2, "Unexpected NORMAL rule")
    return code.replace("if (k==NORMAL)", "if (k==NORMAL || k==THREE_C2)")


def utils(code):
    code = once(code, previous.GUARD, previous.GUARD + GUARD)
    code = once(code, previous.DIPOLE, ROTATE)
    return once(
        code,
        "(j==2 ? local_y : pole[isite][j])",
        "(j==2 ? local_y : (j==3 ? local_z : pole[isite][j]))",
    )


def field(code):
    # Reuse the two endpoint fields, torque path and six-component virial
    # added for NH2. Only the derivative of the local magnitude changes.
    for atom, count in (("a", 1), ("i", 2), ("j", 1)):
        tag = f"polaxe[{atom}] == mnx_frame::NH2"
        require(code.count(tag) == count, "Unexpected field definition")
        code = code.replace(tag, f"mnx_frame::amplitude(polaxe[{atom}])")
    code = once(
        code, "frame.geometry(mnx_frame::NH2,x,i,a,b,c)", "frame.geometry(polaxe[i],x,i,a,b,c)"
    )
    code = once(
        code,
        "mnx_frame::height_work(frame,nh2_field[i],fixpole->astore[i][2]);",
        "(polaxe[i]==mnx_frame::NH2) ?\n"
        "        mnx_frame::height_work(frame,nh2_field[i],fixpole->astore[i][2]) :\n"
        "        mnx_frame::three_work(frame,nh2_field[i],fixpole->astore[i][3]);",
    )
    return (
        code.replace("nh2_field", "amplitude_field")
        .replace("Singular NH2 gradient", "Singular graph gradient")
        .replace("Unsupported NH2 ghost", "Unsupported graph ghost")
    )


def overlay(src, dest):
    require(
        digest(previous.__file__) == PARENT and digest(previous.HEADER) == NH2,
        "Changed NH2 extension",
    )
    previous.overlay(src, dest)
    shutil.copyfile(HEADER, dest / HEADER.name)
    path = dest / "mnx_frame.h"
    path.write_text(axes(path.read_text()))
    for name, edit in (("amoeba_utils.cpp", utils), ("amoeba_multipole.cpp", field)):
        path = dest / name
        text = once(path.read_text(), '#include "mnx_nh2.h"', '#include "mnx_three.h"')
        path.write_text(edit(text))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    overlay(a.source, a.output)
