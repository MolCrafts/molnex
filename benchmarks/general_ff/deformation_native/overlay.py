"""Extend the pinned THREE / NH2 overlay in a fresh private directory."""

from __future__ import annotations

import shutil
from pathlib import Path

from graph_frame.build import digest, once, require
from three_axis import overlay as parent

SPEC = "c47226aa5a02130ce82cedd768c3d753e3f538b0158e26097c22552a9d8adf51"
HEADER = Path(__file__).with_name("mnx_deformation.h")
PAIR = "eee25c3c8789ece98d605d809ec9021d31589e2e55637b1851aa27ad19d9a474"
SOURCES = {**parent.SOURCES, "pair_amoeba.cpp": PAIR}
PARENT = "429cbea4dd40336be028612ff3f5f258424c6f4d5f15d07d308f6e0078eb2d26"
THREE = "7d364bb976c26b0242ec79419653f0ce7695b5253f128c28ca15bb4acafeb867"
GUARD = """
  int mnx_flag=0,mnx_cols=0;
  const int mnx_index=atom->find_custom("mnx_deform",mnx_flag,mnx_cols);
  if ((mnx_index>=0) != (mpole_rspace_flag==mnx_deform::WithResponse))
    error->one(FLERR,"MNX mode and table disagree");
  if (mnx_index>=0 && (mnx_flag!=1 || mnx_cols!=12 ||
      !amoeba || !mpole_rspace_flag || mpole_kspace_flag || use_ewald ||
      polar_rspace_flag || polar_kspace_flag || comm->nprocs!=1 ||
      domain->xperiodic || domain->yperiodic || domain->zperiodic))
    error->one(FLERR,"MNX deformation requires isolated real-space permanent multipoles");
"""
START = """
  mnx_deform::Response mnx;
  if (mnx_index>=0) {
    double **mnx_arrays[4]={atom->darray[mnx_index],nullptr,nullptr,nullptr};
    const char *names[3]={"mnx_bonds","mnx_cosA","mnx_cosB"};
    const int widths[3]={12,8,7};
    for (int k=0;k<3;++k) {
      int ftype=0,width=0;
      int a=atom->find_custom(names[k],ftype,width);
      if (a<0 || ftype!=1 || width!=widths[k])
        error->one(FLERR,"Incomplete MNX deformation table");
      mnx_arrays[k+1]=atom->darray[a];
    }
    if (!mnx.read(atom,mnx_arrays,rpole) ||
        !mnx.evaluate<false>(x) || !mnx.add(rpole))
      error->one(FLERR,"Invalid MNX deformation table or coordinates");
    amplitude_field.resize(nlocal,mnx_frame::V{});
  }
"""
END = """
  if (mnx.active()) {
    mnx.restore(rpole,tq,amplitude_field.data());
    if (!mnx.evaluate<true>(x,amplitude_field.data(),f,vflag_global ? virmpole : nullptr))
      error->one(FLERR,"Invalid MNX deformation gradient");
  }
"""


def switch(s):
    marker = '    else if (strcmp(arg[iarg],"mpole/rspace") == 0) mpole_rspace_flag = newvalue;'
    addition = """
    else if (strcmp(arg[iarg],"mpole/mnx129") == 0) {
      // Exact option list prevents combining this diagnostic with other potentials.
      if (!newvalue || narg!=4 || iarg!=1 || strcmp(arg[2],"bond") || strcmp(arg[3],"dihedral"))
        error->all(FLERR,"Unsupported MNX permanent configuration");
      mpole_rspace_flag=mnx_deform::WithResponse;
    }"""
    return once(s, marker, marker + addition)


def field(s):
    line = "  std::vector<mnx_frame::V> amplitude_field;"
    s = once(s, line, line + GUARD + START)
    for k in ("i", "j"):
        a = f"if (mnx_frame::amplitude(polaxe[{k}])) {{"
        test = f"if (mnx.active() || mnx_frame::amplitude(polaxe[{k}])) {{"
        s = once(s, "        " + a, "        " + test)
    mark = (
        "  // resolve site torques then increment forces and virial"
        "\n\n  for (i = 0; i < nlocal; i++) {\n    torque2force(i,tq[i],fix,fiy,fiz,f);"
    )
    return once(s, mark, END + "\n" + mark)


def overlay(src, dest):
    require(
        digest(parent.__file__) == PARENT and digest(parent.HEADER) == THREE,
        "Changed THREE overlay",
    )
    parent.overlay(src, dest)
    shutil.copyfile(HEADER, dest / HEADER.name)
    require(digest(src / "pair_amoeba.cpp") == PAIR, "Changed AMOEBA settings")
    shutil.copyfile(src / "pair_amoeba.cpp", dest / "pair_amoeba.cpp")
    for name in ("amoeba_utils.cpp", "amoeba_multipole.cpp", "pair_amoeba.cpp"):
        path = dest / name
        s = once(
            path.read_text(), '#include "atom.h"', '#include "atom.h"\n#include "mnx_deformation.h"'
        )
        if name == "amoeba_utils.cpp":
            marker = "void PairAmoeba::kmpole()\n{"
            s = once(s, marker, marker + GUARD)
        elif name == "pair_amoeba.cpp":
            s = switch(s)
        else:
            s = field(s)
        path.write_text(s)
