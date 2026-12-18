"""Build a separate source overlay, leaving the official binary and 115 intact."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from graph_frame import build as base
from graph_frame.build import digest, once, require

SPEC = "b49d079653d2a1b3a6466053a8f7b1b7f0f14221cb62ec8fd046647398739ae4"
HEADER = Path(__file__).with_name("mnx_nh2.h")
SOURCES = {
    **base.SOURCE,
    "amoeba_multipole.cpp": "bbbe7599459d8095436f699b49b6c28692cfa7a933bbb70cde868cb1e3002690",
}
PREVIOUS = "07318d44c8c0d5759df73788f4d5499b34490f64f53df027fab4fee743275bc9"
AXES = "d4e3916f44d225166980891f6750d9313ce505e49df676551b856c1810fff157"

GUARD = """
  if (polaxe[i] == mnx_frame::NH2) {
    if (!amoeba || !mpole_rspace_flag || mpole_kspace_flag || use_ewald ||
        polar_rspace_flag || polar_kspace_flag || comm->nprocs != 1 ||
        domain->xperiodic || domain->yperiodic || domain->zperiodic)
      error->one(FLERR,"NH2 needs nonperiodic serial AMOEBA permanent real space only");
    if (iz<0 || ix<0 || iy<0 || iz>=atom->nlocal || ix>=atom->nlocal || iy>=atom->nlocal ||
        iz==ix || iz==iy || ix==iy || atom->nspecial[i][0]!=3 ||
        atomic_num[amtype[i]]!=7 || atomic_num[amtype[iz]]<=1 ||
        atomic_num[amtype[ix]]!=1 || atomic_num[amtype[iy]]!=1 ||
        atom->nspecial[ix][0]!=1 || atom->nspecial[iy][0]!=1)
      error->one(FLERR,"Wrong NH2 atom or references");
    for (int j : {iz,ix,iy}) {
      bool bonded = false;
      for (int k=0;k<3;++k) bonded |= atom->special[i][k] == atom->tag[j];
      if (!bonded) error->one(FLERR,"Unbonded NH2 frame reference");
    }
  }
"""

DIPOLE = """
  // The local y slot on this frame stores a coefficient, never overwrite it.
  const bool nh2 = atom->ivector[index_polaxe][isite] == mnx_frame::NH2;
  double local_y = pole[isite][2];
  if (nh2) {
    mnx_frame::Frame frame;
    if (!frame.geometry(mnx_frame::NH2,atom->x,isite,zaxis2local[isite],
                        xaxis2local[isite],yaxis2local[isite]))
      error->one(FLERR,"Singular NH2 amplitude");
    local_y *= mnx_frame::height(frame);
  }
"""

INIT = """
  int *polaxe = atom->ivector[index_polaxe];
  std::vector<mnx_frame::V> nh2_field;
  for (int a=0; a<nlocal; ++a)
    if (polaxe[a] == mnx_frame::NH2) {
      nh2_field.resize(nlocal, mnx_frame::V{});
      break;
    }
"""

FIELD = """
      // The two fields are minus the derivative of the existing real-space
      // energy with respect to the two lab dipoles. The qr vectors and
      // distance factors already include the standard AMOEBA conventions.
      if (!nh2_field.empty()) {
        if (j>=nlocal) error->one(FLERR,"Unsupported NH2 ghost interaction");
        if (polaxe[i] == mnx_frame::NH2) {
          nh2_field[i][0] += term1*xr - rr3*dkx + term3*qkx;
          nh2_field[i][1] += term1*yr - rr3*dky + term3*qky;
          nh2_field[i][2] += term1*zr - rr3*dkz + term3*qkz;
        }
        if (polaxe[j] == mnx_frame::NH2) {
          nh2_field[j][0] += term2*xr - rr3*dix - term3*qix;
          nh2_field[j][1] += term2*yr - rr3*diy - term3*qiy;
          nh2_field[j][2] += term2*zr - rr3*diz - term3*qiz;
        }
      }
"""

WORK = """
    if (polaxe[i] == mnx_frame::NH2) {
      const int a=zaxis2local[i], b=xaxis2local[i], c=yaxis2local[i];
      mnx_frame::Frame frame;
      if (!frame.geometry(mnx_frame::NH2,x,i,a,b,c))
        error->one(FLERR,"Singular NH2 gradient");
      const auto add=mnx_frame::height_work(frame,nh2_field[i],fixpole->astore[i][2]);
      for (int k=0;k<3;++k) {
        f[a][k] += add[0][k];
        f[b][k] += add[1][k];
        f[c][k] += add[2][k];
        f[i][k] -= add[0][k]+add[1][k]+add[2][k];
        fiz[k] -= add[0][k];
        fix[k] -= add[1][k];
        fiy[k] -= add[2][k];
      }
    }
"""


def frame_header(s):
    s = once(s, "LINE, NORMAL, THREE };", "LINE, NORMAL, THREE, NH2 };")
    s = once(s, "  return 0;", '  if (label=="multipole-mnx-nh2") return NH2;\n  return 0;')
    s = once(s, "k<=THREE", "k<=NH2")
    s = once(
        s, "p[1]!=0 || p[2]!=0", "p[1]!=0 || (k==NH2 ? std::abs(p[2])>0.500000000001 : p[2]!=0)"
    )
    s = once(s, "k!=PAIR &&", "k!=PAIR && k!=NH2 &&")
    require(s.count("k==PAIR") == 4, "Unknown frame implementation")
    return s.replace("k==PAIR", "(k==PAIR || k==NH2)")


def local_axes(code):
    code = once(code, '#include "mnx_frame.h"', '#include "mnx_nh2.h"\n#include "comm.h"')
    point = "  if (mnx_frame::active(polaxe[i])) {"
    code = once(code, point, GUARD + point)
    point = "  // rotate the dipoles to the global coordinate frame"
    code = once(code, point, DIPOLE + point)
    return once(
        code,
        "pole[isite][j] * rotate[j-1][i-1]",
        "(j==2 ? local_y : pole[isite][j]) * rotate[j-1][i-1]",
    )


def source_field(code):
    code = once(
        code,
        '#include "comm.h"',
        '#include "comm.h"\n#include "mnx_nh2.h"\n#include "fix_store_atom.h"\n'
        '#include "error.h"\n#include <vector>',
    )
    start = "void PairAmoeba::multipole_real()"
    stop = "void PairAmoeba::multipole_kspace()"
    head, body = code.split(start)
    body, tail = body.split(stop)
    for point, addition, after in (
        ("  int nlocal = atom->nlocal;", INIT, True),
        ("      // compute the torque components for this interaction", FIELD, False),
        ("    torque2force(i,tq[i],fix,fiy,fiz,f);", WORK, True),
    ):
        body = once(body, point, point + addition if after else addition + point)
    return head + start + body + stop + tail


def overlay(src, dest):
    require(
        digest(base.__file__) == PREVIOUS and digest(base.HEADER) == AXES,
        "Need the original graph frame extension",
    )
    require(all(digest(src / k) == v for k, v in SOURCES.items()), "Different LAMMPS source")
    base.overlay(src, dest)
    shutil.copyfile(HEADER, dest / HEADER.name)
    path = dest / "mnx_frame.h"
    path.write_text(frame_header(path.read_text()))
    path = dest / "amoeba_utils.cpp"
    path.write_text(local_axes(path.read_text()))
    name = "amoeba_multipole.cpp"
    (dest / name).write_text(source_field((src / name).read_text()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    overlay(a.source, a.output)
