// Analytic amplitude of a dipole along the y axis of the NH2 pair frame.
#ifndef MNX_NH2_H
#define MNX_NH2_H

#include "mnx_frame.h"

namespace mnx_frame {

inline double height(const Frame &a) {
  return 0.5*dot(a.y,a.v+a.w);
}

// t=y.b, b=(v+w)/2, y=unit(u cross (v-w)). Rotate the actual dipole by
// the usual torque rule. These additional forces account only for dt.
inline std::array<V,3> height_work(const Frame &a, V field, double gamma) {
  const double scale=gamma*dot(field,a.y);
  const V r=a.v-a.w;
  const V g=transverse((a.v+a.w)*0.5,a.y)*(scale/a.lx);
  const V gx=cross(g,a.u), gb=a.y*(0.5*scale);
  return {transverse(cross(r,g),a.u)*(1./a.lu),
          transverse(gb+gx,a.v)*(1./a.lv),
          transverse(gb-gx,a.w)*(1./a.lw)};
}
}
#endif
