// Continuous polar amplitude for three equivalent neighbours. The
// quadrupole and all rotational derivatives use the normal of the triangle.
#ifndef MNX_THREE_H
#define MNX_THREE_H

#include "mnx_nh2.h"

namespace mnx_frame {
inline bool amplitude(int k) { return k==NH2 || k==THREE_C2; }

inline double signed_height(const Frame &a) {
  return dot(a.z,a.u+a.v+a.w);
}

inline double smooth_amplitude(const Frame &a) {
  const double s=signed_height(a);
  const double x=std::fmax(-1.0,std::fmin(1.0,s));
  const double t=x*x;
  return x*(15.+t*(3.*t-10.))/8.;
}

// For A=(u-v) x (w-v), n=unit(A), s=n.(u+v+w), the normal's
// contribution to ds is dA.[(I-nn')(u+v+w)/|A|].
inline std::array<V,3> three_work(const Frame &a, V field, double m) {
  const double s=signed_height(a);
  if (std::abs(s)>=1.) return {};
  const double k=1.-s*s;
  const double scale=m*dot(field,a.z)*(15./8.)*k*k;
  const V g=transverse(a.u+a.v+a.w,a.z)*(1./a.lz);
  const V left=cross(a.w-a.v,g), right=cross(g,a.u-a.v);
  return {transverse(a.z+left,a.u)*(scale/a.lu),
          transverse(a.z-left-right,a.v)*(scale/a.lv),
          transverse(a.z+right,a.w)*(scale/a.lw)};
}
}
#endif
