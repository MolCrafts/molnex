// Local frame mathematics for isolated AMOEBA builds. No atom or engine state.
#ifndef MNX_GRAPH_FRAME_H
#define MNX_GRAPH_FRAME_H

#include <array>
#include <cmath>
#include <string>

namespace mnx_frame {
using V = std::array<double,3>;
enum Kind { PAIR=6, LINE, NORMAL, THREE };

inline int kind(const std::string &label) {
  if (label=="multipole-mnx-pair") return PAIR;
  if (label=="multipole-mnx-line") return LINE;
  if (label=="multipole-mnx-normal") return NORMAL;
  if (label=="multipole-mnx-three") return THREE;
  return 0;
}
inline bool active(int k) { return k>=PAIR && k<=THREE; }

inline bool permitted(int k, const double *p) {
  for (int i=0; i<13; ++i) if (!std::isfinite(p[i])) return false;
  if (p[1]!=0 || p[2]!=0 || p[5]!=0 || p[6]!=0 || p[9]!=0) return false;
  if ((k==LINE || k==NORMAL) && p[3]!=0) return false;
  if (k!=PAIR && p[4]!=p[8]) return false;
  return std::abs(p[4]+p[8]+p[12])<1e-10;
}

inline V operator+(V a,V b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
inline V operator-(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
inline V operator*(V a,double s) { return {a[0]*s,a[1]*s,a[2]*s}; }
inline double dot(V a,V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline V cross(V a,V b) {
  return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline V transverse(V t,V z) { return t-z*dot(t,z); }
inline bool unit(V &v,double &length) {
  length=std::sqrt(dot(v,v));
  if (!std::isfinite(length) || length<=1.0e-6) return false;
  v=v*(1.0/length);
  return true;
}
inline V vector(const double *p) { return {p[0],p[1],p[2]}; }

struct Frame {
  int k;
  V u{},v{},w{},z{},x{},y{};
  double lu=0,lv=0,lw=0,lz=0,lx=0;

  // a,b,c are site-to-reference displacements in z,x,y order.
  bool set(int mode,V a,V b,V c) {
    k=mode;
    u=a; v=b; w=c;
    if (!active(k) || !unit(u,lu) || !unit(v,lv) || (k!=LINE && !unit(w,lw)))
      return false;
    if (k==PAIR) z=u;
    if (k==LINE) z=u-v;
    if (k==NORMAL) z=cross(u-v,w-v);
    if (k==THREE) z=u+v+w;
    if (!unit(z,lz)) return false;
    // Only PAIR has a transverse anisotropy. Other supported tensors
    // are independent of rotations about z.
    V t = (k==PAIR) ? v-w :
      (std::abs(z[0])<0.8 ? V{1.,0.,0.} : V{0.,1.,0.});
    x=transverse(t,z);
    if (!unit(x,lx)) return false;
    y=cross(z,x);
    return true;
  }

  bool geometry(int mode,double **positions,int center,int a,int b,int c) {
    const V p=vector(positions[center]);
    return set(mode,vector(positions[a])-p,vector(positions[b])-p,vector(positions[c])-p);
  }

  // Virtual work t.dOmega = (t cross z).dz + (t.z)(y.dx).
  // Return actual forces on the three references. Translation fixes the center.
  std::array<V,3> forces(V torque) const {
    V gz=cross(torque,z), gu{},gv{},gw{};
    if (k==PAIR) {
      const V raw=v-w;
      const V g=y*(dot(torque,z)/lx);
      gz=gz-g*dot(raw,z)-raw*dot(g,z);
      gv=transverse(g,z);
      gw=gv*(-1.);
    }
    const V work=transverse(gz,z)*(1.0/lz);
    if (k==PAIR) gu=work;
    if (k==LINE) { gu=work; gv=work*(-1.); }
    if (k==NORMAL) {
      gu=cross(w-v,work);
      gw=cross(work,u-v);
      gv=(gu+gw)*(-1.);
    }
    if (k==THREE) gu=gv=gw=work;
    return {transverse(gu,u)*(1.0/lu),transverse(gv,v)*(1.0/lv),
            k==LINE ? V{} : transverse(gw,w)*(1.0/lw)};
  }
};
}
#endif
