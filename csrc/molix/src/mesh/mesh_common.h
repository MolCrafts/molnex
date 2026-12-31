// The particle-mesh stencil shared by the CPU and CUDA kernels of
// molix::mesh_spread / molix::mesh_gather (PME and P3M).
//
// A particle at mesh coordinate r (per axis: n * fractional coordinate) is
// assigned to `order` consecutive nodes per axis. The stencil centre and the
// offset x follow molpot's MeshInterpolator exactly: even order — base
// floor(r), x = r - (floor(r) + 1/2); odd order — base round-half-even(r),
// x = r - round(r); nodes base + 1 - (order+1)/2 + j, wrapped periodically.
// Node j's 1-D weight is the polynomial kMeshWeights[family][order][j] in x;
// its derivatives with respect to r are those in x (dx/dr = 1). A 3-D node's
// weight is the product over axes; its derivative components are
//   deriv 0: W                                   (1 component)
//   deriv 1: dW/dr_x, dW/dr_y, dW/dr_z           (3)
//   deriv 2: xx, yy, zz, xy, xz, yz              (6)

#pragma once

#include <cmath>

#include "mesh_weights.h"

#ifdef __CUDACC__
#define MOLIX_MESH_HD __host__ __device__ __forceinline__
#else
#define MOLIX_MESH_HD inline
#endif

namespace molix_mesh {

MOLIX_MESH_HD int components(int deriv) { return deriv == 0 ? 1 : (deriv == 1 ? 3 : 6); }

MOLIX_MESH_HD int wrap(int v, int n) {
  const int m = v % n;
  return m < 0 ? m + n : m;
}

/// One axis: the first node and, per node, the weight and its first two
/// derivatives with respect to r.
template <typename T>
MOLIX_MESH_HD void axis_weights(int family, int order, T r, int* first, T* w, T* dw, T* d2w) {
  T centre;
  T x;
  if (order % 2 == 0) {
    centre = floor(r);
    x = r - (centre + T(0.5));
  } else {
    centre = nearbyint(r);  // round half to even, as torch.round
    x = r - centre;
  }
  *first = static_cast<int>(centre) + 1 - (order + 1) / 2;
  for (int j = 0; j < order; ++j) {
#ifdef __CUDA_ARCH__
    const double* c = kMeshWeightsDevice[family][order][j];
#else
    const double* c = kMeshWeights[family][order][j];
#endif
    T v = T(0), d = T(0), dd = T(0);
    for (int k = order - 1; k >= 0; --k) {  // Horner, with the two derivatives
      dd = dd * x + T(2) * d;
      d = d * x + v;
      v = v * x + static_cast<T>(c[k]);
    }
    w[j] = v;
    dw[j] = d;
    d2w[j] = dd;
  }
}

/// The derivative components (see the header) of one 3-D node.
template <typename T>
MOLIX_MESH_HD void node_components(int deriv, T wx, T wy, T wz, T dx, T dy, T dz, T ddx, T ddy,
                                   T ddz, T* out) {
  if (deriv == 0) {
    out[0] = wx * wy * wz;
  } else if (deriv == 1) {
    out[0] = dx * wy * wz;
    out[1] = wx * dy * wz;
    out[2] = wx * wy * dz;
  } else {
    out[0] = ddx * wy * wz;
    out[1] = wx * ddy * wz;
    out[2] = wx * wy * ddz;
    out[3] = dx * dy * wz;
    out[4] = dx * wy * dz;
    out[5] = wx * dy * dz;
  }
}

}  // namespace molix_mesh
