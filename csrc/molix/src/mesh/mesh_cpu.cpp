// CPU kernels of molix::mesh_spread / molix::mesh_gather — the particle-mesh
// transfer of PME (Lagrange) and P3M (B-spline). Reference implementation:
// the same stencil (mesh_common.h) and the same arithmetic as the CUDA one.
//
//   mesh_spread(rel (n,3), coef (n,D,C), nx, ny, nz, order, family, deriv)
//       -> mesh (C, nx, ny, nz):  mesh[c, node] = sum_i sum_d coef[i,d,c] W_d(rel_i, node)
//   mesh_gather(rel (n,3), mesh (C,nx,ny,nz), order, family, deriv)
//       -> (n, D, C):              out[i,d,c] = sum_node W_d(rel_i, node) mesh[c, node]
//
// D = 1 / 3 / 6 for deriv 0 / 1 / 2. Stencils and sums in double whatever the
// data type (see mesh_cuda.cu). The two are adjoint for each deriv, which
// is what their autograd (molix.F.mesh) composes into every first and second
// derivative.

#include <torch/all.h>
#include <torch/library.h>

#include <vector>

#include "mesh_checks.h"
#include "mesh_common.h"

using torch::Tensor;

namespace {

template <typename T>
void spread_cpu(const T* rel, const T* coef, T* mesh, int64_t n, int64_t C, int D, int nx, int ny,
                int nz, int order, int family, int deriv) {
  using namespace molix_mesh;
  const int64_t plane = static_cast<int64_t>(nx) * ny * nz;
  for (int64_t i = 0; i < n; ++i) {
    int fx, fy, fz;
    double wx[kMaxOrder], wy[kMaxOrder], wz[kMaxOrder], dx[kMaxOrder], dy[kMaxOrder],
        dz[kMaxOrder], ddx[kMaxOrder], ddy[kMaxOrder], ddz[kMaxOrder];
    axis_weights(family, order, static_cast<double>(rel[3 * i + 0]), &fx, wx, dx, ddx);
    axis_weights(family, order, static_cast<double>(rel[3 * i + 1]), &fy, wy, dy, ddy);
    axis_weights(family, order, static_cast<double>(rel[3 * i + 2]), &fz, wz, dz, ddz);
    const T* ci = coef + i * D * C;
    for (int a = 0; a < order; ++a) {
      const int ix = wrap(fx + a, nx);
      for (int b = 0; b < order; ++b) {
        const int iy = wrap(fy + b, ny);
        for (int g = 0; g < order; ++g) {
          const int iz = wrap(fz + g, nz);
          double comp[6];
          node_components(deriv, wx[a], wy[b], wz[g], dx[a], dy[b], dz[g], ddx[a], ddy[b], ddz[g],
                          comp);
          const int64_t node = (static_cast<int64_t>(ix) * ny + iy) * nz + iz;
          for (int64_t c = 0; c < C; ++c) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) acc += static_cast<double>(ci[d * C + c]) * comp[d];
            mesh[c * plane + node] += static_cast<T>(acc);
          }
        }
      }
    }
  }
}

template <typename T>
void gather_cpu(const T* rel, const T* mesh, T* out, int64_t n, int64_t C, int D, int nx, int ny,
                int nz, int order, int family, int deriv) {
  using namespace molix_mesh;
  const int64_t plane = static_cast<int64_t>(nx) * ny * nz;
  for (int64_t i = 0; i < n; ++i) {
    int fx, fy, fz;
    double wx[kMaxOrder], wy[kMaxOrder], wz[kMaxOrder], dx[kMaxOrder], dy[kMaxOrder],
        dz[kMaxOrder], ddx[kMaxOrder], ddy[kMaxOrder], ddz[kMaxOrder];
    axis_weights(family, order, static_cast<double>(rel[3 * i + 0]), &fx, wx, dx, ddx);
    axis_weights(family, order, static_cast<double>(rel[3 * i + 1]), &fy, wy, dy, ddy);
    axis_weights(family, order, static_cast<double>(rel[3 * i + 2]), &fz, wz, dz, ddz);
    std::vector<double> acc(static_cast<size_t>(D * C), 0.0);
    for (int a = 0; a < order; ++a) {
      const int ix = wrap(fx + a, nx);
      for (int b = 0; b < order; ++b) {
        const int iy = wrap(fy + b, ny);
        for (int g = 0; g < order; ++g) {
          const int iz = wrap(fz + g, nz);
          double comp[6];
          node_components(deriv, wx[a], wy[b], wz[g], dx[a], dy[b], dz[g], ddx[a], ddy[b], ddz[g],
                          comp);
          const int64_t node = (static_cast<int64_t>(ix) * ny + iy) * nz + iz;
          for (int64_t c = 0; c < C; ++c) {
            const double m = mesh[c * plane + node];
            for (int d = 0; d < D; ++d) acc[d * C + c] += comp[d] * m;
          }
        }
      }
    }
    T* oi = out + i * D * C;
    for (int64_t k = 0; k < D * C; ++k) oi[k] = static_cast<T>(acc[k]);
  }
}

Tensor mesh_spread_cpu(const Tensor& rel, const Tensor& coef, int64_t nx, int64_t ny, int64_t nz,
                       int64_t order, int64_t family, int64_t deriv) {
  molix_mesh::check_stencil(order, family, deriv);
  molix_mesh::check_rel(rel);
  const int D = molix_mesh::components(static_cast<int>(deriv));
  TORCH_CHECK(coef.dim() == 3 && coef.size(0) == rel.size(0) && coef.size(1) == D,
              "mesh_spread: coef must be (n, ", D, ", C) for deriv ", deriv, ", got ", coef.sizes());
  TORCH_CHECK(coef.scalar_type() == rel.scalar_type(), "mesh_spread: rel and coef dtypes differ");
  const Tensor r = rel.contiguous();
  const Tensor k = coef.contiguous();
  Tensor mesh = torch::zeros({coef.size(2), nx, ny, nz}, coef.options());
  AT_DISPATCH_FLOATING_TYPES(rel.scalar_type(), "molix::mesh_spread", [&] {
    spread_cpu<scalar_t>(r.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), mesh.data_ptr<scalar_t>(),
                         rel.size(0), coef.size(2), D, nx, ny, nz, order, family, deriv);
  });
  return mesh;
}

Tensor mesh_gather_cpu(const Tensor& rel, const Tensor& mesh, int64_t order, int64_t family,
                       int64_t deriv) {
  molix_mesh::check_stencil(order, family, deriv);
  molix_mesh::check_rel(rel);
  TORCH_CHECK(mesh.dim() == 4, "mesh_gather: mesh must be (C, nx, ny, nz), got ", mesh.sizes());
  TORCH_CHECK(mesh.scalar_type() == rel.scalar_type(), "mesh_gather: rel and mesh dtypes differ");
  const int D = molix_mesh::components(static_cast<int>(deriv));
  const Tensor r = rel.contiguous();
  const Tensor m = mesh.contiguous();
  Tensor out = torch::zeros({rel.size(0), D, mesh.size(0)}, mesh.options());
  AT_DISPATCH_FLOATING_TYPES(rel.scalar_type(), "molix::mesh_gather", [&] {
    gather_cpu<scalar_t>(r.data_ptr<scalar_t>(), m.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                         rel.size(0), mesh.size(0), D, mesh.size(1), mesh.size(2), mesh.size(3),
                         order, family, deriv);
  });
  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(molix, CPU, m) {
  m.impl("mesh_spread", &mesh_spread_cpu);
  m.impl("mesh_gather", &mesh_gather_cpu);
}
