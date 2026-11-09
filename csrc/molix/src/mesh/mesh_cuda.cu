// CUDA kernels of molix::mesh_spread / molix::mesh_gather — the particle-mesh
// transfer of PME (Lagrange) and P3M (B-spline). Same stencil and arithmetic
// as mesh_cpu.cpp (see there for the contract); one thread per (particle,
// channel): the three 1-D weight sets live in registers, a spread adds into
// the mesh with atomics, a gather accumulates its D components locally. The
// stencil and the per-thread sums are double whatever the data type: the
// derivative stencils sum to zero analytically, and float32 weights leave a
// residue a force or virial would carry.

#include <ATen/Dispatch.h>
#include <ATen/cuda/Atomic.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/all.h>
#include <torch/library.h>

#include "mesh_checks.h"
#include "mesh_common.h"

using torch::Tensor;

namespace {

constexpr int kBlock = 128;

template <typename T>
__device__ __forceinline__ void stencil(const T* rel, int64_t i, int family, int order, int* f,
                                        double* w, double* dw, double* ddw) {
  using namespace molix_mesh;
  axis_weights(family, order, static_cast<double>(rel[3 * i + 0]), &f[0], w, dw, ddw);
  axis_weights(family, order, static_cast<double>(rel[3 * i + 1]), &f[1], w + kMaxOrder,
               dw + kMaxOrder, ddw + kMaxOrder);
  axis_weights(family, order, static_cast<double>(rel[3 * i + 2]), &f[2], w + 2 * kMaxOrder,
               dw + 2 * kMaxOrder, ddw + 2 * kMaxOrder);
}

template <typename T>
__global__ void spread_kernel(const T* __restrict__ rel, const T* __restrict__ coef,
                              T* __restrict__ mesh, int64_t n, int64_t C, int D, int nx, int ny,
                              int nz, int order, int family, int deriv) {
  using namespace molix_mesh;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n * C) return;
  const int64_t i = t / C, c = t % C;
  int f[3];
  double w[3 * kMaxOrder], dw[3 * kMaxOrder], ddw[3 * kMaxOrder];
  stencil(rel, i, family, order, f, w, dw, ddw);
  double k[6];
  for (int d = 0; d < D; ++d) k[d] = coef[(i * D + d) * C + c];
  const int64_t plane = static_cast<int64_t>(nx) * ny * nz;
  T* out = mesh + c * plane;
  for (int a = 0; a < order; ++a) {
    const int ix = wrap(f[0] + a, nx);
    for (int b = 0; b < order; ++b) {
      const int iy = wrap(f[1] + b, ny);
      for (int g = 0; g < order; ++g) {
        const int iz = wrap(f[2] + g, nz);
        double comp[6];
        node_components(deriv, w[a], w[kMaxOrder + b], w[2 * kMaxOrder + g], dw[a],
                        dw[kMaxOrder + b], dw[2 * kMaxOrder + g], ddw[a], ddw[kMaxOrder + b],
                        ddw[2 * kMaxOrder + g], comp);
        double acc = 0.0;
        for (int d = 0; d < D; ++d) acc += k[d] * comp[d];
        gpuAtomicAdd(out + (static_cast<int64_t>(ix) * ny + iy) * nz + iz, static_cast<T>(acc));
      }
    }
  }
}

template <typename T>
__global__ void gather_kernel(const T* __restrict__ rel, const T* __restrict__ mesh,
                              T* __restrict__ out, int64_t n, int64_t C, int D, int nx, int ny,
                              int nz, int order, int family, int deriv) {
  using namespace molix_mesh;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n * C) return;
  const int64_t i = t / C, c = t % C;
  int f[3];
  double w[3 * kMaxOrder], dw[3 * kMaxOrder], ddw[3 * kMaxOrder];
  stencil(rel, i, family, order, f, w, dw, ddw);
  const int64_t plane = static_cast<int64_t>(nx) * ny * nz;
  const T* in = mesh + c * plane;
  double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int a = 0; a < order; ++a) {
    const int ix = wrap(f[0] + a, nx);
    for (int b = 0; b < order; ++b) {
      const int iy = wrap(f[1] + b, ny);
      for (int g = 0; g < order; ++g) {
        const int iz = wrap(f[2] + g, nz);
        double comp[6];
        node_components(deriv, w[a], w[kMaxOrder + b], w[2 * kMaxOrder + g], dw[a],
                        dw[kMaxOrder + b], dw[2 * kMaxOrder + g], ddw[a], ddw[kMaxOrder + b],
                        ddw[2 * kMaxOrder + g], comp);
        const double m = in[(static_cast<int64_t>(ix) * ny + iy) * nz + iz];
        for (int d = 0; d < D; ++d) acc[d] += comp[d] * m;
      }
    }
  }
  for (int d = 0; d < D; ++d) out[(i * D + d) * C + c] = static_cast<T>(acc[d]);
}

int blocks(int64_t work) { return static_cast<int>((work + kBlock - 1) / kBlock); }

Tensor mesh_spread_cuda(const Tensor& rel, const Tensor& coef, int64_t nx, int64_t ny, int64_t nz,
                        int64_t order, int64_t family, int64_t deriv) {
  molix_mesh::check_stencil(order, family, deriv);
  molix_mesh::check_rel(rel);
  const int D = molix_mesh::components(static_cast<int>(deriv));
  TORCH_CHECK(coef.dim() == 3 && coef.size(0) == rel.size(0) && coef.size(1) == D,
              "mesh_spread: coef must be (n, ", D, ", C) for deriv ", deriv, ", got ", coef.sizes());
  TORCH_CHECK(coef.scalar_type() == rel.scalar_type(), "mesh_spread: rel and coef dtypes differ");
  const c10::cuda::CUDAGuard guard(rel.device());
  const Tensor r = rel.contiguous();
  const Tensor k = coef.contiguous();
  Tensor mesh = torch::zeros({coef.size(2), nx, ny, nz}, coef.options());
  const int64_t work = rel.size(0) * coef.size(2);
  if (work == 0) return mesh;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(rel.scalar_type(), "molix::mesh_spread", [&] {
    spread_kernel<scalar_t><<<blocks(work), kBlock, 0, stream>>>(
        r.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), mesh.data_ptr<scalar_t>(), rel.size(0),
        coef.size(2), D, nx, ny, nz, order, family, deriv);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return mesh;
}

Tensor mesh_gather_cuda(const Tensor& rel, const Tensor& mesh, int64_t order, int64_t family,
                        int64_t deriv) {
  molix_mesh::check_stencil(order, family, deriv);
  molix_mesh::check_rel(rel);
  TORCH_CHECK(mesh.dim() == 4, "mesh_gather: mesh must be (C, nx, ny, nz), got ", mesh.sizes());
  TORCH_CHECK(mesh.scalar_type() == rel.scalar_type(), "mesh_gather: rel and mesh dtypes differ");
  const int D = molix_mesh::components(static_cast<int>(deriv));
  const c10::cuda::CUDAGuard guard(rel.device());
  const Tensor r = rel.contiguous();
  const Tensor m = mesh.contiguous();
  Tensor out = torch::empty({rel.size(0), D, mesh.size(0)}, mesh.options());
  const int64_t work = rel.size(0) * mesh.size(0);
  if (work == 0) return out;
  const auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(rel.scalar_type(), "molix::mesh_gather", [&] {
    gather_kernel<scalar_t><<<blocks(work), kBlock, 0, stream>>>(
        r.data_ptr<scalar_t>(), m.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), rel.size(0),
        mesh.size(0), D, mesh.size(1), mesh.size(2), mesh.size(3), order, family, deriv);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(molix, CUDA, m) {
  m.impl("mesh_spread", &mesh_spread_cuda);
  m.impl("mesh_gather", &mesh_gather_cuda);
}
