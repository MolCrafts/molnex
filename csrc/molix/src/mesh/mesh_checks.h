// Argument checks shared by the CPU and CUDA entry points of
// molix::mesh_spread / molix::mesh_gather (host only).

#pragma once

#include <torch/all.h>

#include "mesh_common.h"

namespace molix_mesh {

inline void check_stencil(int64_t order, int64_t family, int64_t deriv) {
  TORCH_CHECK(family == 0 || family == 1,
              "mesh: family must be 0 (Lagrange, PME) or 1 (B-spline, P3M), got ", family);
  TORCH_CHECK(family != 0 || (order >= 3 && order <= 7),
              "mesh: Lagrange order must be 3..7, got ", order);
  TORCH_CHECK(family != 1 || (order >= 1 && order <= 5),
              "mesh: P3M order must be 1..5, got ", order);
  TORCH_CHECK(deriv >= 0 && deriv <= 2, "mesh: deriv must be 0, 1 or 2, got ", deriv);
}

inline void check_rel(const torch::Tensor& rel) {
  TORCH_CHECK(rel.dim() == 2 && rel.size(1) == 3, "mesh: rel must be (n, 3), got ", rel.sizes());
  TORCH_CHECK(rel.is_floating_point(), "mesh: rel must be floating point");
}

}  // namespace molix_mesh
