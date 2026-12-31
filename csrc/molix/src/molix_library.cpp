// Central schema registration for the `molix` torch custom op library.
//
// Every op exposed via `torch.ops.molix.*` declares its schema here so that
// new contributors have a single place to look when adding or renaming an op.
// Device-specific implementations live alongside their kernels and register
// via TORCH_LIBRARY_IMPL(molix, ...).
//
// Contract for new ops:
//   1. Add the schema in this file.
//   2. Provide CPU + CUDA + Meta impls in src/<domain>/.
//   3. Register autograd in the Python wrapper (``torch.library.register_autograd``)
//      so dynamo does not trace into CUDA ``data_ptr()``.
//   4. Add a thin Python wrapper in src/molix/F/<domain>.py that handles
//      dtype / shape assertions before calling torch.ops.molix.<name>.

#include <torch/all.h>
#include <torch/library.h>

// What a deployed package records for this library (molix.deploy metadata) and
// what molnex's C++ runtime checks before loading it: the version of the
// operator schemas below. Bump it whenever a schema changes.
extern "C" const char* molnex_op_library_requirement() { return "molix_ops==4"; }

TORCH_LIBRARY(molix, m) {
    // ── Geometry ───────────────────────────────────────────────────────
    // O(N^2) pair enumeration with optional triclinic PBC. Returns a fixed-
    // width (2, max_num_pairs) view padded with -1 / NaN beyond the actual
    // count so shapes stay static for downstream ops. `num_pairs` reports
    // the actual count within cutoff (self-interactions excluded).
    m.def(
        "get_neighbor_pairs("
        "Tensor positions, Scalar cutoff, Scalar max_num_pairs, Tensor box_vectors"
        ") -> (Tensor neighbors, Tensor deltas, Tensor distances, Tensor num_pairs)"
    );

    // Batched cutoff search over every periodic image, fixed capacity: rows
    // [0, min(num_pairs, max_pairs)) are the live pairs, source-major and in a
    // deterministic order; the rest are self-loops (k mod N, k mod N) with zero
    // shift. `cell_shifts` are int32 lattice translations of the target:
    // pair_diff = pos[t] - pos[s] + cell_shifts @ cell[b]. `num_pairs` is the
    // true total (it may exceed max_pairs); `status` is an int64 bit word
    // (molix.neighbor.SearchStatus). No output shape depends on data.
    m.def(
        "neighbor_pairs("
        "Tensor positions, Tensor batch_ptr, Tensor cell, Tensor pbc, "
        "float cutoff, SymInt max_pairs, bool half"
        ") -> (Tensor pair_index, Tensor cell_shifts, Tensor num_pairs, Tensor status)"
    );

    // ── Particle-mesh transfer (PME: Lagrange, family 0; P3M: B-spline, 1) ──
    // `rel` (n, 3) are mesh coordinates (n_axis * fractional), computed and
    // differentiated by the caller; the ops are the stencil only. D = 1 / 3 / 6
    // derivative components of the node weights for deriv 0 / 1 / 2 (value;
    // d/dr_x,y,z; xx yy zz xy xz yz). spread and gather are adjoint at each
    // deriv, which is how their autograd (molix.F.mesh) composes forces,
    // virials and the second derivatives a force loss needs.
    m.def(
        "mesh_spread(Tensor rel, Tensor coef, SymInt nx, SymInt ny, SymInt nz, "
        "int order, int family, int deriv) -> Tensor"
    );
    m.def("mesh_gather(Tensor rel, Tensor mesh, int order, int family, int deriv) -> Tensor");

    // ── Scatter ────────────────────────────────────────────────────────
    // Streaming scatter-add along dim 0: ``out[index[e]] += src[e]``.
    // Workspace is the output ``(dim_size, *src.shape[1:])`` only — no
    // ``(N, tile)`` scratch. Same primitive as pytorch_scatter ``scatter_add``
    // (unsorted COO); backward is gather ``grad_out[index]``. ``dim_size`` is
    // a SymInt so an exported graph keeps the output row count symbolic.
    m.def("scatter_sum(Tensor src, Tensor index, SymInt dim_size) -> Tensor");

}
