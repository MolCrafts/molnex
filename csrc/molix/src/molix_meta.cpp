// Meta-tensor implementations for `molix` ops.
//
// Meta kernels return empty tensors with correct shape/dtype but no data.
// They are required for torch.compile / FakeTensor tracing — without them
// the compiler cannot trace through `torch.ops.molix.*` calls and will
// either fall back to eager execution (losing fusion opportunities) or
// raise "No fake impl registered" errors in strict modes.
//
// Keep this file in sync with the schema in `molix_library.cpp`.

#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>
#include <tuple>

using torch::Scalar;
using torch::Tensor;

namespace {

std::tuple<Tensor, Tensor, Tensor, Tensor> get_neighbor_pairs_meta(
    const Tensor& positions,
    const Scalar& /*cutoff*/,
    const Scalar& max_num_pairs,
    const Tensor& /*box_vectors*/
) {
    const int64_t n = positions.sym_size(0).guard_int(__FILE__, __LINE__);
    const int64_t mnp = max_num_pairs.toLong();
    const int64_t width = (mnp == -1) ? n * (n - 1) / 2 : mnp;

    auto pos_opts = positions.options();
    auto int_opts = pos_opts.dtype(torch::kInt32);
    return {
        torch::empty({2, width}, int_opts),
        torch::empty({width, 3}, pos_opts),
        torch::empty({width}, pos_opts),
        torch::empty({1}, int_opts),
    };
}

std::tuple<Tensor, Tensor, Tensor, Tensor> neighbor_pairs_meta(
    const Tensor& positions,
    const Tensor& /*batch_ptr*/,
    const Tensor& /*cell*/,
    const Tensor& /*pbc*/,
    double /*cutoff*/,
    c10::SymInt max_pairs,
    bool /*half*/
) {
    const auto index_opts = positions.options().dtype(torch::kInt64);
    return {
        at::empty_symint({max_pairs, 2}, index_opts),
        at::empty_symint({max_pairs, 3}, positions.options().dtype(torch::kInt32)),
        torch::empty({1}, index_opts),
        torch::empty({1}, index_opts),
    };
}

Tensor scatter_sum_meta(
    const Tensor& src,
    const Tensor& /*index*/,
    c10::SymInt dim_size
) {
    // FakeTensor / dynamo traces with symbolic sizes and strides.
    // ``src.sizes()`` / ``numel()`` throw on those tensors; use SymInt.
    auto sizes = src.sym_sizes().vec();
    if (sizes.empty()) {
        sizes.emplace_back(dim_size);
    } else {
        sizes[0] = dim_size;
    }
    return at::empty_symint(sizes, src.options());
}

Tensor mesh_spread_meta(
    const Tensor& /*rel*/,
    const Tensor& coef,
    c10::SymInt nx, c10::SymInt ny, c10::SymInt nz,
    int64_t /*order*/, int64_t /*family*/, int64_t /*deriv*/
) {
    return at::empty_symint({coef.sym_size(2), nx, ny, nz}, coef.options());
}

Tensor mesh_gather_meta(
    const Tensor& rel,
    const Tensor& mesh,
    int64_t /*order*/, int64_t /*family*/, int64_t deriv
) {
    const int64_t components = deriv == 0 ? 1 : (deriv == 1 ? 3 : 6);
    return at::empty_symint({rel.sym_size(0), c10::SymInt(components), mesh.sym_size(0)},
                            mesh.options());
}

}  // namespace

TORCH_LIBRARY_IMPL(molix, Meta, m) {
    m.impl("mesh_spread", &mesh_spread_meta);
    m.impl("mesh_gather", &mesh_gather_meta);
    m.impl("get_neighbor_pairs", &get_neighbor_pairs_meta);
    m.impl("neighbor_pairs", &neighbor_pairs_meta);
    m.impl("scatter_sum", &scatter_sum_meta);
}
