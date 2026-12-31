// Copyright (c) MolNex contributors. SPDX-License-Identifier: BSD-3-Clause
//
// See `graph_bridge.h` for the design notes.

#include "bridge/graph_bridge.h"

#include <algorithm>
#include <cstddef>

#include <ATen/ATen.h>

namespace molnex::lammps_bridge {

GraphBridge::GraphBridge(double cutoff, at::Device device, bool ghost_centres)
    : cutsq_(cutoff * cutoff), device_(device), ghost_centres_(ghost_centres) {}

void GraphBridge::stage(const LammpsView& view) {
  const int centres = view.inum + view.gnum;
  centre_.resize(static_cast<std::size_t>(centres));
  count_.resize(static_cast<std::size_t>(centres));
  int64_t total = 0;
  for (int ii = 0; ii < centres; ++ii) {
    const int i = view.ilist[ii];
    centre_[static_cast<std::size_t>(ii)] = i;
    count_[static_cast<std::size_t>(ii)] = view.numneigh[i];
    total += view.numneigh[i];
  }
  atoms_ = view.nall();

  const auto on_device = at::TensorOptions().dtype(at::kLong).device(device_);
  if (total == 0) {
    // An empty std::vector may hold a null data pointer, and handing that to
    // at::from_blob is undefined even for a zero-element shape.
    source_ = at::empty({0}, on_device);
    target_ = at::empty({0}, on_device);
    return;
  }

  // The one host pass: LAMMPS keeps each centre's neighbours in its own span
  // of a paged allocation, so the spans are copied end to end. Everything
  // after this line runs on the device.
  entry_.resize(static_cast<std::size_t>(total));
  int32_t* out = entry_.data();
  for (int ii = 0; ii < centres; ++ii) {
    const int i = view.ilist[ii];
    out = std::copy_n(view.firstneigh[i], view.numneigh[i], out);
  }

  const auto host = at::TensorOptions().dtype(at::kInt);
  // The flag bits LAMMPS packs into an entry are stripped with its own mask,
  // which travels as data (see LammpsView::neigh_mask).
  at::Tensor target = at::from_blob(entry_.data(), {total}, host)
                          .to(device_)
                          .bitwise_and(view.neigh_mask)
                          .to(at::kLong);
  at::Tensor source = at::repeat_interleave(
      at::from_blob(centre_.data(), {centres}, host).to(device_).to(at::kLong),
      at::from_blob(count_.data(), {centres}, host).to(device_).to(at::kLong));

  if (!ghost_centres_) {
    // Local centres only: the rows that reach a ghost are staged again,
    // reversed, so the set holds both directions of every pair with a local
    // endpoint.
    const at::Tensor crossing = target.ge(view.nlocal).nonzero().squeeze(1);
    const at::Tensor ghost = target.index_select(0, crossing);
    const at::Tensor local = source.index_select(0, crossing);
    source = at::cat({source, ghost});
    target = at::cat({target, local});
  }
  source_ = source;
  target_ = target;
}

at::Tensor GraphBridge::pairs(const at::Tensor& pos) const {
  // Required, not redundant: the engine's list is built at cutoff + skin, so
  // it always carries pairs beyond the model cutoff.
  const at::Tensor d =
      pos.index_select(0, target_) - pos.index_select(0, source_);
  const at::Tensor keep = d.square().sum(1).lt(cutsq_).nonzero().squeeze(1);
  return at::stack(
      {source_.index_select(0, keep), target_.index_select(0, keep)}, 1);
}

int64_t GraphBridge::capacity() const {
  return source_.defined() ? source_.size(0) : 0;
}

}  // namespace molnex::lammps_bridge
