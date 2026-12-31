// Copyright (c) MolNex contributors. SPDX-License-Identifier: BSD-3-Clause
//
// The LAMMPS neighbour list as a molnex `pair_index`.
//
// THE ENGINE BUILDS THE LIST ONCE; THIS CLASS NEVER WALKS IT TWICE. LAMMPS
// rebuilds its list every ten to thirty steps, at cutoff + skin, and between
// rebuilds neither the list nor the atom order changes — only positions move.
// So the work is split along that line:
//
//   stage(view)   once per engine rebuild: copy the list out of LAMMPS' pages
//                 and keep it on the model's device as a superset of pairs;
//   pairs(pos)    every step: keep the staged pairs inside the model cutoff,
//                 by distance, on that device.
//
// Walking the list on the host every step — what this class did before — cost
// 6 ns per list entry on one core, 17 ms per step at 10 000 atoms and 123 ms at
// 100 000, against a model that takes under a millisecond: the deployment path
// was slower than everything it deployed.
//
// The model still receives the exact cutoff graph, freshly sized each step, as
// `src/molix/neighbor` produces it. Nothing in the deployed package changes.
//
// EDGE ORDER IS THE NEIGHBOUR-LIST ORDER, then the reversed ghost crossings
// (see `stage`). A model that needs rows sorted by (source, target) sorts
// inside its own forward. This class does not sort.

#pragma once

#include <cstdint>
#include <vector>

#include <ATen/Tensor.h>
#include <c10/core/Device.h>

#include "bridge/lammps_view.h"

namespace molnex::lammps_bridge {

/// Stages the engine's neighbour list per rebuild, filters it per step.
class GraphBridge {
 public:
  /// \param cutoff         Model cutoff in angstrom. Stored squared; every
  ///                       staged pair is refiltered against it each step.
  /// \param device         Where the staged list lives and `pairs` runs: the
  ///                       model's device.
  /// \param ghost_centres  Whether the neighbour request carried `REQ_GHOST`,
  ///                       i.e. whether `ilist` holds ghost centres behind the
  ///                       local ones. It decides how the edge set is closed
  ///                       over the ghost shell (see `stage`), and it is fixed
  ///                       with the request, at `pair_style`.
  GraphBridge(double cutoff, at::Device device, bool ghost_centres);

  /// Copy the engine's list onto the device. Call once per engine rebuild.
  ///
  /// Every centre in `view.ilist` (`inum + gnum` of them) contributes one row
  /// `(centre, neighbour)` per list entry, flag bits stripped, in list order.
  /// Nothing is filtered here: the list is the engine's superset at
  /// cutoff + skin, and `pairs` cuts it down each step.
  ///
  /// Edge Convention: column 0 is the **source**, the centre out of `ilist`;
  /// column 1 is the **target**, its neighbour — the orientation of
  /// `src/molix/neighbor`.
  ///
  /// THE EDGE SET IS CLOSED OVER THE GHOST SHELL, in one of two ways, because
  /// one builder serves both aggregation directions (a target-aggregating
  /// model needs every ghost -> local edge, a source-aggregating one every
  /// local -> ghost edge):
  ///
  /// * with ghost centres, the engine already lists every pair from both
  ///   ends, ghost-ghost pairs included — what a model of depth T > 1 needs to
  ///   carry messages through the shell;
  /// * without them, the list holds `(local, ghost)` only, and each such row
  ///   is staged a second time reversed. That is every pair with a local
  ///   endpoint and no ghost-ghost pair: exactly what the local atom energies
  ///   of a depth-1 model depend on, at a fraction of the rows.
  ///
  /// \param view  Borrowed LAMMPS atom arrays and neighbour spans.
  void stage(const LammpsView& view);

  /// The staged pairs inside the cutoff at these positions.
  ///
  /// \param pos  Positions `(atoms(), 3)` on this bridge's device, in the
  ///             model's dtype — the distance is measured in the precision
  ///             the model itself will measure it in.
  /// \returns A fresh `(E, 2)` int64 tensor on the device; `(0, 2)` when no
  ///          pair survives.
  at::Tensor pairs(const at::Tensor& pos) const;

  /// Number of atoms (local and ghost) the staged list indexes; -1 before the
  /// first `stage`. A caller that is not restaging compares it against the
  /// current `nall`: indices staged for another atom count are stale.
  int64_t atoms() const { return atoms_; }

  /// Number of staged rows, the upper bound of what `pairs` can return.
  int64_t capacity() const;

 private:
  double cutsq_;
  at::Device device_;
  bool ghost_centres_;
  int64_t atoms_ = -1;
  // The staged superset, `(S,)` int64 each, on `device_`.
  at::Tensor source_;
  at::Tensor target_;
  // Host scratch for the copy out of LAMMPS' pages, reused across rebuilds.
  std::vector<int32_t> centre_;
  std::vector<int32_t> count_;
  std::vector<int32_t> entry_;
};

}  // namespace molnex::lammps_bridge
