// Rays passing through small cells close to earlier returns (sec:motion-check).
#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>

#include "twinlidar/spline.hpp"

namespace twinlidar {

/// Cells holding non-planar returns; points start[c] .. start[c + 1] - 1 belong to cell c.
struct MotionCells {
  Eigen::Index n;                ///< number of cells
  const std::int64_t* key;       ///< packed cell indices (21 bits per axis), shape (n,)
  const std::int64_t* start;     ///< shape (n + 1,)
  Eigen::Ref<const RowMatX3> x;  ///< the returns, sorted by cell (m, W)
  double cell_m;                 ///< cell edge (m)
  double grid_offset_m;          ///< grid origin on every axis (m)
};

/// One pass of a ray through a cell.
struct CellPass {
  std::int64_t ray;
  std::int64_t cell;
};

/// Every (ray, cell) such that the ray traverses the cell, ends at least ``beyond_m`` behind
/// the cell's far side along the ray, and comes within ``near_m`` of a return of the cell.
///
/// o, u, r: ray origins (m), unit directions and ranges (m), in W. The result is ordered by
/// ray, and along each ray by distance, whatever the number of threads.
std::vector<CellPass> cell_passes(const MotionCells& cells, const Eigen::Ref<const RowMatX3>& o,
                                  const Eigen::Ref<const RowMatX3>& u, const double* r,
                                  double near_m, double beyond_m);

}  // namespace twinlidar
