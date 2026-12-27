// Adaptive voxel map (sec:adaptive-voxels) and free-space votes against it (sec:fs-votes).
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cstdint>
#include <vector>

#include "twinlidar/spline.hpp"

namespace twinlidar {

/// sigma_r (m) and sigma_perp (rad) of eq:point-cov.
struct Noise {
  double sigma_r;
  double sigma_perp;

  /// sigma_n^2 (m^2) of eq:normal-variance for cos(gamma) = ``cos`` and range r (m).
  [[nodiscard]] double normal_variance(double cos, double r) const {
    const double c2 = std::min(cos * cos, 1.0);
    const double sp = sigma_perp * r;
    return sigma_r * sigma_r * c2 + sp * sp * (1.0 - c2);
  }
};

/// Thresholds of eq:planarity and the grid.
struct VoxelOptions {
  double root_m;     ///< s_0 (m)
  int subdivisions;  ///< smallest voxel s_0 / 2^subdivisions
  std::int64_t min_points;
  double kappa;
  double min_extent_fraction;
  double grid_offset_m;  ///< grid origin on every axis (m)
};

/// A planar leaf voxel (all in W).
struct Leaf {
  Vec3 lo;         ///< lowest corner (m)
  double size;     ///< edge (m)
  Vec3 centre;     ///< weighted centroid (m)
  Vec3 normal;     ///< eigenvector of the smallest eigenvalue
  Vec3 lam;        ///< eigenvalues of A_v / W_v, ascending (m^2)
  std::int64_t n;  ///< returns
  double weight;   ///< W_v (1/m^2)
};

/// Builds the planar leaves of the returns with use[i] != 0.
///
/// x: returns (m, W); u: unit ray directions (W); r: ranges (m). ``leaf_of`` gets, per
/// return, its index into the result or -1. Leaves are ordered by root voxel, then by
/// octant, so the result does not depend on the number of threads.
std::vector<Leaf> build_leaves(const Eigen::Ref<const RowMatX3>& x,
                               const Eigen::Ref<const RowMatX3>& u, const double* r,
                               const bool* use, const VoxelOptions& opt, const Noise& noise,
                               std::int64_t* leaf_of);

/// Geometry of the leaves for the votes; row v belongs to leaf v.
struct LeafPlanes {
  Eigen::Ref<const RowMatX3> lo;           ///< lowest corners (m)
  Eigen::Ref<const Eigen::VectorXd> size;  ///< edges (m)
  Eigen::Ref<const RowMatX3> centre;       ///< points on the planes (m)
  Eigen::Ref<const RowMatX3> normal;       ///< unit normals
};

/// Illegal crossings of each leaf (sec:fs-votes), by a 3D DDA over the root voxels.
///
/// support: sorted packed (leaf, sub-cell) keys, 6 bits per axis, sub-cells of edge
/// ``subcell_m`` counted from the leaf's lowest corner. o, u, r: ray origins (m), unit
/// directions and ranges (m), in W. margin_floor_m: floor of the margin
/// m = max(3 sigma_n, floor), compared with the depth behind the plane. ``through`` gets one
/// count per leaf.
void through_counts(double root_m, double grid_offset_m, const LeafPlanes& leaves,
                    const std::vector<std::int64_t>& support, const Eigen::Ref<const RowMatX3>& o,
                    const Eigen::Ref<const RowMatX3>& u, const double* r, double subcell_m,
                    double margin_floor_m, const Noise& noise, std::int64_t* through);

}  // namespace twinlidar
