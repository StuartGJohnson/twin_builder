// Integer cells of a regular grid: packing and ray traversal.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace twinlidar {

constexpr int kAxisBits = 21;  ///< cell index bits per axis, as twinlidar.init.voxel_map
constexpr std::int64_t kAxisOffset = std::int64_t{1} << (kAxisBits - 1);

/// Packed key of cell (i, j, k), each in [-2^20, 2^20).
inline std::int64_t pack_voxel(std::int64_t i, std::int64_t j, std::int64_t k) {
  return ((i + kAxisOffset) << (2 * kAxisBits)) | ((j + kAxisOffset) << kAxisBits) |
         (k + kAxisOffset);
}

/// Cell index of coordinate x (m, from the grid origin) for cells of edge ``size`` (m).
inline std::int64_t cell_index(double x, double size) {
  return static_cast<std::int64_t>(std::floor(x / size));
}

/// 3D DDA: calls ``visit(key, leave)`` for each cell the ray meets, from its origin until the
/// cell that is entered beyond ``range`` (m). ``leave`` is the distance (m) at which the ray
/// leaves the cell. o: origin (m, from the grid origin); u: unit direction.
template <typename Visit>
void traverse(const Eigen::Vector3d& o, const Eigen::Vector3d& u, double range, double size,
              const Visit& visit) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::array<std::int64_t, 3> c{};
  std::array<std::int64_t, 3> step{};
  std::array<double, 3> t_max{};
  std::array<double, 3> t_delta{};
  for (std::size_t a = 0; a < 3; ++a) {
    const double x = o(static_cast<Eigen::Index>(a));
    const double d = u(static_cast<Eigen::Index>(a));
    c[a] = cell_index(x, size);
    step[a] = d > 0.0 ? 1 : -1;
    const double face = static_cast<double>(c[a] + (d > 0.0 ? 1 : 0)) * size;
    t_max[a] = d == 0.0 ? inf : (face - x) / d;
    t_delta[a] = d == 0.0 ? inf : size / std::abs(d);
  }
  double t = 0.0;
  while (t <= range) {
    const auto a =
        static_cast<std::size_t>(std::min_element(t_max.begin(), t_max.end()) - t_max.begin());
    visit(pack_voxel(c[0], c[1], c[2]), t_max[a]);
    t = t_max[a];
    t_max[a] += t_delta[a];
    c[a] += step[a];
  }
}

}  // namespace twinlidar
