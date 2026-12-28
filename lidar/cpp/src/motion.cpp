#include "twinlidar/motion.hpp"

#include <algorithm>
#include <cstddef>
#include <unordered_map>

#include "twinlidar/grid.hpp"
#include "twinlidar/parallel.hpp"

namespace twinlidar {

std::vector<CellPass> cell_passes(const MotionCells& cells, const Eigen::Ref<const RowMatX3>& o,
                                  const Eigen::Ref<const RowMatX3>& u, const double* r,
                                  double near_m, double beyond_m) {
  std::unordered_map<std::int64_t, std::int64_t> index;
  index.reserve(static_cast<std::size_t>(cells.n));
  for (Eigen::Index c = 0; c < cells.n; ++c) index.emplace(cells.key[c], c);

  const auto comes_near = [&](std::int64_t c, const Vec3& origin, const Vec3& dir) {
    for (std::int64_t i = cells.start[c]; i < cells.start[c + 1]; ++i) {
      const Vec3 d = cells.x.row(i).transpose() - origin;
      const double along = d.dot(dir);
      if (d.squaredNorm() - along * along <= near_m * near_m) return true;
    }
    return false;
  };

  constexpr std::size_t kGrain = 2000;
  const auto n = static_cast<std::size_t>(o.rows());
  std::vector<std::vector<CellPass>> parts((n + kGrain - 1) / kGrain);
  const Vec3 offset = Vec3::Constant(cells.grid_offset_m);
  parallel_for(parts.size(), 1, [&](std::size_t begin, std::size_t end) {
    for (std::size_t part = begin; part < end; ++part) {
      for (std::size_t ray = part * kGrain; ray < std::min(n, (part + 1) * kGrain); ++ray) {
        const auto i = static_cast<Eigen::Index>(ray);
        const Vec3 origin = o.row(i).transpose();
        const Vec3 dir = u.row(i).transpose();
        traverse(origin - offset, dir, r[i] - beyond_m, cells.cell_m,
                 [&](std::int64_t key, double leave) {
                   if (r[i] - leave < beyond_m) return;
                   const auto it = index.find(key);
                   if (it != index.end() && comes_near(it->second, origin, dir)) {
                     parts[part].push_back({static_cast<std::int64_t>(ray), it->second});
                   }
                 });
      }
    }
  });
  std::vector<CellPass> out;
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

}  // namespace twinlidar
