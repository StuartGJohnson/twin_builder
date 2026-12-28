#include "twinlidar/voxels.hpp"

#include <Eigen/Eigenvalues>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "twinlidar/parallel.hpp"

namespace twinlidar {

namespace {

constexpr int kAxisBits = 21;  // voxel index bits per axis, as twinlidar.init.voxel_map
constexpr std::int64_t kAxisOffset = std::int64_t{1} << (kAxisBits - 1);
constexpr int kSubBits = 6;  // sub-cell index bits per axis

std::int64_t pack_voxel(std::int64_t i, std::int64_t j, std::int64_t k) {
  return ((i + kAxisOffset) << (2 * kAxisBits)) | ((j + kAxisOffset) << kAxisBits) |
         (k + kAxisOffset);
}

std::int64_t cell(double x, double size) { return static_cast<std::int64_t>(std::floor(x / size)); }

/// Weighted centroid, eigenvalues of A / W and eigenvectors (eq:weighted-cov).
struct Pca {
  double weight;
  Vec3 mean;
  Vec3 lam;
  Mat3 vec;
};

template <typename Weight>
Pca weighted_pca(const Eigen::Ref<const RowMatX3>& x, const std::vector<std::int64_t>& idx,
                 const Vec3& origin, const Weight& weight) {
  double w_sum = 0.0;
  Vec3 mean = Vec3::Zero();
  for (std::size_t a = 0; a < idx.size(); ++a) {
    const double w = weight(a);
    w_sum += w;
    mean += w * (x.row(idx[a]).transpose() - origin);
  }
  mean /= w_sum;
  Mat3 cov = Mat3::Zero();
  for (std::size_t a = 0; a < idx.size(); ++a) {
    const Vec3 d = x.row(idx[a]).transpose() - origin - mean;
    cov.noalias() += weight(a) * d * d.transpose();
  }
  const Eigen::SelfAdjointEigenSolver<Mat3> es(cov / w_sum);
  return {w_sum, mean + origin, es.eigenvalues().cwiseMax(0.0), es.eigenvectors()};
}

/// Subdivides one root voxel (sec:adaptive-voxels).
class RootBuilder {
 public:
  RootBuilder(const Eigen::Ref<const RowMatX3>& x, const Eigen::Ref<const RowMatX3>& u,
              const double* r, const VoxelOptions& opt, const Noise& noise)
      : x_(x), u_(u), r_(r), opt_(opt), noise_(noise) {}

  void split(const std::vector<std::int64_t>& idx, int level, std::vector<Leaf>& leaves,
             std::int64_t* leaf_of) const {
    if (static_cast<std::int64_t>(idx.size()) < opt_.min_points) return;
    const double s = std::ldexp(opt_.root_m, -level);
    const Vec3 off = Vec3::Constant(opt_.grid_offset_m);
    const Vec3 g = x_.row(idx[0]).transpose() - off;
    const Vec3 lo = (g / s).array().floor().matrix() * s + off;
    const Vec3 mid = lo + Vec3::Constant(0.5 * s);

    // Weights need a normal: an unweighted fit gives the voxel's current normal.
    const Vec3 n0 = weighted_pca(x_, idx, mid, [](std::size_t) { return 1.0; }).vec.col(0);
    std::vector<double> w(idx.size());
    for (std::size_t a = 0; a < idx.size(); ++a) w[a] = 1.0 / variance(n0, idx[a]);
    const Pca fit = weighted_pca(x_, idx, mid, [&w](std::size_t a) { return w[a]; });
    const Vec3 n = fit.vec.col(0);
    double sigma = 0.0;
    for (const std::int64_t i : idx) sigma += std::sqrt(variance(n, i));
    sigma /= static_cast<double>(idx.size());
    const double extent = opt_.min_extent_fraction * s;
    if (std::sqrt(fit.lam(0)) < opt_.kappa * sigma && fit.lam(1) > extent * extent) {
      for (const std::int64_t i : idx) leaf_of[i] = static_cast<std::int64_t>(leaves.size());
      leaves.push_back(
          {lo, s, fit.mean, n, fit.lam, static_cast<std::int64_t>(idx.size()), fit.weight});
      return;
    }
    if (level == opt_.subdivisions) return;
    std::array<std::vector<std::int64_t>, 8> child;
    const double h = 0.5 * s;
    for (const std::int64_t i : idx) {
      std::size_t octant = 0;
      for (int a = 0; a < 3; ++a) {
        const std::int64_t c = cell(x_(i, a) - opt_.grid_offset_m, h);
        octant = 2 * octant + static_cast<std::size_t>(c & 1);
      }
      child[octant].push_back(i);
    }
    for (const auto& c : child) split(c, level + 1, leaves, leaf_of);
  }

 private:
  [[nodiscard]] double variance(const Vec3& n, std::int64_t i) const {
    return noise_.normal_variance(u_.row(i).dot(n), r_[i]);
  }

  const Eigen::Ref<const RowMatX3>& x_;
  const Eigen::Ref<const RowMatX3>& u_;
  const double* r_;
  const VoxelOptions& opt_;
  const Noise& noise_;
};

}  // namespace

std::vector<Leaf> build_leaves(const Eigen::Ref<const RowMatX3>& x,
                               const Eigen::Ref<const RowMatX3>& u, const double* r,
                               const bool* use, const VoxelOptions& opt, const Noise& noise,
                               std::int64_t* leaf_of) {
  const Eigen::Index n = x.rows();
  std::map<std::int64_t, std::vector<std::int64_t>> roots;  // sorted: a fixed leaf order
  std::int64_t last_key = std::numeric_limits<std::int64_t>::min();
  std::vector<std::int64_t>* last = nullptr;
  for (Eigen::Index i = 0; i < n; ++i) {
    leaf_of[i] = -1;
    if (!use[i]) continue;
    std::array<std::int64_t, 3> c{};
    for (std::size_t a = 0; a < 3; ++a) {
      c[a] = cell(x(i, static_cast<Eigen::Index>(a)) - opt.grid_offset_m, opt.root_m);
      if (c[a] < -kAxisOffset || c[a] >= kAxisOffset) {
        throw std::invalid_argument("return outside the voxel key range");
      }
    }
    const std::int64_t key = pack_voxel(c[0], c[1], c[2]);
    if (key != last_key) {
      last = &roots[key];
      last_key = key;
    }
    last->push_back(i);
  }
  std::vector<const std::vector<std::int64_t>*> cells;
  cells.reserve(roots.size());
  for (const auto& [key, idx] : roots) cells.push_back(&idx);

  std::vector<std::vector<Leaf>> parts(cells.size());
  const RootBuilder builder(x, u, r, opt, noise);
  parallel_for(cells.size(), 1, [&](std::size_t begin, std::size_t end) {
    for (std::size_t c = begin; c < end; ++c) builder.split(*cells[c], 0, parts[c], leaf_of);
  });
  std::vector<Leaf> out;
  std::vector<std::int64_t> base(cells.size());
  for (std::size_t c = 0; c < cells.size(); ++c) {
    base[c] = static_cast<std::int64_t>(out.size());
    out.insert(out.end(), parts[c].begin(), parts[c].end());
  }
  parallel_for(cells.size(), 1, [&](std::size_t begin, std::size_t end) {
    for (std::size_t c = begin; c < end; ++c) {
      for (const std::int64_t i : *cells[c]) {
        if (leaf_of[i] >= 0) leaf_of[i] += base[c];
      }
    }
  });
  return out;
}

void through_counts(double root_m, double grid_offset_m, const LeafPlanes& leaves,
                    const std::vector<std::int64_t>& support, const Eigen::Ref<const RowMatX3>& o,
                    const Eigen::Ref<const RowMatX3>& u, const double* r, double subcell_m,
                    double margin_floor_m, const Noise& noise, std::int64_t* through) {
  const Eigen::Index n_leaves = leaves.size.size();
  std::unordered_map<std::int64_t, std::vector<Eigen::Index>> roots;
  for (Eigen::Index v = 0; v < n_leaves; ++v) {
    // A leaf's midpoint is safely inside its root voxel.
    std::array<std::int64_t, 3> c{};
    for (std::size_t a = 0; a < 3; ++a) {
      const auto ax = static_cast<Eigen::Index>(a);
      c[a] = cell(leaves.lo(v, ax) + 0.5 * leaves.size(v) - grid_offset_m, root_m);
    }
    roots[pack_voxel(c[0], c[1], c[2])].push_back(v);
  }

  const auto crosses = [&](Eigen::Index v, Eigen::Index i) {
    const Vec3 n = leaves.normal.row(v).transpose();
    const double nu = u.row(i).dot(n);
    if (nu == 0.0) return false;
    const double s = (leaves.centre.row(v) - o.row(i)).dot(n) / nu;
    const double depth = (r[i] - s) * std::abs(nu);
    if (!(s > 0.0) || !(depth > margin_floor_m)) return false;
    if (!(depth > 3.0 * std::sqrt(noise.normal_variance(nu, r[i])))) return false;
    const Vec3 local = (o.row(i) + s * u.row(i) - leaves.lo.row(v)).transpose();
    if (local.minCoeff() < 0.0 || local.maxCoeff() >= leaves.size(v)) return false;
    std::int64_t key = static_cast<std::int64_t>(v);
    for (int a = 0; a < 3; ++a) key = (key << kSubBits) | cell(local(a), subcell_m);
    return std::binary_search(support.begin(), support.end(), key);
  };

  const auto counts =
      std::make_unique<std::atomic<std::int64_t>[]>(static_cast<std::size_t>(n_leaves));
  for (Eigen::Index v = 0; v < n_leaves; ++v) counts[static_cast<std::size_t>(v)] = 0;
  parallel_for(static_cast<std::size_t>(o.rows()), 5000, [&](std::size_t begin, std::size_t end) {
    for (std::size_t ray = begin; ray < end; ++ray) {
      const auto i = static_cast<Eigen::Index>(ray);
      // 3D DDA over the root voxels from the origin to the return.
      std::array<std::int64_t, 3> c{};
      std::array<std::int64_t, 3> step{};
      std::array<double, 3> t_max{};
      std::array<double, 3> t_delta{};
      for (std::size_t a = 0; a < 3; ++a) {
        const auto ax = static_cast<Eigen::Index>(a);
        const double x = o(i, ax) - grid_offset_m;
        const double d = u(i, ax);
        c[a] = cell(x, root_m);
        step[a] = d > 0.0 ? 1 : -1;
        const double face = static_cast<double>(c[a] + (d > 0.0 ? 1 : 0)) * root_m;
        const double inf = std::numeric_limits<double>::infinity();
        t_max[a] = d == 0.0 ? inf : (face - x) / d;
        t_delta[a] = d == 0.0 ? inf : root_m / std::abs(d);
      }
      double t = 0.0;
      while (t <= r[i]) {
        const auto it = roots.find(pack_voxel(c[0], c[1], c[2]));
        if (it != roots.end()) {
          for (const Eigen::Index v : it->second) {
            if (crosses(v, i)) {
              counts[static_cast<std::size_t>(v)].fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
        const std::size_t a =
            static_cast<std::size_t>(std::min_element(t_max.begin(), t_max.end()) - t_max.begin());
        t = t_max[a];
        t_max[a] += t_delta[a];
        c[a] += step[a];
      }
    }
  });
  for (Eigen::Index v = 0; v < n_leaves; ++v) through[v] = counts[static_cast<std::size_t>(v)];
}

}  // namespace twinlidar
