#include "twinlidar/point_plane.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include "twinlidar/parallel.hpp"

namespace twinlidar {

namespace {

constexpr int kKnotColumns = 24;
constexpr int kAllColumns = 31;
constexpr int kResidual = 31;  // position of the residual in a PlaneRow
constexpr Eigen::Index kBatch = 64;

}  // namespace

PlaneRow plane_row(const Interval& iv, double u, double dt_s, const Vec3& x_l, const Mat3& r_bl,
                   const Vec3& p_bl, const Vec3& g, const Vec3& centre, bool calibrate) {
  const Basis b = cumulative_basis(u);
  std::array<Vec3, 3> lp;
  std::array<So3Coefficients, 3> co;
  Vec3 p = iv.p[0];
  for (std::size_t j = 0; j < 3; ++j) {
    lp[j] = b.lam[j] * iv.phi[j];
    co[j] = so3_coefficients(lp[j]);
    p += b.lam[j] * (iv.p[j + 1] - iv.p[j]);
  }
  const Vec3 q = r_bl * x_l + p_bl;
  Vec3 v = q;
  for (std::size_t j = 3; j-- > 0;) v = so3_act(lp[j], co[j], v);
  const Vec3 x = iv.r[0] * v + p;

  PlaneRow row = PlaneRow::Zero();
  row(kResidual) = g.dot(x - centre);

  // Position: d x / d rho_m = c_m R_m, c_j = lambda_j - lambda_{j+1}.
  const std::array<double, 4> c = {1.0 - b.lam[0], b.lam[0] - b.lam[1], b.lam[1] - b.lam[2],
                                   b.lam[2]};
  for (std::size_t m = 0; m < 4; ++m) {
    row.segment<3>(static_cast<Eigen::Index>(6 * m + 3)) = c[m] * (iv.r[m].transpose() * g);
  }

  // Rotation: g^T (-R [q]x) = (q x R^T g)^T, then eq:rot-spline-jacobian as rows.
  Vec3 gb = iv.r[0].transpose() * g;
  for (std::size_t j = 0; j < 3; ++j) gb = so3_act(lp[j], co[j], gb, -1.0);  // R(tau)^T g
  Vec3 s = q.cross(gb);
  for (std::size_t j = 3; j-- > 0;) {  // s = P_{j+1} (q x gb), P_3 = I
    const Vec3 y = b.lam[j] * so3_right_jacobian_transpose_act(lp[j], co[j], s);
    const Vec3 yb = so3_right_jacobian_inverse(iv.phi[j]).transpose() * y;
    row.segment<3>(static_cast<Eigen::Index>(6 * (j + 1))) += yb;
    row.segment<3>(static_cast<Eigen::Index>(6 * j)) -= iv.rel[j] * yb;
    s = so3_act(lp[j], co[j], s);
  }
  row.segment<3>(0) += s;

  if (calibrate) {
    const Vec3 h = r_bl.transpose() * gb;
    row.segment<3>(24) = x_l.cross(h);  // -h^T [x_L]x
    row.segment<3>(27) = h;
    Vec3 omega = Vec3::Zero();  // eq:omega-recursion
    Vec3 vel = Vec3::Zero();    // eq:pos-derivatives
    for (std::size_t j = 0; j < 3; ++j) {
      const double dl = b.dlam[j] / dt_s;
      omega = so3_act(lp[j], co[j], omega, -1.0) + dl * iv.phi[j];
      vel += dl * (iv.p[j + 1] - iv.p[j]);
    }
    row(30) = gb.dot(omega.cross(q)) + g.dot(vel);
  }
  return row;
}

void plane_blocks(const SplineKnots& s, const PlaneTerms& terms, const Mat3& r_bl, const Vec3& p_bl,
                  double delta_s, bool calibrate, double* out) {
  const int c = calibrate ? kAllColumns : kKnotColumns;
  const auto n = static_cast<std::size_t>(terms.n);
  const auto n_knots = s.r.size();
  std::fill(out, out + n_knots * static_cast<std::size_t>((c + 1) * (c + 1)), 0.0);

  std::vector<SplineTime> at(n);
  parallel_for(n, 50000, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) at[i] = locate(s, terms.t_ns[i], delta_s);
  });
  std::vector<std::size_t> start(n_knots + 1, n);  // first return of each interval
  std::size_t next = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>(at[i].k);
    if (k + 1 < next) throw std::invalid_argument("return times must be non-decreasing");
    for (; next <= k; ++next) start[next] = i;
  }

  const double dt_s = static_cast<double>(s.dt_ns) * 1e-9;
  using Block = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  parallel_for(n_knots, 1, [&](std::size_t begin, std::size_t end) {
    Eigen::Matrix<double, 32, kBatch> rows;
    for (std::size_t k = begin; k < end; ++k) {
      if (start[k] == start[k + 1]) continue;
      const Interval iv = make_interval(s, static_cast<std::int64_t>(k));
      Eigen::Matrix<double, 32, 32> sum = Eigen::Matrix<double, 32, 32>::Zero();
      Eigen::Index filled = 0;
      for (std::size_t i = start[k]; i < start[k + 1]; ++i) {
        const auto r = static_cast<Eigen::Index>(i);
        const Vec3 g = terms.sqrt_w(r) * terms.normal.row(r).transpose();
        rows.col(filled++) = plane_row(iv, at[i].u, dt_s, terms.x_l.row(r).transpose(), r_bl, p_bl,
                                       g, terms.centre.row(r).transpose(), calibrate);
        if (filled == kBatch || i + 1 == start[k + 1]) {
          sum.selfadjointView<Eigen::Lower>().rankUpdate(rows.leftCols(filled));
          filled = 0;
        }
      }
      const Eigen::Matrix<double, 32, 32> full = sum.selfadjointView<Eigen::Lower>();
      Eigen::Map<Block> block(out + k * static_cast<std::size_t>((c + 1) * (c + 1)), c + 1, c + 1);
      block.topLeftCorner(c, c) = full.topLeftCorner(c, c);
      block.topRightCorner(c, 1) = full.block(0, kResidual, c, 1);
      block.bottomLeftCorner(1, c) = full.block(kResidual, 0, 1, c);
      block(c, c) = full(kResidual, kResidual);
    }
  });
}

}  // namespace twinlidar
