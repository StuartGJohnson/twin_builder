#include "twinlidar/spline.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "twinlidar/parallel.hpp"

namespace twinlidar {

SplineTime locate(const SplineKnots& s, std::int64_t t_ns, double offset_s) {
  const std::int64_t rel = t_ns - s.t0_ns;
  std::int64_t k = rel / s.dt_ns;
  if (rel % s.dt_ns < 0) --k;  // floor division
  const double dt = static_cast<double>(s.dt_ns);
  double frac = static_cast<double>(rel - k * s.dt_ns) + offset_s * 1e9;
  const double shift = std::floor(frac / dt);
  k += static_cast<std::int64_t>(shift);
  frac -= shift * dt;
  if (k < 1 || k > static_cast<std::int64_t>(s.r.size()) - 3) {
    throw std::invalid_argument("time " + std::to_string(t_ns) + " ns is outside the spline");
  }
  return {k, std::clamp(frac / dt, 0.0, std::nextafter(1.0, 0.0))};
}

Interval make_interval(const SplineKnots& s, std::int64_t k) {
  Interval iv;
  for (std::size_t i = 0; i < 4; ++i) {
    const std::size_t m = static_cast<std::size_t>(k - 1) + i;
    iv.r[i] = s.r[m];
    iv.p[i] = s.p[m];
  }
  for (std::size_t j = 0; j < 3; ++j) {
    iv.rel[j] = iv.r[j].transpose() * iv.r[j + 1];
    iv.phi[j] = so3_log(iv.rel[j]);
  }
  return iv;
}

Basis cumulative_basis(double u) {
  const double u2 = u * u;
  const double u3 = u2 * u;
  Basis b;
  b.lam = {(5.0 + 3.0 * u - 3.0 * u2 + u3) / 6.0, (1.0 + 3.0 * u + 3.0 * u2 - 2.0 * u3) / 6.0,
           u3 / 6.0};
  b.dlam = {0.5 * (1.0 - u) * (1.0 - u), 0.5 * (1.0 + 2.0 * u - 2.0 * u2), 0.5 * u2};
  return b;
}

void place_returns(const SplineKnots& s, const std::int64_t* t_ns,
                   const Eigen::Ref<const RowMatX3>& x_l, const Mat3& r_bl, const Vec3& p_bl,
                   double delta_s, Eigen::Ref<RowMatX3> x_w, Eigen::Ref<RowMatX3> o_w,
                   Eigen::Ref<RowMatX3> u_w, Eigen::Ref<Eigen::VectorXd> range) {
  const auto n = static_cast<std::size_t>(x_l.rows());
  parallel_for(n, 20000, [&](std::size_t begin, std::size_t end) {
    std::int64_t current = -1;
    Interval iv;
    for (std::size_t i = begin; i < end; ++i) {
      const auto row = static_cast<Eigen::Index>(i);
      const SplineTime st = locate(s, t_ns[i], delta_s);
      if (st.k != current) {
        iv = make_interval(s, st.k);
        current = st.k;
      }
      const Basis b = cumulative_basis(st.u);
      Vec3 q = r_bl * x_l.row(row).transpose() + p_bl;
      Vec3 q0 = p_bl;
      Vec3 p = iv.p[0];
      for (std::size_t j = 3; j-- > 0;) {  // A_1 A_2 A_3 q, eq:rot-spline
        const Vec3 phi = b.lam[j] * iv.phi[j];
        const So3Coefficients k = so3_coefficients(phi);
        q = so3_act(phi, k, q);
        q0 = so3_act(phi, k, q0);
        p += b.lam[j] * (iv.p[j + 1] - iv.p[j]);  // eq:pos-spline
      }
      const Vec3 x = iv.r[0] * q + p;
      const Vec3 o = iv.r[0] * q0 + p;
      const Vec3 d = x - o;
      const double r = d.norm();
      x_w.row(row) = x.transpose();
      o_w.row(row) = o.transpose();
      u_w.row(row) = (d / std::max(r, 1e-9)).transpose();
      range(row) = r;
    }
  });
}

}  // namespace twinlidar
