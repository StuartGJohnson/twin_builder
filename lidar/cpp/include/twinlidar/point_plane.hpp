// Point-to-plane normal equations on the spline (sec:grouping, eq:p2plane).
#pragma once

#include <Eigen/Core>
#include <cstdint>

#include "twinlidar/spline.hpp"

namespace twinlidar {

/// Frozen planes and returns of one inner solve; row i belongs to return i. Times must be
/// non-decreasing.
struct PlaneTerms {
  Eigen::Index n;                            ///< number of returns
  const std::int64_t* t_ns;                  ///< times (ns, lidar clock)
  Eigen::Ref<const RowMatX3> x_l;            ///< returns (m, L)
  Eigen::Ref<const RowMatX3> normal;         ///< plane normals n_v (unit, W)
  Eigen::Ref<const RowMatX3> centre;         ///< plane centres x_bar_v (m, W)
  Eigen::Ref<const Eigen::VectorXd> sqrt_w;  ///< sqrt(w_i omega_v) (1/m)
};

/// Residual and its derivative row for one return.
///
/// The row holds right perturbations [phi; rho] of the interval's four knots (24), then of
/// E = T_BL (6) and D = delta_LB (1, per second), then the residual itself.
using PlaneRow = Eigen::Matrix<double, 32, 1>;

/// eq:p2plane at normalised time u of interval ``iv``, with sec:point-jacobians projected on
/// g = sqrt(w) n. dt_s: knot spacing (s). The E and D entries are filled only if ``calibrate``.
PlaneRow plane_row(const Interval& iv, double u, double dt_s, const Vec3& x_l, const Mat3& r_bl,
                   const Vec3& p_bl, const Vec3& g, const Vec3& centre, bool calibrate);

/// Sums [J r]^T [J r] over the returns of each knot interval.
///
/// ``out`` holds K blocks (K knots) of (C + 1) x (C + 1) doubles, row-major, with C = 31 if
/// ``calibrate`` and 24 otherwise; it is overwritten. Block k belongs to interval k at the
/// given delta_s. Throws std::invalid_argument if the times decrease.
void plane_blocks(const SplineKnots& s, const PlaneTerms& terms, const Mat3& r_bl, const Vec3& p_bl,
                  double delta_s, bool calibrate, double* out);

}  // namespace twinlidar
