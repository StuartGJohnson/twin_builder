// The split cubic B-spline of T_WB (spec Chapter 4), evaluated per knot interval.
#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <vector>

#include "twinlidar/so3.hpp"

namespace twinlidar {

using RowMatX3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

/// Knots of T_WB on the uniform grid tau_k = t0_ns + k dt_ns (sec:knots).
struct SplineKnots {
  std::int64_t t0_ns;
  std::int64_t dt_ns;
  std::vector<Mat3> r;  ///< knot rotations R_WB
  std::vector<Vec3> p;  ///< knot positions (m, W)
};

/// A time as knot interval k (knots k-1 .. k+2) and normalised time u in [0, 1).
struct SplineTime {
  std::int64_t k;
  double u;
};

/// Interval and normalised time of ``t_ns`` + ``offset_s`` (eq:clock-offset; the offset may
/// be a fraction of a nanosecond). Throws std::invalid_argument outside the spline.
SplineTime locate(const SplineKnots& s, std::int64_t t_ns, double offset_s);

/// What all times of one knot interval share: the four knots and their differences.
struct Interval {
  std::array<Mat3, 4> r;    ///< R_{k-1} .. R_{k+2}
  std::array<Vec3, 4> p;    ///< positions (m, W)
  std::array<Mat3, 3> rel;  ///< R_{k-2+j}^T R_{k-1+j}, j = 1..3
  std::array<Vec3, 3> phi;  ///< Log(rel_j)
};

Interval make_interval(const SplineKnots& s, std::int64_t k);

/// Cumulative basis lambda_j(u) and lambda_j'(u), j = 1..3 (eq:basis, eq:basis-derivatives).
struct Basis {
  std::array<double, 3> lam;
  std::array<double, 3> dlam;  ///< per unit u: divide by dt for a time derivative
};

Basis cumulative_basis(double u);

/// Places returns in W at their own times, eq:point-world-spline.
///
/// t_ns: return times (ns, lidar clock); x_l: returns (m, L); r_bl, p_bl: extrinsic T_BL;
/// delta_s: clock offset delta_LB (s). Outputs, one row per return: world point x_w (m),
/// ray origin o_w (the origin of L, m), unit ray direction u_w and range (m).
void place_returns(const SplineKnots& s, const std::int64_t* t_ns,
                   const Eigen::Ref<const RowMatX3>& x_l, const Mat3& r_bl, const Vec3& p_bl,
                   double delta_s, Eigen::Ref<RowMatX3> x_w, Eigen::Ref<RowMatX3> o_w,
                   Eigen::Ref<RowMatX3> u_w, Eigen::Ref<Eigen::VectorXd> range);

}  // namespace twinlidar
