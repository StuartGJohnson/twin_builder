// SO(3) maps used by the spline (spec Chapter 2, sec:lie). Angles in rad.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

namespace twinlidar {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

/// Coefficients of Exp and J_r at angle t = |phi|: a = sin t / t, b = (1 - cos t) / t^2,
/// c = (t - sin t) / t^3, with their series for small angles.
struct So3Coefficients {
  double a;
  double b;
  double c;
};

inline So3Coefficients so3_coefficients(const Vec3& phi) {
  const double t2 = phi.squaredNorm();
  if (t2 < 1e-4) {
    return {1.0 - t2 / 6.0 * (1.0 - t2 / 20.0 * (1.0 - t2 / 42.0)),
            0.5 - t2 / 24.0 * (1.0 - t2 / 30.0 * (1.0 - t2 / 56.0)),
            1.0 / 6.0 - t2 / 120.0 * (1.0 - t2 / 42.0 * (1.0 - t2 / 72.0))};
  }
  const double t = std::sqrt(t2);
  const double half = std::sin(0.5 * t);
  return {std::sin(t) / t, 2.0 * half * half / t2, (t - std::sin(t)) / (t2 * t)};
}

inline Mat3 hat(const Vec3& v) {
  Mat3 m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

/// Exp(phi) v without forming the matrix (Rodrigues); ``sign`` = -1 gives Exp(phi)^T v.
inline Vec3 so3_act(const Vec3& phi, const So3Coefficients& k, const Vec3& v, double sign = 1.0) {
  const Vec3 pv = phi.cross(v);
  return v + sign * k.a * pv + k.b * phi.cross(pv);
}

/// J_r(phi)^T v (eq:right-jacobian).
inline Vec3 so3_right_jacobian_transpose_act(const Vec3& phi, const So3Coefficients& k,
                                             const Vec3& v) {
  const Vec3 pv = phi.cross(v);
  return v + k.b * pv + k.c * phi.cross(pv);
}

/// Log of a rotation matrix, |phi| in [0, pi]; accurate near 0 and near pi.
inline Vec3 so3_log(const Mat3& r) {
  Eigen::Quaterniond q(r);
  if (q.w() < 0.0) q.coeffs() = -q.coeffs();
  const double s = q.vec().norm();
  if (s < 1e-12) return 2.0 * q.vec();
  return 2.0 * std::atan2(s, q.w()) / s * q.vec();
}

/// J_r^-1(phi) (sec:point-jacobians), for |phi| < 2 pi.
inline Mat3 so3_right_jacobian_inverse(const Vec3& phi) {
  const double t2 = phi.squaredNorm();
  double c = 0.0;
  if (t2 < 1e-4) {
    c = 1.0 / 12.0 + t2 / 720.0 * (1.0 + t2 / 42.0);
  } else {
    const double h = 0.5 * std::sqrt(t2);
    c = (1.0 - h * std::cos(h) / std::sin(h)) / t2;
  }
  const Mat3 p = hat(phi);
  return Mat3::Identity() + 0.5 * p + c * p * p;
}

}  // namespace twinlidar
