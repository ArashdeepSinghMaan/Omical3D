// OmniCal3D -- header-only C++17 SO(3)/SE(3) and pinhole projection (no dependencies).
#pragma once

#include <array>
#include <cmath>

namespace omnical {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

inline Mat3 identity() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }

inline Mat3 mul(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) C[i][j] += A[i][k] * B[k][j];
  return C;
}

inline Vec3 mul(const Mat3& A, const Vec3& v) {
  return {A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
          A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
          A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2]};
}

inline Mat3 transpose(const Mat3& A) {
  Mat3 T{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) T[i][j] = A[j][i];
  return T;
}

inline Mat3 skew(const Vec3& v) { return {{{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}}}; }

/// Rodrigues: rotation vector -> rotation matrix.
inline Mat3 exp_so3(const Vec3& w) {
  const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  const Mat3 W = skew(w), W2 = mul(W, W);
  double a, b;
  if (th < 1e-8) {
    a = 1.0;
    b = 0.5;
  } else {
    a = std::sin(th) / th;
    b = (1 - std::cos(th)) / (th * th);
  }
  Mat3 R = identity();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) R[i][j] += a * W[i][j] + b * W2[i][j];
  return R;
}

/// Inverse Rodrigues (valid for angles away from pi).
inline Vec3 log_so3(const Mat3& R) {
  const double c = std::max(-1.0, std::min(1.0, (R[0][0] + R[1][1] + R[2][2] - 1) / 2));
  const double th = std::acos(c);
  const Vec3 v{R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]};
  const double k = th < 1e-8 ? 0.5 : th / (2 * std::sin(th));
  return {k * v[0], k * v[1], k * v[2]};
}

struct SE3 {
  Mat3 R = identity();
  Vec3 t{0, 0, 0};

  Vec3 operator*(const Vec3& p) const {
    Vec3 q = mul(R, p);
    return {q[0] + t[0], q[1] + t[1], q[2] + t[2]};
  }
  SE3 operator*(const SE3& o) const {
    SE3 r;
    r.R = mul(R, o.R);
    r.t = (*this) * o.t;
    return r;
  }
  SE3 inverse() const {
    SE3 r;
    r.R = transpose(R);
    Vec3 mt = mul(r.R, t);
    r.t = {-mt[0], -mt[1], -mt[2]};
    return r;
  }
};

struct Pinhole {
  double fx, fy, cx, cy;
  std::array<double, 2> project(const Vec3& p) const {
    return {fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy};
  }
};

}  // namespace omnical
