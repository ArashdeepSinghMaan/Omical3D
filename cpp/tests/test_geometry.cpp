// Minimal self-contained unit tests (GoogleTest-free so the build has no external deps).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "omnical/geometry.hpp"

using namespace omnical;

static int failures = 0;
#define CHECK_NEAR(a, b, tol)                                                          \
  do {                                                                                 \
    if (std::fabs((a) - (b)) > (tol)) {                                                \
      std::printf("FAIL %s:%d  %s=%g vs %s=%g\n", __FILE__, __LINE__, #a, (double)(a), \
                  #b, (double)(b));                                                    \
      ++failures;                                                                      \
    }                                                                                  \
  } while (0)

int main() {
  // exp/log round trip
  const Vec3 w{0.3, -0.7, 1.1};
  const Mat3 R = exp_so3(w);
  const Vec3 w2 = log_so3(R);
  for (int i = 0; i < 3; ++i) CHECK_NEAR(w[i], w2[i], 1e-12);

  // orthogonality and determinant
  const Mat3 RtR = mul(transpose(R), R);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) CHECK_NEAR(RtR[i][j], i == j ? 1.0 : 0.0, 1e-12);

  // SE3 inverse composes to identity
  SE3 T;
  T.R = R;
  T.t = {1, 2, 3};
  const SE3 I = T * T.inverse();
  for (int i = 0; i < 3; ++i) CHECK_NEAR(I.t[i], 0.0, 1e-12);

  // projection of the optical-axis point is the principal point
  const Pinhole cam{800, 790, 640, 360};
  const auto uv = cam.project({0, 0, 5});
  CHECK_NEAR(uv[0], 640.0, 1e-12);
  CHECK_NEAR(uv[1], 360.0, 1e-12);

  if (failures == 0) std::printf("All C++ geometry tests passed.\n");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
