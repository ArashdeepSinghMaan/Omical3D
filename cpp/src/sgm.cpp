// OmniCal3D -- C++17 Semi-Global Matching cost aggregation.
//
// Exposes a C ABI so the Python package can call it through ctypes:
//   sgm_aggregate(cost[H*W*D] uint16, H, W, D, P1, P2, paths(4|8), out[H*W*D] uint32)
// `out` receives the sum of path costs L_r(p, d) over all directions r.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

void aggregate_direction(const uint16_t* C, int H, int W, int D, int P1, int P2, int dy, int dx,
                         uint32_t* S) {
  // Traverse so that the predecessor (y - dy, x - dx) is always processed first.
  std::vector<uint32_t> L(static_cast<size_t>(H) * W * D);
  const int y0 = dy >= 0 ? 0 : H - 1, y1 = dy >= 0 ? H : -1, sy = dy >= 0 ? 1 : -1;
  const int x0 = dx >= 0 ? 0 : W - 1, x1 = dx >= 0 ? W : -1, sx = dx >= 0 ? 1 : -1;
  for (int y = y0; y != y1; y += sy) {
    for (int x = x0; x != x1; x += sx) {
      const size_t idx = (static_cast<size_t>(y) * W + x) * D;
      const int py = y - dy, px = x - dx;
      uint32_t* Lp = &L[idx];
      const uint16_t* Cp = &C[idx];
      if (py < 0 || py >= H || px < 0 || px >= W) {
        for (int d = 0; d < D; ++d) Lp[d] = Cp[d];
      } else {
        const uint32_t* Lq = &L[(static_cast<size_t>(py) * W + px) * D];
        uint32_t mn = std::numeric_limits<uint32_t>::max();
        for (int d = 0; d < D; ++d) mn = std::min(mn, Lq[d]);
        const uint32_t jump = mn + static_cast<uint32_t>(P2);
        for (int d = 0; d < D; ++d) {
          uint32_t best = std::min(Lq[d], jump);
          if (d > 0) best = std::min(best, Lq[d - 1] + static_cast<uint32_t>(P1));
          if (d + 1 < D) best = std::min(best, Lq[d + 1] + static_cast<uint32_t>(P1));
          Lp[d] = Cp[d] + best - mn;
        }
      }
      uint32_t* Sp = &S[idx];
      for (int d = 0; d < D; ++d) Sp[d] += Lp[d];
    }
  }
}

}  // namespace

extern "C" void sgm_aggregate(const uint16_t* cost, int H, int W, int D, int P1, int P2, int paths,
                              uint32_t* out) {
  std::memset(out, 0, sizeof(uint32_t) * static_cast<size_t>(H) * W * D);
  static const int dirs8[8][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  const int n = paths >= 8 ? 8 : 4;
  for (int k = 0; k < n; ++k) aggregate_direction(cost, H, W, D, P1, P2, dirs8[k][0], dirs8[k][1], out);
}
