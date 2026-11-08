// Host-side tables for the coefficient path: PIL BILINEAR (antialiased) coefficients exactly as
// PIL's precompute_coeffs + normalize_coeffs_8bpc, and libjpeg-turbo's ycc_rgb_convert tables.
#include "ss_coef.h"
#include <cmath>
#include <stdexcept>
#include <vector>

void ss_coef_init(SSCoefTables* t) {
  const int in = SS_COEF_EDGE, out = SS_SIZE, taps = SS_COEF_TAPS;
  double scale = double(in) / out, filterscale = scale > 1.0 ? scale : 1.0, support = filterscale;
  double ss = 1.0 / filterscale;
  std::vector<int> idx(out * taps), kk(out * taps);
  for (int xx = 0; xx < out; ++xx) {
    double center = (xx + 0.5) * scale;
    int xmin = int(center - support + 0.5); if (xmin < 0) xmin = 0;
    int xmax = int(center + support + 0.5); if (xmax > in) xmax = in;
    xmax -= xmin;
    if (xmax > taps) throw std::runtime_error("PIL resize span exceeds SS_COEF_TAPS");
    std::vector<double> k(xmax); double ww = 0;
    for (int x = 0; x < xmax; ++x) {
      double v = std::fabs((x + xmin - center + 0.5) * ss);
      k[x] = v < 1.0 ? 1.0 - v : 0.0; ww += k[x];
    }
    for (int x = 0; x < taps; ++x) {
      idx[xx * taps + x] = xmin + (x < xmax ? x : 0);
      double w = x < xmax ? (ww != 0 ? k[x] / ww : k[x]) : 0.0;
      kk[xx * taps + x] = x < xmax ? (w < 0 ? int(-0.5 + w * (1 << 22)) : int(0.5 + w * (1 << 22))) : 0;
    }
  }
  auto fix = [](double x) { return (long long)(x * 65536.0 + 0.5); };
  std::vector<int> tab(1024);
  for (int i = 0; i < 256; ++i) {
    long long x = i - 128;
    tab[i] = int((fix(1.40200) * x + 32768) >> 16);
    tab[256 + i] = int((fix(1.77200) * x + 32768) >> 16);
    tab[512 + i] = int(-fix(0.71414) * x);
    tab[768 + i] = int(-fix(0.34414) * x + 32768);
  }
  auto up = [](void** dev, const void* host, size_t bytes) {
    if (cudaMalloc(dev, bytes) != cudaSuccess || cudaMemcpy(*dev, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
      throw std::runtime_error("coefficient table upload failed");
  };
  up((void**)&t->idx, idx.data(), idx.size() * sizeof(int));
  up((void**)&t->kk, kk.data(), kk.size() * sizeof(int));
  up((void**)&t->tab, tab.data(), tab.size() * sizeof(int));
  if (cudaMalloc((void**)&t->yuv, size_t(SS_BATCH) * SS_COEF_YUV) != cudaSuccess ||
      cudaMalloc((void**)&t->inter, size_t(SS_BATCH) * 3 * SS_COEF_EDGE * SS_SIZE) != cudaSuccess)
    throw std::runtime_error("coefficient scratch allocation failed");
}
