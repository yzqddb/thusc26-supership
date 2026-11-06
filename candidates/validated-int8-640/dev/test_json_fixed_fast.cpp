#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

extern "C" int64_t baseline_format(const int64_t*, const int64_t*, const float*, const float*,
                                    int, int, double, int, char*, size_t, int64_t*);
extern "C" int64_t optimized_format(const int64_t*, const int64_t*, const float*, const float*,
                                     int, int, double, int, char*, size_t, int64_t*);

static float from_bits(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

int main() {
  constexpr int queries = 256;
  int64_t id = -1234567890123LL;
  std::vector<int64_t> labels(queries);
  std::vector<float> boxes(queries * 4), scores(queries);
  std::vector<char> baseline(queries * 256 + 1), optimized(baseline.size());
  std::mt19937 rng(80271);
  auto verify = [&](int count, int limit) {
    int64_t count1 = -9, count2 = -9;
    auto size1 = baseline_format(&id, labels.data(), boxes.data(), scores.data(), 1, count,
                                 0., limit, baseline.data(), baseline.size(), &count1);
    auto size2 = optimized_format(&id, labels.data(), boxes.data(), scores.data(), 1, count,
                                  0., limit, optimized.data(), optimized.size(), &count2);
    if (size1 < 0 || size1 != size2 || count1 != count2 ||
        std::memcmp(baseline.data(), optimized.data(), size1) != 0) {
      std::fprintf(stderr, "format mismatch size=%lld/%lld count=%lld/%lld\n",
                   (long long)size1, (long long)size2, (long long)count1, (long long)count2);
      return false;
    }
    return true;
  };
  for (int trial = 0; trial < 6000; ++trial) {
    for (int j = 0; j < queries; ++j) {
      labels[j] = rng() % 3;
      scores[j] = float(rng() & 0xffffffu) / float(0xffffffu);
      for (int k = 0; k < 4; ++k) {
        float v;
        do { v = from_bits(rng()); } while (!std::isfinite(v));
        boxes[4 * j + k] = v;
      }
    }
    if (!verify(queries, (trial & 1) ? 0 : 100)) return 1;
  }
  // Probe each side of decimal half boundaries and both signs, including -0.
  for (int trial = 0; trial < 8000; ++trial) {
    for (int j = 0; j < queries; ++j) {
      float center = float(((trial * queries + j) % 1000000 + 0.5) / 100.0);
      float adjacent = std::nextafter(center, (j & 1) ? INFINITY : -INFINITY);
      labels[j] = j % 3;
      boxes[4 * j] = j & 2 ? -center : center;
      boxes[4 * j + 1] = j & 4 ? -adjacent : adjacent;
      boxes[4 * j + 2] = std::nextafter(center, INFINITY);
      boxes[4 * j + 3] = std::nextafter(adjacent, -INFINITY);
      scores[j] = float(((trial * queries + j) % 100000 + 0.5) / 100000.0);
    }
    boxes[0] = -0.0f;
    scores[0] = -0.0f;
    if (!verify(queries, 100)) return 1;
  }
  std::puts("PASS: random finite binary32 boxes and decimal boundary neighbors match byte-for-byte");

  for (int j = 0; j < queries; ++j) {
    labels[j] = j % 3;
    scores[j] = 1.0f - float(j) / queries;
    for (int k = 0; k < 4; ++k) boxes[4 * j + k] = float(rng() % 1000000) / 256.0f;
  }
  if (!verify(queries, 100)) return 1;
  for (auto fn : {baseline_format, optimized_format}) {
    auto start = std::chrono::steady_clock::now();
    int64_t checksum = 0;
    for (int i = 0; i < 1000; ++i) {
      int64_t count = 0;
      checksum += fn(&id, labels.data(), boxes.data(), scores.data(), 1, queries, 0., 100,
                     optimized.data(), optimized.size(), &count);
    }
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("diagnostic seconds %.6f checksum %lld\n", elapsed, (long long)checksum);
  }
  return 0;
}
