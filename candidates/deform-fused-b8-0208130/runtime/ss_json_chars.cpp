#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <system_error>

// Output is intentionally identical to the original fixed-precision writer.
// std::to_chars is locale-independent and avoids per-number printf parsing.
extern "C" int64_t ss_format_coco_limited(const int64_t* ids, const int64_t* labels,
    const float* boxes, const float* scores, int batch, int queries, double threshold,
    int class_limit, char* out, size_t capacity, int64_t* count) {
  if (!ids || !labels || !boxes || !scores || !out || !count ||
      batch < 0 || queries < 0 || !std::isfinite(threshold) || class_limit < 0) return -1;
  char* p = out;
  char* end = out + capacity;
  int64_t written = 0;
  auto literal = [&](const char* value) {
    size_t n = std::strlen(value);
    if (size_t(end - p) < n) return false;
    std::memcpy(p, value, n); p += n; return true;
  };
  auto integer = [&](int64_t value) {
    auto result = std::to_chars(p, end, value);
    if (result.ec != std::errc()) return false;
    p = result.ptr; return true;
  };
  auto fixed = [&](double value, int precision) {
    auto result = std::to_chars(p, end, value, std::chars_format::fixed, precision);
    if (result.ec != std::errc()) return false;
    p = result.ptr; return true;
  };
  for (int i = 0; i < batch; ++i) {
    int seen[3] = {0, 0, 0};
    bool sorted = true;
    for (int j = 0; j < queries; ++j) {
      size_t k = size_t(i) * size_t(queries) + size_t(j);
      if (!std::isfinite(scores[k]) || scores[k] < 0.0f || scores[k] > 1.0f ||
          labels[k] < 0 || labels[k] > 2) return -2;
      if (j && scores[k] > scores[k - 1]) sorted = false;
    }
    for (int j = 0; j < queries; ++j) {
      size_t k = size_t(i) * size_t(queries) + size_t(j);
      double score = scores[k];
      if (score < threshold) continue;
      if (class_limit && sorted && seen[labels[k]]++ >= class_limit) continue;
      double x1 = boxes[4 * k], y1 = boxes[4 * k + 1];
      double x2 = boxes[4 * k + 2], y2 = boxes[4 * k + 3];
      if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) return -2;
      if ((written && !literal(",")) || !literal("{\"image_id\":") || !integer(ids[i]) ||
          !literal(",\"category_id\":") || !integer(labels[k]) || !literal(",\"bbox\":[") ||
          !fixed(x1, 2) || !literal(",") || !fixed(y1, 2) || !literal(",") ||
          !fixed(x2 - x1, 2) || !literal(",") || !fixed(y2 - y1, 2) ||
          !literal("],\"score\":") || !fixed(score, 5) || !literal("}")) return -3;
      ++written;
    }
  }
  // snprintf requires room for its terminating NUL. Keep the original
  // capacity contract even though this formatter reports the exact byte count.
  if (p == end && written) return -3;
  *count = written;
  return int64_t(p - out);
}
