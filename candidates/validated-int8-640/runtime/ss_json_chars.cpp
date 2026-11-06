#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <system_error>

// Generic bounded fast path with a conservative correctly-rounded fallback.
// Output must remain byte-identical to the original fixed-precision writer.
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
    auto slow = [&] {
      auto result = std::to_chars(p, end, value, std::chars_format::fixed, precision);
      if (result.ec != std::errc()) return false;
      p = result.ptr; return true;
    };
    // For the common bounded case, the rounded double product differs from
    // the exact product by less than 2^-24. Fall back well before a half-way
    // rounding boundary, and for large values, so the result is identical to
    // the correctly rounded std::to_chars representation, including -0.
    if (precision != 2 && precision != 5) return slow();
    const uint64_t base = precision == 2 ? 100 : 100000;
    double scaled = std::fabs(value) * static_cast<double>(base);
    if (!std::isfinite(scaled) || scaled >= 1073741824.0) return slow();
    uint64_t rounded = static_cast<uint64_t>(scaled);
    double remainder = scaled - static_cast<double>(rounded);
    if (std::fabs(remainder - 0.5) <= 0.000002) return slow();
    if (remainder > 0.5) ++rounded;
    if (std::signbit(value)) {
      if (p == end) return false;
      *p++ = '-';
    }
    auto result = std::to_chars(p, end, rounded / base);
    if (result.ec != std::errc()) return false;
    p = result.ptr;
    if (end - p < precision + 1) return false;
    *p++ = '.';
    char* digits = p;
    p += precision;
    uint64_t fraction = rounded % base;
    for (int i = precision - 1; i >= 0; --i) {
      digits[i] = static_cast<char>('0' + fraction % 10);
      fraction /= 10;
    }
    return true;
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
