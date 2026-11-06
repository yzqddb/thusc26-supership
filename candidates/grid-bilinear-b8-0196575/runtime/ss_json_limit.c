#include <inttypes.h>
#include <locale.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* If scores are descending, keep at most `class_limit` detections per image
 * and class. The official COCO scorer uses maxDets=100 separately per class.
 * If inputs are not descending, keep all detections so that this optimization
 * cannot silently change which detections the scorer would retain. */
int64_t ss_format_coco_limited(const int64_t *ids, const int64_t *labels,
                               const float *boxes, const float *scores,
                               int batch, int queries, double threshold, int class_limit,
                               char *out, size_t capacity, int64_t *count) {
    if (!ids || !labels || !boxes || !scores || !out || !count ||
        batch < 0 || queries < 0 || !isfinite(threshold) || class_limit < 0) return -1;
    if (!setlocale(LC_NUMERIC, "C")) return -1;
    size_t used = 0;
    int64_t written = 0;
    for (int i = 0; i < batch; ++i) {
        int seen[3] = {0, 0, 0};
        int sorted = 1;
        for (int j = 0; j < queries; ++j) {
            size_t k = (size_t)i * (size_t)queries + (size_t)j;
            if (!isfinite(scores[k]) || scores[k] < 0.0f || scores[k] > 1.0f ||
                labels[k] < 0 || labels[k] > 2) return -2;
            if (j && scores[k] > scores[k - 1]) sorted = 0;
        }
        for (int j = 0; j < queries; ++j) {
            size_t k = (size_t)i * (size_t)queries + (size_t)j;
            double score = scores[k];
            if (score < threshold) continue;
            if (class_limit && sorted && seen[labels[k]]++ >= class_limit) continue;
            double x1 = boxes[4 * k], y1 = boxes[4 * k + 1];
            double x2 = boxes[4 * k + 2], y2 = boxes[4 * k + 3];
            if (!isfinite(x1) || !isfinite(y1) || !isfinite(x2) || !isfinite(y2)) return -2;
            if (used >= capacity) return -3;
            int size = snprintf(out + used, capacity - used,
                "%s{\"image_id\":%" PRId64 ",\"category_id\":%" PRId64
                ",\"bbox\":[%.2f,%.2f,%.2f,%.2f],\"score\":%.5f}",
                written ? "," : "", ids[i], labels[k], x1, y1, x2 - x1, y2 - y1, score);
            if (size < 0 || (size_t)size >= capacity - used) return -3;
            used += (size_t)size;
            ++written;
        }
    }
    *count = written;
    return (int64_t)used;
}
