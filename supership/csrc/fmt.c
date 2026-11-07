// Fast COCO detection JSON formatting for SuperShip.
// Same numbers as the baseline writer: bbox = [x1, y1, x2 - x1, y2 - y1] rounded
// to 2 decimals, score rounded to 5 decimals (round half away from zero on the
// double value, like Python's round() up to representation ties).
#include <math.h>
#include <stdint.h>
#include <string.h>

static char *put_uint(char *p, uint64_t v) {
    char tmp[24];
    int n = 0;
    do {
        tmp[n++] = (char)('0' + v % 10);
        v /= 10;
    } while (v);
    while (n) *p++ = tmp[--n];
    return p;
}

static char *put_int(char *p, long long v) {
    if (v < 0) {
        *p++ = '-';
        return put_uint(p, (uint64_t)(-v));
    }
    return put_uint(p, (uint64_t)v);
}

// Fixed point with `digits` decimals, trailing zeros trimmed (like repr of a rounded float).
static char *put_fixed(char *p, double v, int digits, double scale) {
    double r = round(v * scale);
    if (!isfinite(r)) r = 0.0;
    if (r == 0.0) {
        *p++ = '0';
        return p;
    }
    if (r < 0) {
        *p++ = '-';
        r = -r;
    }
    uint64_t q = (uint64_t)r;
    uint64_t div = 1;
    for (int i = 0; i < digits; i++) div *= 10;
    uint64_t ip = q / div, fp = q % div;
    p = put_uint(p, ip);
    if (fp) {
        char frac[8];
        for (int i = digits - 1; i >= 0; i--) {
            frac[i] = (char)('0' + fp % 10);
            fp /= 10;
        }
        int len = digits;
        while (len > 0 && frac[len - 1] == '0') len--;
        *p++ = '.';
        memcpy(p, frac, len);
        p += len;
    }
    return p;
}

// Formats rows [0, n_img) x top `k` detections. `first` != 0 means no leading comma.
// Returns the number of bytes written into out (caller sizes it at n_img*k*128).
long long format_batch(int n_img, int k, int stride, const long long *image_ids,
                       const int *labels, const float *boxes, const float *scores,
                       float threshold, int first, char *out, long long *count) {
    char *p = out;
    long long c = 0;
    for (int i = 0; i < n_img; i++) {
        const int *lab = labels + (long long)i * stride;
        const float *box = boxes + (long long)i * stride * 4;
        const float *sco = scores + (long long)i * stride;
        for (int j = 0; j < k; j++) {
            float s = sco[j];
            if (!(s >= threshold)) continue;
            if (!first) *p++ = ',';
            first = 0;
            double x1 = box[4 * j], y1 = box[4 * j + 1], x2 = box[4 * j + 2], y2 = box[4 * j + 3];
            memcpy(p, "{\"image_id\":", 12); p += 12;
            p = put_int(p, image_ids[i]);
            memcpy(p, ",\"category_id\":", 15); p += 15;
            p = put_int(p, lab[j]);
            memcpy(p, ",\"bbox\":[", 9); p += 9;
            p = put_fixed(p, x1, 2, 100.0); *p++ = ',';
            p = put_fixed(p, y1, 2, 100.0); *p++ = ',';
            p = put_fixed(p, x2 - x1, 2, 100.0); *p++ = ',';
            p = put_fixed(p, y2 - y1, 2, 100.0);
            memcpy(p, "],\"score\":", 10); p += 10;
            double sd = s;
            if (sd > 1.0) sd = 1.0;
            if (sd < 0.0) sd = 0.0;
            p = put_fixed(p, sd, 5, 100000.0);
            *p++ = '}';
            c++;
        }
    }
    *count = c;
    return (long long)(p - out);
}
