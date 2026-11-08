#include "gpu_huff.h"
#include <cstring>
#include <climits>

static const uint8_t natural[64] = {
 0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
 35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63};
static int be16(const uint8_t* p) { return (p[0] << 8) | p[1]; }

int huff_prepare(const uint8_t* data, size_t size, uint8_t* entropy, size_t cap, HuffImage* im) {
    if (size < 4 || data[0] != 255 || data[1] != 216) return -1;
    std::memset(im, 0, sizeof(*im));
    int16_t quant[4][64] = {};
    bool haveq[4] = {}, havet[8] = {}, haveframe = false;
    int qid[3] = {};
    size_t p = 2;
    while (p < size) {
        if (data[p++] != 255) return -1;
        while (p < size && data[p] == 255) ++p;
        if (p == size) return -1;
        int marker = data[p++];
        if (marker == 0 || marker == 216 || marker == 217 || (marker >= 208 && marker <= 215)) return -1;
        if (p + 2 > size) return -1;
        int len = be16(data + p);
        if (len < 2 || static_cast<size_t>(len) > size - p) return -1;
        size_t end = p + len;
        p += 2;
        if (marker == 219) { // DQT
            while (p < end) {
                int spec = data[p++], id = spec & 15, prec = spec >> 4;
                if (id > 3 || prec > 1 || p + 64 * (prec + 1) > end) return -1;
                for (int k = 0; k < 64; ++k) {
                    int v = prec ? be16(data + p) : data[p]; p += prec + 1;
                    if (!v || v > SHRT_MAX) return 1;
                    quant[id][natural[k]] = v;
                }
                haveq[id] = true;
            }
        } else if (marker == 196) { // DHT
            while (p < end) {
                int spec = data[p++], id = spec & 15, ac = spec >> 4;
                if (id > 3 || ac > 1 || p + 16 > end) return -1;
                auto& t = im->table[ac * 4 + id];
                std::memset(&t, 0, sizeof(t));
                int count[17] = {}, total = 0;
                for (int k = 1; k <= 16; ++k) total += (count[k] = data[p++]);
                if (total == 0 || total > 256 || p + total > end) return -1;
                std::memcpy(t.values, data + p, total); p += total; t.count = total;
                int code = 0, pos = 0;
                for (int k = 1; k <= 16; ++k) {
                    if (code + count[k] >= (1 << k)) return -1; // JPEG excludes all-ones codes
                    t.offset[k] = pos - code;
                    t.maxcode[k] = count[k] ? code + count[k] - 1 : -1;
                    for (int j = 0; j < count[k]; ++j, ++pos, ++code) {
                        int symbol = t.values[pos];
                        if ((!ac && symbol > 11) || (ac && (symbol & 15) > 10)) return -1;
                        if (k <= 8) for (int b = code << (8-k); b < (code+1) << (8-k); ++b)
                            t.lookup[b] = (k << 8) | symbol;
                    }
                    code <<= 1;
                }
                havet[ac * 4 + id] = true;
            }
        } else if (marker == 192) { // SOF0
            if (haveframe || end - p != 15) return 1;
            if (data[p] != 8 || data[p+5] != 3) return 1;
            im->height = be16(data+p+1); im->width = be16(data+p+3);
            if (!im->width || !im->height || (im->width % 16) || (im->height % 16) ||
                im->width > 1024 || im->height > 1024) return 1;
            for (int c = 0; c < 3; ++c) {
                const auto* x = data+p+6+c*3;
                if (x[0] != c+1 || x[1] != (c == 0 ? 0x22 : 0x11) || x[2] > 3) return 1;
                qid[c] = x[2];
            }
            haveframe = true;
        } else if (marker >= 193 && marker <= 207 && marker != 196 && marker != 200 && marker != 204) {
            return 1; // non-baseline frames
        } else if (marker == 204) { return 1; // arithmetic coding
        } else if (marker == 221) {
            if (end - p != 2) return -1;
            if (be16(data+p)) return 1;
        } else if (marker == 238) {
            if (end-p >= 12 && !std::memcmp(data+p, "Adobe", 5) && data[p+11] != 1) return 1;
        } else if (marker == 218) { // SOS
            if (!haveframe || end - p != 10 || data[p] != 3) return 1;
            for (int c = 0; c < 3; ++c) {
                int spec = data[p+2+c*2];
                if (data[p+1+c*2] != c+1 || (spec >> 4) > 3 || (spec & 15) > 3) return 1;
                im->dc[c] = spec >> 4; im->ac[c] = 4 + (spec & 15);
                if (!havet[im->dc[c]] || !havet[im->ac[c]] || !haveq[qid[c]]) return -1;
                std::memcpy(im->quant+c*64, quant[qid[c]], 128);
            }
            if (data[p+7] != 0 || data[p+8] != 63 || data[p+9] != 0) return 1;
            p = end; size_t out = 0;
            while (p < size) {
                const void* found = std::memchr(data+p, 255, size-p);
                size_t run = found ? static_cast<const uint8_t*>(found)-(data+p) : size-p;
                if (run > cap-out) return -1;
                std::memcpy(entropy+out, data+p, run); out += run; p += run;
                if (p == size) return -1;
                uint8_t v = data[p++];
                if (v == 255) {
                    if (p == size) return -1;
                    int next = data[p++];
                    if (next == 217) {
                        if (!out || out > INT_MAX / 8 || out + 8 > cap) return -1;
                        std::memset(entropy+out, 255, 8); // safe lookahead padding
                        im->bytes = static_cast<int>(out);
                        return 0;
                    }
                    if (next != 0) return 1; // restart or multiple scans: existing decoder
                }
                if (out >= cap) return -1;
                entropy[out++] = v;
            }
            return -1;
        }
        p = end;
    }
    return -1;
}
