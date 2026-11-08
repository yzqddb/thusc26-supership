#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Baseline, interleaved YCbCr 4:2:0, whole MCUs, no restart markers.
// Unsupported JPEGs must use the existing libjpeg path.
struct HuffTable {
    int maxcode[17], offset[17];
    uint16_t lookup[256];
    uint8_t values[256];
    int count;
};
struct HuffImage {
    HuffTable table[8];  // DC 0..3, AC 4..7
    int dc[3], ac[3];
    int width, height, bytes, segment0, segments;
    size_t offset;
    int16_t quant[192];
};
// 0: supported, 1: unsupported, -1: invalid/truncated.
int huff_prepare(const uint8_t*, size_t, uint8_t*, size_t, HuffImage*);
struct HuffScratch {
    int4 *a, *b;
    int *counts, *starts;
    int *passes;  // per image; negative means decode failed (do not consume output)
};
cudaError_t huff_alloc(HuffScratch*, int images, int segments);
void huff_free(HuffScratch*);
cudaError_t huff_decode(const uint8_t*, const HuffImage*, int images, int segment_bits,
                       int16_t*, size_t stride, HuffScratch*, cudaStream_t);
