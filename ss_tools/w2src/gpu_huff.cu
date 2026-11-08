// Parallel GPU Huffman decoding of baseline JPEG (3 components, 4:2:0, no restart markers) into
// quantized DCT coefficients, using self-synchronising subsequence decoding:
//   1. every thread decodes its fixed-length bit range starting from a guessed state and records
//      the decoder state at the first codeword that starts after its range; ranges are re-decoded
//      from the recorded states until no recorded state changes (Huffman codes self-synchronise),
//   2. per-range block counts -> exclusive prefix sum -> output block index of every range,
//   3. ranges are decoded once more and coefficients written; DC differences are integrated.
// Output layout per image (int16), identical to ss_decode_coef: [256 header][Y][Cb][Cr] blocks,
// raster order, natural coefficient order.
#include "gpu_huff.h"
#include <cstdio>

__constant__ unsigned char kNatural[64] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

struct HState { long long p; int blk; int k; };

static __device__ __forceinline__ unsigned peek32(const unsigned char* d, long long nbytes, long long p)