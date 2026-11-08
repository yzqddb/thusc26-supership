#pragma once
// Coefficient-input path shared by the worker (host) and ss_coef.cu (device).
#include <cstdint>
#include <cuda_runtime_api.h>
#include "ss_resize_variable.h"

#define SS_COEF_EDGE 1024
#define SS_COEF_TAPS 6
#define SS_COEF_YUV (SS_COEF_EDGE * SS_COEF_EDGE * 3 / 2)
#define SS_COEF_BYTES ((256 + SS_COEF_EDGE * SS_COEF_EDGE * 3 / 2) * 2)

struct SSCoefTables {
  uint8_t* yuv;    // [batch][SS_COEF_YUV]
  uint8_t* inter;  // [batch][3][SS_COEF_EDGE][SS_SIZE]
  int* idx;        // [SS_SIZE][SS_COEF_TAPS] PIL BILINEAR source indices (same for both axes)
  int* kk;         // [SS_SIZE][SS_COEF_TAPS] fixed-point weights (22 fractional bits)
  int* tab;        // [4][256] libjpeg YCbCr->RGB tables: Cr_r, Cb_b, Cr_g, Cb_g
};

extern "C" cudaError_t ss_launch_coef(const uint8_t* const* inputs, uint8_t* output, const SSResizeInfo* info,
                                      const SSCoefTables* t, cudaStream_t stream);
void ss_coef_init(SSCoefTables* t);
extern "C" int ss_decode_coef(const unsigned char* data, unsigned long size, short* dst, size_t capacity,
                              int* out_w, int* out_h);
