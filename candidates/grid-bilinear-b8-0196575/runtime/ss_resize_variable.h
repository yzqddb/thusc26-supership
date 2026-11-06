#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

#ifndef SS_MODEL_SIZE
#define SS_MODEL_SIZE 640
#endif
#ifndef SS_MODEL_BATCH
#define SS_MODEL_BATCH 16
#endif
constexpr int SS_SIZE = SS_MODEL_SIZE;
constexpr int SS_BATCH = SS_MODEL_BATCH;
constexpr int SS_RAW_STRIDE = 3 * 1024 * 1024;

struct SSResizeAxis { int32_t first, count; int16_t weights[4]; };
struct SSResizeInfo {
  int32_t width, height, already_chw, xprecision, yprecision;
  SSResizeAxis x[SS_SIZE], y[SS_SIZE];
};

extern "C" cudaError_t ss_launch_resize_small(const uint8_t*, uint8_t*, const SSResizeInfo*, cudaStream_t);
extern "C" cudaError_t ss_launch_resize_large(const uint8_t*, uint8_t*, const SSResizeInfo*, cudaStream_t);
