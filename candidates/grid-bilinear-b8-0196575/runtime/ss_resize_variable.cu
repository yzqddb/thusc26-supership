#include "ss_resize_variable.h"

template <bool Large>
__global__ void ss_resize_kernel(const uint8_t* input, uint8_t* output, const SSResizeInfo* info) {
  constexpr int area = SS_SIZE * SS_SIZE;
  int pixel = blockIdx.x * blockDim.x + threadIdx.x;
  if (pixel >= SS_BATCH * area) return;
  int batch = pixel / area;
  int p = pixel - batch * area;
  const uint8_t* src = input + size_t(batch) * SS_RAW_STRIDE;
  uint8_t* dst = output + size_t(batch) * 3 * area;
  const SSResizeInfo& image = info[batch];
  if (image.already_chw) {
    for (int c = 0; c < 3; ++c) dst[c * area + p] = src[c * area + p];
    return;
  }
  int y = p / SS_SIZE, x = p - y * SS_SIZE;
  SSResizeAxis ax = image.x[x], ay = image.y[y];
  if constexpr (!Large) {
    int x1 = min(ax.first + 1, image.width - 1), y1 = min(ay.first + 1, image.height - 1);
    size_t p00 = (size_t(ay.first) * image.width + ax.first) * 3;
    size_t p01 = (size_t(ay.first) * image.width + x1) * 3;
    size_t p10 = (size_t(y1) * image.width + ax.first) * 3;
    size_t p11 = (size_t(y1) * image.width + x1) * 3;
    for (int c = 0; c < 3; ++c) {
      int a = (8192 + src[p00 + c] * ax.weights[0] + src[p01 + c] * ax.weights[1]) >> 14;
      int b = (8192 + src[p10 + c] * ax.weights[0] + src[p11 + c] * ax.weights[1]) >> 14;
      int v = (8192 + a * ay.weights[0] + b * ay.weights[1]) >> 14;
      dst[c * area + p] = uint8_t(min(255, max(0, v)));
    }
  } else {
    for (int c = 0; c < 3; ++c) {
      int v = 1 << (image.yprecision - 1);
      for (int ky = 0; ky < ay.count; ++ky) {
        int h = 1 << (image.xprecision - 1);
        size_t start = (size_t(ay.first + ky) * image.width + ax.first) * 3 + c;
        for (int kx = 0; kx < ax.count; ++kx) h += src[start + 3 * kx] * ax.weights[kx];
        h = min(255, max(0, h >> image.xprecision));
        v += h * ay.weights[ky];
      }
      dst[c * area + p] = uint8_t(min(255, max(0, v >> image.yprecision)));
    }
  }
}

extern "C" cudaError_t ss_launch_resize_small(const uint8_t* input, uint8_t* output,
                                               const SSResizeInfo* info, cudaStream_t stream) {
  constexpr int threads = 256, total = SS_BATCH * SS_SIZE * SS_SIZE;
  ss_resize_kernel<false><<<(total + threads - 1) / threads, threads, 0, stream>>>(input, output, info);
  return cudaGetLastError();
}

extern "C" cudaError_t ss_launch_resize_large(const uint8_t* input, uint8_t* output,
                                               const SSResizeInfo* info, cudaStream_t stream) {
  constexpr int threads = 256, total = SS_BATCH * SS_SIZE * SS_SIZE;
  ss_resize_kernel<true><<<(total + threads - 1) / threads, threads, 0, stream>>>(input, output, info);
  return cudaGetLastError();
}
