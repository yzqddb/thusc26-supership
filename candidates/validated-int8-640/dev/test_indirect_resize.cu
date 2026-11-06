#include "ss_resize_variable.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" cudaError_t ss_launch_resize_small(const uint8_t*, uint8_t*, const SSResizeInfo*, cudaStream_t);
extern "C" cudaError_t ss_launch_resize_large(const uint8_t*, uint8_t*, const SSResizeInfo*, cudaStream_t);

void check(cudaError_t code, const char* what) {
  if (code != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
}

int coefficients(int source, SSResizeAxis* output) {
  const double scale = double(source) / SS_SIZE;
  const double support = std::max(1.0, scale);
  std::array<std::vector<double>, SS_SIZE> floating;
  double maximum = 0;
  for (int x = 0; x < SS_SIZE; ++x) {
    double center = (x + 0.5) * scale;
    int first = std::max(0, int(center - support + 0.5));
    int last = std::min(source, int(center + support + 0.5));
    output[x] = {};
    output[x].first = first;
    double sum = 0;
    for (int k = first; k < last; ++k) {
      double weight = std::max(0.0, 1.0 - std::abs((k + 0.5 - center) / support));
      floating[x].push_back(weight);
      sum += weight;
    }
    if (sum <= 0 || floating[x].empty() || floating[x].size() > 4)
      throw std::runtime_error("unsupported synthetic interpolation span");
    for (double& weight : floating[x]) { weight /= sum; maximum = std::max(maximum, weight); }
  }
  int precision = 0;
  for (; precision < 22; ++precision)
    if (int(0.5 + maximum * (1 << (precision + 1))) >= (1 << 15)) break;
  for (int x = 0; x < SS_SIZE; ++x) {
    output[x].count = int(floating[x].size());
    for (size_t j = 0; j < floating[x].size(); ++j)
      output[x].weights[j] = int16_t(0.5 + floating[x][j] * (1 << precision));
  }
  return precision;
}

int main(int argc, char** argv) {
  try {
    const int trials = argc > 1 ? std::stoi(argv[1]) : 32;
    if (trials < 3 || trials > 100) throw std::runtime_error("invalid trial count");
    constexpr size_t input_bytes = size_t(SS_BATCH) * SS_RAW_STRIDE;
    constexpr size_t output_bytes = size_t(SS_BATCH) * 3 * SS_SIZE * SS_SIZE;
    std::vector<uint8_t> input(input_bytes), second_input(input_bytes), expected(output_bytes), actual(output_bytes);
    std::mt19937 random(20261106);
    for (auto& v : input) v = uint8_t(random());
    for (auto& v : second_input) v = uint8_t(random());
    uint8_t *device_input = nullptr, *device_input2 = nullptr, *device_expected = nullptr, *device_actual = nullptr;
    void* device_table = nullptr;
    SSResizeInfo* device_info = nullptr;
    check(cudaMalloc(&device_input, input_bytes), "cudaMalloc input");
    check(cudaMalloc(&device_input2, input_bytes), "cudaMalloc second input");
    check(cudaMalloc(&device_table, 2 * sizeof(void*)), "cudaMalloc input pointer table");
    check(cudaMalloc(&device_expected, output_bytes), "cudaMalloc expected");
    check(cudaMalloc(&device_actual, output_bytes), "cudaMalloc actual");
    check(cudaMalloc(&device_info, size_t(SS_BATCH) * sizeof(SSResizeInfo)), "cudaMalloc metadata");
    check(cudaMemcpy(device_input, input.data(), input_bytes, cudaMemcpyHostToDevice), "copy input");
    check(cudaMemcpy(device_input2, second_input.data(), input_bytes, cudaMemcpyHostToDevice), "copy second input");
    const std::array<const uint8_t*, 2> input_table = {device_input, device_input2};
    check(cudaMemcpy(device_table, input_table.data(), 2 * sizeof(void*), cudaMemcpyHostToDevice), "copy input pointer table");
    const std::array<std::pair<int,int>, 14> dims = {{{1,1}, {1,640}, {640,1}, {2,3},
      {639,639}, {640,640}, {641,640}, {640,641}, {1024,1024}, {512,768},
      {257,259}, {1024,256}, {480,480}, {320,720}}};
    for (int trial = 0; trial < trials; ++trial) {
      std::array<SSResizeInfo, SS_BATCH> info{};
      bool large = false;
      for (int batch = 0; batch < SS_BATCH; ++batch) {
        size_t index = trial == 0 ? size_t(batch % 6) :
                       trial == 1 ? size_t(6 + batch % 4) : size_t(random() % dims.size());
        auto [width, height] = dims[index];
        auto& item = info[batch];
        item.width = width; item.height = height;
        item.already_chw = (trial % 4 == 2 && batch % 3 == 0);
        if (!item.already_chw) {
          item.xprecision = coefficients(width, item.x);
          item.yprecision = coefficients(height, item.y);
          large = large || width > SS_SIZE || height > SS_SIZE;
        }
      }
      info[0].batch_large = large ? 1 : 0;
      info[0].input_slot = trial % 2;
      check(cudaMemcpy(device_info, info.data(), sizeof(info), cudaMemcpyHostToDevice), "copy metadata");
      auto old = large ? ss_launch_resize_large : ss_launch_resize_small;
      check(old(info[0].input_slot ? device_input2 : device_input, device_expected, device_info, 0), "reference resize");
      check(ss_launch_resize_indirect(static_cast<const uint8_t* const*>(device_table), device_actual, device_info, 0), "indirect resize");
      check(cudaDeviceSynchronize(), "synchronize");
      check(cudaMemcpy(expected.data(), device_expected, output_bytes, cudaMemcpyDeviceToHost), "copy reference");
      check(cudaMemcpy(actual.data(), device_actual, output_bytes, cudaMemcpyDeviceToHost), "copy dynamic");
      if (expected != actual) {
        auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
        throw std::runtime_error("resize mismatch at byte " + std::to_string(mismatch.first - expected.begin()));
      }
      std::printf("PASS trial %d batch_large=%d input_slot=%d\n", trial, int(large), info[0].input_slot);
    }
    check(cudaFree(device_info), "free metadata");
    check(cudaFree(device_actual), "free actual");
    check(cudaFree(device_expected), "free expected");
    check(cudaFree(device_table), "free pointer table");
    check(cudaFree(device_input2), "free second input");
    check(cudaFree(device_input), "free input");
    std::puts("PASS: indirect resize matches the selected reference kernel byte-for-byte");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "resize probe: %s\n", e.what());
    return 1;
  }
}
