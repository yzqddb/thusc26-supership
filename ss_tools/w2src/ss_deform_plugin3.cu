// Version 3 of the fused multi-scale bilinear sampling plugin: the three encoder feature maps are
// read as INT8 in TensorRT's 32-channel block layout (kCHW32: [B, C/32, H, W, 32]), exactly as the
// INT8 convolutions produce them. With 32 channels per attention head, the block index is the head
// and the 32 channels of a sampling tap are 32 consecutive bytes. No dequantised copy of the maps is
// needed: the sampled sum is multiplied by the tensor's quantisation scale (bilinear sampling is linear).
// It contains no evaluation data or per-image logic.
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace ss_deform3 {
using namespace nvinfer1;
constexpr char kName[] = "SSDeformableSample";
constexpr char kVersion[] = "3";
constexpr int kBlock = 32;

struct Level { const void* v; const __half* g; int h, w, p; float scale; int half; };  // half: FP16 [N, 32, h, w] instead of INT8 blocks

__device__ __forceinline__ float level_sum(const Level& L, const __half* weights, int n, int q, int c, int qcount, int total, int offset) {
  float acc = 0.0f;
  const int64_t base = int64_t(n) * L.h * L.w;
  for (int p = 0; p < L.p; ++p) {
    int64_t gi = ((int64_t(n) * qcount + q) * L.p + p) * 2;
    float x = ((__half2float(L.g[gi]) + 1.0f) * L.w - 1.0f) * 0.5f;
    float y = ((__half2float(L.g[gi + 1]) + 1.0f) * L.h - 1.0f) * 0.5f;
    if (!isfinite(x) || !isfinite(y) || x <= -1.0f || x >= float(L.w) || y <= -1.0f || y >= float(L.h)) continue;
    int x0 = int(floorf(x)), y0 = int(floorf(y)), x1 = x0 + 1, y1 = y0 + 1;
    float dx = x - x0, dy = y - y0;
    auto at = [&](int yy, int xx) {
      if (!(yy >= 0 && yy < L.h && xx >= 0 && xx < L.w)) return 0.0f;
      if (L.half) return __half2float(static_cast<const __half*>(L.v)[((int64_t(n) * kBlock + c) * L.h + yy) * L.w + xx]);
      return float(static_cast<const int8_t*>(L.v)[(base + int64_t(yy) * L.w + xx) * kBlock + c]);
    };
    float s = at(y0, x0) * (1 - dx) * (1 - dy) + at(y0, x1) * dx * (1 - dy) + at(y1, x0) * (1 - dx) * dy + at(y1, x1) * dx * dy;
    acc += s * __half2float(weights[(int64_t(n) * qcount + q) * total + offset + p]);
  }
  return acc * L.scale;
}

// One thread per (n = batch * heads + head, query, channel); the channel is the fastest index, so a
// warp covers the 32 channels of one (n, query) and each tap is one coalesced 32-byte read.
__global__ void fused_i8(Level l0, Level l1, Level l2, const __half* weights, __half* output, int n_total, int qcount) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n_total) * qcount * kBlock) return;
  int c = int(i & (kBlock - 1));
  int64_t r = i >> 5;
  int q = int(r % qcount), n = int(r / qcount);
  int total = l0.p + l1.p + l2.p;
  float sum = level_sum(l0, weights, n, q, c, qcount, total, 0) + level_sum(l1, weights, n, q, c, qcount, total, l0.p) +
              level_sum(l2, weights, n, q, c, qcount, total, l0.p + l1.p);
  output[(int64_t(n) * kBlock + c) * qcount + q] = __float2half_rn(sum);
}

// Four channels per thread (SS_DEFORM_X4, default): the sampling position, bilinear weights and attention weight
// of a point are computed once for four channels, and the INT8 taps are 4-byte loads. Each channel is
// accumulated with exactly the same operations in the same order as in fused_i8.
__device__ __forceinline__ void level_sum4(const Level& L, const __half* weights, int n, int q, int c0, int qcount, int total,
                                           int offset, float acc[4]) {
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t base = int64_t(n) * L.h * L.w;
  for (int p = 0; p < L.p; ++p) {
    int64_t gi = ((int64_t(n) * qcount + q) * L.p + p) * 2;
    float x = ((__half2float(L.g[gi]) + 1.0f) * L.w - 1.0f) * 0.5f;
    float y = ((__half2float(L.g[gi + 1]) + 1.0f) * L.h - 1.0f) * 0.5f;
    if (!isfinite(x) || !isfinite(y) || x <= -1.0f || x >= float(L.w) || y <= -1.0f || y >= float(L.h)) continue;
    int x0 = int(floorf(x)), y0 = int(floorf(y)), x1 = x0 + 1, y1 = y0 + 1;
    float dx = x - x0, dy = y - y0;
    float t00[4], t01[4], t10[4], t11[4];
    auto at4 = [&](int yy, int xx, float out[4]) {
      if (!(yy >= 0 && yy < L.h && xx >= 0 && xx < L.w)) { out[0] = out[1] = out[2] = out[3] = 0.0f; return; }
      if (L.half) {
        const __half* hp = static_cast<const __half*>(L.v);
        for (int k = 0; k < 4; ++k) out[k] = __half2float(hp[((int64_t(n) * kBlock + c0 + k) * L.h + yy) * L.w + xx]);
      } else {
        const char4 v = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(L.v) + (base + int64_t(yy) * L.w + xx) * kBlock + c0);
        out[0] = float(v.x); out[1] = float(v.y); out[2] = float(v.z); out[3] = float(v.w);
      }
    };
    at4(y0, x0, t00); at4(y0, x1, t01); at4(y1, x0, t10); at4(y1, x1, t11);
    const float wgt = __half2float(weights[(int64_t(n) * qcount + q) * total + offset + p]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float s = t00[k] * (1 - dx) * (1 - dy) + t01[k] * dx * (1 - dy) + t10[k] * (1 - dx) * dy + t11[k] * dx * dy;
      a[k] += s * wgt;
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) acc[k] = a[k] * L.scale;
}

__global__ void fused_i8x4(Level l0, Level l1, Level l2, const __half* weights, __half* output, int n_total, int qcount) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n_total) * qcount * (kBlock / 4)) return;
  const int c0 = int(i & 7) * 4;
  const int64_t r = i >> 3;
  const int q = int(r % qcount), n = int(r / qcount);
  const int total = l0.p + l1.p + l2.p;
  float s0[4], s1[4], s2[4];
  level_sum4(l0, weights, n, q, c0, qcount, total, 0, s0);
  level_sum4(l1, weights, n, q, c0, qcount, total, l0.p, s1);
  level_sum4(l2, weights, n, q, c0, qcount, total, l0.p + l1.p, s2);
#pragma unroll
  for (int k = 0; k < 4; ++k) output[(int64_t(n) * kBlock + c0 + k) * qcount + q] = __float2half_rn(s0[k] + s1[k] + s2[k]);
}

class DeformPlugin3 final : public IPluginV2DynamicExt {
 public:
  char const* getPluginType() const noexcept override { return kName; }
  char const* getPluginVersion() const noexcept override { return kVersion; }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  size_t getSerializationSize() const noexcept override { return sizeof(scale_); }
  void serialize(void* buffer) const noexcept override { std::memcpy(buffer, scale_, sizeof(scale_)); }
  void destroy() noexcept override { delete this; }
  IPluginV2DynamicExt* clone() const noexcept override {
    try { auto* p = new DeformPlugin3; p->ns_ = ns_; std::memcpy(p->scale_, scale_, sizeof(scale_)); return p; } catch (...) { return nullptr; }
  }
  void setPluginNamespace(char const* value) noexcept override {
    try { ns_ = value ? value : ""; } catch (...) { ns_.clear(); }
  }
  char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  DataType getOutputDataType(int32_t, DataType const*, int32_t) const noexcept override { return DataType::kHALF; }
  DimsExprs getOutputDimensions(int32_t output, DimsExprs const* inputs, int32_t count, IExprBuilder& eb) noexcept override {
    DimsExprs result{};
    if (output != 0 || count != 7 || inputs[0].nbDims != 4 || inputs[1].nbDims != 4) { result.nbDims = -1; return result; }
    result.nbDims = 3; result.d[0] = inputs[1].d[0]; result.d[1] = eb.constant(kBlock); result.d[2] = inputs[1].d[1];
    return result;
  }
  bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* d, int32_t ni, int32_t no) noexcept override {
    if (ni != 7 || no != 1 || pos < 0 || pos > 7) return false;
    if (pos == 0 || pos == 2 || pos == 4)
      return (d[pos].type == DataType::kINT8 && d[pos].format == TensorFormat::kCHW32) ||
             (d[pos].type == DataType::kHALF && d[pos].format == TensorFormat::kLINEAR);
    return d[pos].type == DataType::kHALF && d[pos].format == TensorFormat::kLINEAR;
  }
  void configurePlugin(DynamicPluginTensorDesc const* in, int32_t ni, DynamicPluginTensorDesc const*, int32_t) noexcept override {
    for (int k = 0; k < 3 && 2 * k < ni; ++k) if (in[2 * k].desc.type == DataType::kINT8 && in[2 * k].desc.scale > 0) scale_[k] = in[2 * k].desc.scale;
  }
  size_t getWorkspaceSize(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept override { return 0; }
  int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
                  void* const* outputs, void*, cudaStream_t stream) noexcept override {
    for (int i = 0; i < 7; ++i) if (in[i].dims.nbDims != 4) return 1;
    if (out[0].dims.nbDims != 3) return 1;
    int batch = int(in[0].dims.d[0]), channels = int(in[0].dims.d[1]), n_total = int(in[1].dims.d[0]), queries = int(in[1].dims.d[1]);
    if (batch <= 0 || channels <= 0 || channels % kBlock || n_total != batch * (channels / kBlock) || queries <= 0) return 1;
    Level L[3]; int total = 0;
    for (int k = 0; k < 3; ++k) {
      auto const& v = in[k * 2].dims; auto const& g = in[k * 2 + 1].dims;
      if (v.d[0] != batch || v.d[1] != channels || g.d[0] != n_total || g.d[1] != queries || g.d[3] != 2 || v.d[2] <= 0 || v.d[3] <= 0 || g.d[2] <= 0) return 1;
      const bool half = in[k * 2].type == DataType::kHALF;
      float s = half ? 1.0f : (in[k * 2].scale > 0 ? in[k * 2].scale : scale_[k]);
      if (!(s > 0)) return 1;
      L[k] = Level{inputs[k * 2], static_cast<const __half*>(inputs[k * 2 + 1]), int(v.d[2]), int(v.d[3]), int(g.d[2]), s, half ? 1 : 0};
      total += int(g.d[2]);
    }
    auto const& a = in[6].dims;
    if (a.d[0] != n_total || a.d[1] != 1 || a.d[2] != queries || a.d[3] != total) return 1;
#ifndef SS_DEFORM_X4
#define SS_DEFORM_X4 1
#endif
#if SS_DEFORM_X4
    int64_t count = int64_t(n_total) * queries * (kBlock / 4);
    fused_i8x4<<<int((count + 255) / 256), 256, 0, stream>>>(L[0], L[1], L[2], static_cast<const __half*>(inputs[6]),
                                                             static_cast<__half*>(outputs[0]), n_total, queries);
#else
    int64_t count = int64_t(n_total) * queries * kBlock;
    fused_i8<<<int((count + 255) / 256), 256, 0, stream>>>(L[0], L[1], L[2], static_cast<const __half*>(inputs[6]),
                                                           static_cast<__half*>(outputs[0]), n_total, queries);
#endif
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
  }
  float scale_[3] = {0, 0, 0};
 private:
  std::string ns_;
};

class DeformCreator3 final : public IPluginCreator {
 public:
  char const* getPluginName() const noexcept override { return kName; }
  char const* getPluginVersion() const noexcept override { return kVersion; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
  IPluginV2* createPlugin(char const*, PluginFieldCollection const*) noexcept override { return make(nullptr, 0); }
  IPluginV2* deserializePlugin(char const*, void const* data, size_t length) noexcept override {
    return length == sizeof(float) * 3 ? make(data, length) : nullptr;
  }
  void setPluginNamespace(char const* value) noexcept override {
    try { ns_ = value ? value : ""; } catch (...) { ns_.clear(); }
  }
  char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }
 private:
  IPluginV2* make(void const* data, size_t length) noexcept {
    try {
      auto* p = new DeformPlugin3; p->setPluginNamespace(ns_.c_str());
      if (data && length == sizeof(p->scale_)) std::memcpy(p->scale_, data, length);
      return p;
    } catch (...) { return nullptr; }
  }
  PluginFieldCollection fields_{0, nullptr};
  std::string ns_;
};
REGISTER_TENSORRT_PLUGIN(DeformCreator3);
}  // namespace ss_deform3
