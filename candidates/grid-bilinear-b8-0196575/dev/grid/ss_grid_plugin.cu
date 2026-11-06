// Experimental TensorRT plugin for generic bilinear GridSample.
// It uses the ordinary align_corners=false, zero-padding semantics and has no
// knowledge of images, datasets, detections or expected model outputs.
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <new>
#include <string>

namespace ss_grid {
using namespace nvinfer1;
constexpr char kName[] = "SSGridSample";
constexpr char kVersion[] = "1";

template <typename T> __device__ float to_float(T value) { return static_cast<float>(value); }
template <> __device__ float to_float<__half>(__half value) { return __half2float(value); }
template <typename T> __device__ T from_float(float value) { return static_cast<T>(value); }
template <> __device__ __half from_float<__half>(float value) { return __float2half_rn(value); }

template <typename Value, typename Grid>
__global__ void bilinear(const Value* input, const Grid* grid, Value* output,
                         int n, int c, int h, int w, int oh, int ow) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t count = int64_t(n) * c * oh * ow;
  if (i >= count) return;
  int ox = int(i % ow);
  int oy = int((i / ow) % oh);
  int channel = int((i / (int64_t(ow) * oh)) % c);
  int batch = int(i / (int64_t(ow) * oh * c));
  int64_t g = ((int64_t(batch) * oh + oy) * ow + ox) * 2;
  float gx = to_float(grid[g]), gy = to_float(grid[g + 1]);
  float x = ((gx + 1.0f) * w - 1.0f) * 0.5f;
  float y = ((gy + 1.0f) * h - 1.0f) * 0.5f;
  if (!isfinite(x) || !isfinite(y) || x <= -1.0f || x >= float(w) || y <= -1.0f || y >= float(h)) {
    output[i] = from_float<Value>(0.0f); return;
  }
  int x0 = int(floorf(x)), y0 = int(floorf(y));
  int x1 = x0 + 1, y1 = y0 + 1;
  float dx = x - x0, dy = y - y0;
  int64_t base = (int64_t(batch) * c + channel) * h * w;
  auto sample = [&](int yy, int xx) {
    return yy >= 0 && yy < h && xx >= 0 && xx < w ? to_float(input[base + int64_t(yy) * w + xx]) : 0.0f;
  };
  float result = sample(y0, x0) * (1.0f - dx) * (1.0f - dy)
               + sample(y0, x1) * dx * (1.0f - dy)
               + sample(y1, x0) * (1.0f - dx) * dy
               + sample(y1, x1) * dx * dy;
  output[i] = from_float<Value>(result);
}

class GridPlugin final : public IPluginV2DynamicExt {
 public:
  GridPlugin() = default;
  char const* getPluginType() const noexcept override { return kName; }
  char const* getPluginVersion() const noexcept override { return kVersion; }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  size_t getSerializationSize() const noexcept override { return 0; }
  void serialize(void*) const noexcept override {}
  void destroy() noexcept override { delete this; }
  IPluginV2DynamicExt* clone() const noexcept override {
    try { auto* p = new GridPlugin; p->ns_ = ns_; return p; } catch (...) { return nullptr; }
  }
  void setPluginNamespace(char const* value) noexcept override {
    try { ns_ = value ? value : ""; } catch (...) { ns_.clear(); }
  }
  char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  DataType getOutputDataType(int32_t, DataType const* inputs, int32_t) const noexcept override { return inputs[0]; }
  DimsExprs getOutputDimensions(int32_t output, DimsExprs const* inputs, int32_t count,
                               IExprBuilder&) noexcept override {
    DimsExprs result{};
    if (output != 0 || count != 2 || inputs[0].nbDims != 4 || inputs[1].nbDims != 4) {
      result.nbDims = -1; return result;
    }
    result.nbDims = 4; result.d[0] = inputs[0].d[0]; result.d[1] = inputs[0].d[1];
    result.d[2] = inputs[1].d[1]; result.d[3] = inputs[1].d[2]; return result;
  }
  bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* d, int32_t ni, int32_t no) noexcept override {
    if (ni != 2 || no != 1 || pos < 0 || pos > 2 || d[pos].format != TensorFormat::kLINEAR) return false;
    if (pos < 2) return d[pos].type == DataType::kFLOAT || d[pos].type == DataType::kHALF;
    return d[2].type == d[0].type;
  }
  void configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override {}
  size_t getWorkspaceSize(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept override { return 0; }
  int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out,
                  void const* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
    if (in[0].dims.nbDims != 4 || in[1].dims.nbDims != 4 || out[0].dims.nbDims != 4) return 1;
    int n = in[0].dims.d[0], c = in[0].dims.d[1], h = in[0].dims.d[2], w = in[0].dims.d[3];
    int oh = in[1].dims.d[1], ow = in[1].dims.d[2];
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || oh <= 0 || ow <= 0 ||
        in[1].dims.d[0] != n || in[1].dims.d[3] != 2) return 1;
    int64_t count = int64_t(n) * c * oh * ow;
    int blocks = int((count + 255) / 256);
#define LAUNCH(V, G) bilinear<V, G><<<blocks, 256, 0, stream>>>(static_cast<V const*>(inputs[0]), \
    static_cast<G const*>(inputs[1]), static_cast<V*>(outputs[0]), n, c, h, w, oh, ow)
    if (in[0].type == DataType::kFLOAT && in[1].type == DataType::kFLOAT) { LAUNCH(float, float); }
    else if (in[0].type == DataType::kFLOAT && in[1].type == DataType::kHALF) { LAUNCH(float, __half); }
    else if (in[0].type == DataType::kHALF && in[1].type == DataType::kFLOAT) { LAUNCH(__half, float); }
    else if (in[0].type == DataType::kHALF && in[1].type == DataType::kHALF) { LAUNCH(__half, __half); }
    else return 1;
#undef LAUNCH
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
  }
 private:
  std::string ns_;
};

class GridCreator final : public IPluginCreator {
 public:
  char const* getPluginName() const noexcept override { return kName; }
  char const* getPluginVersion() const noexcept override { return kVersion; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
  IPluginV2* createPlugin(char const*, PluginFieldCollection const*) noexcept override { return make(); }
  IPluginV2* deserializePlugin(char const*, void const*, size_t length) noexcept override {
    return length == 0 ? make() : nullptr;
  }
  void setPluginNamespace(char const* value) noexcept override {
    try { ns_ = value ? value : ""; } catch (...) { ns_.clear(); }
  }
  char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }
 private:
  IPluginV2* make() noexcept {
    try { auto* p = new GridPlugin; p->setPluginNamespace(ns_.c_str()); return p; } catch (...) { return nullptr; }
  }
  PluginFieldCollection fields_{0, nullptr};
  std::string ns_;
};
REGISTER_TENSORRT_PLUGIN(GridCreator);
}  // namespace ss_grid
