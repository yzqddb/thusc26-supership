// Experimental generic fused multi-scale bilinear sampling and weighted sum.
// It contains no evaluation data or per-image logic.
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <string>

namespace ss_deform {
using namespace nvinfer1;
constexpr char kName[] = "SSDeformableSample";
constexpr char kVersion[] = "1";

template <typename T> __device__ float to_float(T v) { return static_cast<float>(v); }
template <> __device__ float to_float<__half>(__half v) { return __half2float(v); }
template <typename T> __device__ T from_float(float v) { return static_cast<T>(v); }
template <> __device__ __half from_float<__half>(float v) { return __float2half_rn(v); }

template <typename Value, typename Grid>
__device__ float sample_point(const Value* value, const Grid* grid, int n, int c, int q, int p,
                              int channels, int h, int w, int queries, int points) {
  int64_t g = ((int64_t(n) * queries + q) * points + p) * 2;
  float x = ((to_float(grid[g]) + 1.0f) * w - 1.0f) * 0.5f;
  float y = ((to_float(grid[g + 1]) + 1.0f) * h - 1.0f) * 0.5f;
  if (!isfinite(x) || !isfinite(y) || x <= -1.0f || x >= float(w) || y <= -1.0f || y >= float(h)) return 0.0f;
  int x0 = int(floorf(x)), y0 = int(floorf(y)), x1 = x0 + 1, y1 = y0 + 1;
  float dx = x - x0, dy = y - y0;
  int64_t base = (int64_t(n) * channels + c) * h * w;
  auto at = [&](int yy, int xx) {
    return yy >= 0 && yy < h && xx >= 0 && xx < w ? to_float(value[base + int64_t(yy) * w + xx]) : 0.0f;
  };
  float out = at(y0,x0)*(1-dx)*(1-dy) + at(y0,x1)*dx*(1-dy)
            + at(y1,x0)*(1-dx)*dy + at(y1,x1)*dx*dy;
  return to_float(from_float<Value>(out));
}

template <typename Value, typename Grid>
__global__ void fused(const Value* v0, const Grid* g0, const Value* v1, const Grid* g1,
                      const Value* v2, const Grid* g2, const Value* weights, Value* output,
                      int n, int c, int qcount, int h0, int w0, int p0,
                      int h1, int w1, int p1, int h2, int w2, int p2) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t count = int64_t(n) * c * qcount;
  if (i >= count) return;
  int q = int(i % qcount), channel = int((i / qcount) % c), batch = int(i / (int64_t(qcount) * c));
  const Value* values[3] = {v0, v1, v2};
  const Grid* grids[3] = {g0, g1, g2};
  int heights[3] = {h0, h1, h2}, widths[3] = {w0, w1, w2}, points[3] = {p0, p1, p2};
  int total_points = p0 + p1 + p2, offset = 0;
  float sum = 0.0f;
#pragma unroll
  for (int level=0; level<3; ++level) {
    for (int p=0; p<points[level]; ++p) {
      float sampled = sample_point(values[level], grids[level], batch, channel, q, p,
                                   c, heights[level], widths[level], qcount, points[level]);
      float weight = to_float(weights[(int64_t(batch) * qcount + q) * total_points + offset + p]);
      sum += to_float(from_float<Value>(sampled * weight));
    }
    offset += points[level];
  }
  output[i] = from_float<Value>(sum);
}

class DeformPlugin final : public IPluginV2DynamicExt {
 public:
  char const* getPluginType() const noexcept override { return kName; }
  char const* getPluginVersion() const noexcept override { return kVersion; }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  size_t getSerializationSize() const noexcept override { return 0; }
  void serialize(void*) const noexcept override {}
  void destroy() noexcept override { delete this; }
  IPluginV2DynamicExt* clone() const noexcept override {
    try { auto* p = new DeformPlugin; p->ns_ = ns_; return p; } catch (...) { return nullptr; }
  }
  void setPluginNamespace(char const* value) noexcept override {
    try { ns_ = value ? value : ""; } catch (...) { ns_.clear(); }
  }
  char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }
  DataType getOutputDataType(int32_t, DataType const* inputs, int32_t) const noexcept override { return inputs[0]; }
  DimsExprs getOutputDimensions(int32_t output, DimsExprs const* inputs, int32_t count, IExprBuilder&) noexcept override {
    DimsExprs result{};
    if (output != 0 || count != 7 || inputs[0].nbDims != 4 || inputs[1].nbDims != 4) {
      result.nbDims = -1; return result;
    }
    result.nbDims = 3; result.d[0] = inputs[0].d[0]; result.d[1] = inputs[0].d[1]; result.d[2] = inputs[1].d[1];
    return result;
  }
  bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* d, int32_t ni, int32_t no) noexcept override {
    if (ni != 7 || no != 1 || pos < 0 || pos > 7 || d[pos].format != TensorFormat::kLINEAR) return false;
    if (pos == 0 || pos == 1) return d[pos].type == DataType::kFLOAT || d[pos].type == DataType::kHALF;
    if (pos == 3 || pos == 5) return d[pos].type == d[1].type;
    return d[pos].type == d[0].type;
  }
  void configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override {}
  size_t getWorkspaceSize(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept override { return 0; }
  int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
                  void* const* outputs, void*, cudaStream_t stream) noexcept override {
    for (int i=0; i<7; ++i) if (in[i].dims.nbDims != 4) return 1;
    if (out[0].dims.nbDims != 3) return 1;
    int n=in[0].dims.d[0], c=in[0].dims.d[1], queries=in[1].dims.d[1];
    int h[3], w[3], p[3], total=0;
    for (int level=0; level<3; ++level) {
      auto const& v=in[level*2].dims; auto const& g=in[level*2+1].dims;
      h[level]=v.d[2]; w[level]=v.d[3]; p[level]=g.d[2]; total+=p[level];
      if (v.d[0]!=n || v.d[1]!=c || g.d[0]!=n || g.d[1]!=queries || g.d[3]!=2 ||
          h[level]<=0 || w[level]<=0 || p[level]<=0) return 1;
    }
    auto const& a=in[6].dims;
    if (n<=0 || c<=0 || queries<=0 || a.d[0]!=n || a.d[1]!=1 || a.d[2]!=queries || a.d[3]!=total) return 1;
    int64_t count=int64_t(n)*c*queries;
    int blocks=int((count+255)/256);
#define LAUNCH(V, G) fused<V, G><<<blocks,256,0,stream>>>(static_cast<V const*>(inputs[0]), \
  static_cast<G const*>(inputs[1]), static_cast<V const*>(inputs[2]), static_cast<G const*>(inputs[3]), \
  static_cast<V const*>(inputs[4]), static_cast<G const*>(inputs[5]), static_cast<V const*>(inputs[6]), \
  static_cast<V*>(outputs[0]), n,c,queries,h[0],w[0],p[0],h[1],w[1],p[1],h[2],w[2],p[2])
    if (in[0].type==DataType::kFLOAT && in[1].type==DataType::kFLOAT) { LAUNCH(float,float); }
    else if (in[0].type==DataType::kFLOAT && in[1].type==DataType::kHALF) { LAUNCH(float,__half); }
    else if (in[0].type==DataType::kHALF && in[1].type==DataType::kFLOAT) { LAUNCH(__half,float); }
    else if (in[0].type==DataType::kHALF && in[1].type==DataType::kHALF) { LAUNCH(__half,__half); }
    else return 1;
#undef LAUNCH
    return cudaPeekAtLastError()==cudaSuccess ? 0 : 1;
  }
 private:
  std::string ns_;
};

class DeformCreator final : public IPluginCreator {
 public:
  char const* getPluginName() const noexcept override { return kName; }
  char const* getPluginVersion() const noexcept override { return kVersion; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
  IPluginV2* createPlugin(char const*, PluginFieldCollection const*) noexcept override { return make(); }
  IPluginV2* deserializePlugin(char const*, void const*, size_t length) noexcept override { return length==0 ? make() : nullptr; }
  void setPluginNamespace(char const* value) noexcept override {
    try { ns_ = value ? value : ""; } catch (...) { ns_.clear(); }
  }
  char const* getPluginNamespace() const noexcept override { return ns_.c_str(); }
 private:
  IPluginV2* make() noexcept {
    try { auto* p = new DeformPlugin; p->setPluginNamespace(ns_.c_str()); return p; } catch (...) { return nullptr; }
  }
  PluginFieldCollection fields_{0, nullptr};
  std::string ns_;
};
REGISTER_TENSORRT_PLUGIN(DeformCreator);
}  // namespace ss_deform
