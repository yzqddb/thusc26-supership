// Standalone SuperShip worker. No image paths are inspected until READY.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <turbojpeg.h>
#include "json.hpp"
#include "ss_resize_variable.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <unordered_map>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

extern "C" int64_t ss_format_coco_limited(const int64_t*, const int64_t*, const float*,
                                          const float*, int, int, double, int, char*, size_t, int64_t*);

namespace {
#ifndef SS_MODEL_WORKERS
#define SS_MODEL_WORKERS 8
#endif
constexpr int kSize = SS_SIZE, kBatch = SS_BATCH, kQueries = 300, kWorkers = SS_MODEL_WORKERS, kSlots = 24;
constexpr size_t kPixels = size_t(3) * kSize * kSize;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

void cuda_check(cudaError_t result, const char* op) {
  if (result != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(result));
}

std::vector<unsigned char> read_bytes(const std::string& path) {
  // Bulk reads remain inside the timed request and avoid per-byte iteration.
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open file: " + path);
  auto end = in.tellg();
  if (end < 0 || uintmax_t(end) > uintmax_t(SIZE_MAX) ||
      uintmax_t(end) > uintmax_t(std::numeric_limits<std::streamsize>::max()))
    throw std::runtime_error("cannot determine file size: " + path);
  std::vector<unsigned char> bytes(static_cast<size_t>(end));
  in.seekg(0, std::ios::beg);
  if (!in || (!bytes.empty() && !in.read(reinterpret_cast<char*>(bytes.data()),
                                          static_cast<std::streamsize>(bytes.size()))))
    throw std::runtime_error("cannot read file: " + path);
  return bytes;
}

struct Image { std::string path; int64_t id; };
struct Coefficients { int first; std::vector<int16_t> weights; };
struct AxisCoefficients { std::vector<Coefficients> entries; int precision; };

AxisCoefficients make_coefficients(int source, int target) {
  if (source < 1 || target < 1) throw std::runtime_error("invalid image size");
  double scale = double(source) / target;
  double support = std::max(1.0, scale);
  AxisCoefficients result; result.entries.resize(target);
  std::vector<std::vector<double>> floating(target);
  double maximum = 0;
  for (int x = 0; x < target; ++x) {
    double center = (x + 0.5) * scale;
    int first = std::max(0, int(center - support + 0.5));
    int last = std::min(source, int(center + support + 0.5));
    result.entries[x].first = first;
    double sum = 0;
    for (int k = first; k < last; ++k) {
      double weight = std::max(0.0, 1.0 - std::abs((k + 0.5 - center) / support));
      floating[x].push_back(weight); sum += weight;
    }
    if (sum <= 0) throw std::runtime_error("invalid resize weights");
    for (double& weight : floating[x]) { weight /= sum; maximum = std::max(maximum, weight); }
  }
  int precision = 0;
  for (; precision < 22; ++precision)
    if (int(0.5 + maximum * (1 << (precision + 1))) >= (1 << 15)) break;
  result.precision = precision;
  for (int x = 0; x < target; ++x) for (double weight : floating[x])
    result.entries[x].weights.push_back(int16_t(0.5 + weight * (1 << precision)));
  return result;
}

void resize_chw(const unsigned char* rgb, int width, int height, unsigned char* dst) {
  if (width < 1 || height < 1) throw std::runtime_error("invalid decoded image");
  if (width == kSize && height == kSize) {
    for (size_t p = 0; p < size_t(kSize) * kSize; ++p)
      for (int c = 0; c < 3; ++c) dst[c * size_t(kSize) * kSize + p] = rgb[p * 3 + c];
    return;
  }
  // Cache only generic interpolation coefficients by dimensions, never pixels
  // or detections. The cache starts empty for every worker process.
  thread_local int cached_width = 0, cached_height = 0;
  thread_local AxisCoefficients xw, yw;
  if (cached_width != width) { xw = make_coefficients(width, kSize); cached_width = width; }
  if (cached_height != height) { yw = make_coefficients(height, kSize); cached_height = height; }
  std::vector<unsigned char> temp(size_t(height) * kSize * 3);
  for (int y = 0; y < height; ++y) for (int x = 0; x < kSize; ++x) {
    int accum[3] = {1 << (xw.precision - 1), 1 << (xw.precision - 1), 1 << (xw.precision - 1)};
    const auto& a = xw.entries[x];
    const auto* pixel = rgb + (size_t(y) * width + a.first) * 3;
    if (a.weights.size() == 2) {
      for (int c = 0; c < 3; ++c) accum[c] += pixel[c] * a.weights[0] + pixel[3 + c] * a.weights[1];
    } else {
      for (size_t k = 0; k < a.weights.size(); ++k)
        for (int c = 0; c < 3; ++c) accum[c] += pixel[3 * k + c] * a.weights[k];
    }
    for (int c = 0; c < 3; ++c) temp[(size_t(y) * kSize + x) * 3 + c] =
        static_cast<unsigned char>(std::clamp(accum[c] >> xw.precision, 0, 255));
  }
  for (int y = 0; y < kSize; ++y) for (int x = 0; x < kSize; ++x) {
    int accum[3] = {1 << (yw.precision - 1), 1 << (yw.precision - 1), 1 << (yw.precision - 1)};
    const auto& a = yw.entries[y];
    const auto* pixel = &temp[(size_t(a.first) * kSize + x) * 3];
    if (a.weights.size() == 2) {
      for (int c = 0; c < 3; ++c) accum[c] += pixel[c] * a.weights[0] + pixel[kSize * 3 + c] * a.weights[1];
    } else {
      for (size_t k = 0; k < a.weights.size(); ++k)
        for (int c = 0; c < 3; ++c) accum[c] += pixel[size_t(k) * kSize * 3 + c] * a.weights[k];
    }
    for (int c = 0; c < 3; ++c)
      dst[size_t(c) * kSize * kSize + size_t(y) * kSize + x] =
          static_cast<unsigned char>(std::clamp(accum[c] >> yw.precision, 0, 255));
  }
}

struct Slot {
  unsigned char* pixels = nullptr;
  size_t index = SIZE_MAX;
  int width = 0, height = 0;
  int decoded_width = 0, decoded_height = 0, already_chw = 0;
};

struct DecodedInfo { int width, height, decoded_width, decoded_height, already_chw; };

class DecodePool {
 public:
  DecodePool() : slots_(kSlots) {
    for (int i = 0; i < kWorkers; ++i) threads_.emplace_back([this] { worker(); });
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return ready_ == kWorkers || error_; });
    if (error_) { lock.unlock(); stop(); std::rethrow_exception(error_); }
  }
  ~DecodePool() { stop(); }
  void start(const std::vector<Image>& images, unsigned char* pinned_buffer) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!pinned_buffer) throw std::runtime_error("missing pinned decode buffer");
    for (int i = 0; i < kSlots; ++i) slots_[i].pixels = pinned_buffer + size_t(i) * SS_RAW_STRIDE;
    images_ = &images; started_ = true; cv_.notify_all();
  }
  DecodedInfo acquire_image(size_t index) {
    std::unique_lock<std::mutex> lock(mu_);
    Slot& slot = slots_[index % kSlots];
    cv_.wait(lock, [&] { return slot.index == index || error_; });
    if (error_) std::rethrow_exception(error_);
    return {slot.width, slot.height, slot.decoded_width, slot.decoded_height, slot.already_chw};
  }
  void release_through(size_t end) {
    std::lock_guard<std::mutex> lock(mu_);
    if (end < consumed_ || end > images_->size()) throw std::runtime_error("invalid decode release");
    for (size_t index = consumed_; index < end; ++index) {
      Slot& slot = slots_[index % kSlots];
      if (slot.index != index) throw std::runtime_error("decode release before completion");
      slot.index = SIZE_MAX;
    }
    consumed_ = end;
    cv_.notify_all();
  }
  void stop() {
    { std::lock_guard<std::mutex> lock(mu_); stopped_ = true; cv_.notify_all(); }
    for (auto& thread : threads_) if (thread.joinable()) thread.join();
  }
 private:
  void worker() noexcept {
    tjhandle handle = nullptr;
    try {
      handle = tjInitDecompress();
      if (!handle) throw std::runtime_error("TurboJPEG initialization failed");
      const char* adaptive_value = std::getenv("SS_DECODE_ADAPTIVE");
      bool adaptive = adaptive_value && std::string(adaptive_value) == "1";
      int factor_count = 0;
      const tjscalingfactor* factors = tjGetScalingFactors(&factor_count);
      if (adaptive && (!factors || factor_count < 1)) throw std::runtime_error("JPEG scaling factors unavailable");
      {
        std::lock_guard<std::mutex> lock(mu_); ++ready_; cv_.notify_all();
      }
      while (true) {
        size_t index;
        {
          std::unique_lock<std::mutex> lock(mu_);
          cv_.wait(lock, [&] { return stopped_ || (started_ && (next_ >= images_->size() || next_ < consumed_ + kSlots)); });
          if (stopped_ || next_ >= images_->size()) break;
          index = next_++;
        }
        const auto& image = (*images_)[index];
        auto bytes = read_bytes(image.path);
        int width = 0, height = 0, subsample = 0, colorspace = 0;
        std::vector<unsigned char> rgb;
        Slot& slot = slots_[index % kSlots];
        bool decoded_to_slot = false;
        int decoded_width = 0, decoded_height = 0;
        if (!bytes.empty() && tjDecompressHeader3(handle, bytes.data(), bytes.size(),
                &width, &height, &subsample, &colorspace) == 0 && width > 0 && height > 0) {
          tjscalingfactor factor{1, 1};
          int longest = std::max(width, height);
          if (adaptive) {
            int best_edge = INT32_MAX;
            for (int f = 0; f < factor_count; ++f) {
              auto candidate = factors[f];
              if (candidate.num > candidate.denom) continue;
              int edge = TJSCALED(longest, candidate);
              if (edge >= kSize && (edge < best_edge ||
                  (edge == best_edge && (candidate.num < factor.num ||
                   (candidate.num == factor.num && candidate.denom < factor.denom))))) {
                best_edge = edge; factor = candidate;
              }
            }
          } else if (longest >= int(kSize * 1.5)) {
            factor = {1, 2};
          }
          decoded_width = TJSCALED(width, factor); decoded_height = TJSCALED(height, factor);
          if (size_t(decoded_width) > SIZE_MAX / size_t(decoded_height) / 3)
            throw std::runtime_error("image too large");
          if (decoded_width <= 1024 && decoded_height <= 1024) {
            decoded_to_slot = tjDecompress2(handle, bytes.data(), bytes.size(), slot.pixels,
                                            decoded_width, 0, decoded_height, TJPF_RGB, 0) == 0;
          } else {
            rgb.resize(size_t(decoded_width) * decoded_height * 3);
            if (tjDecompress2(handle, bytes.data(), bytes.size(), rgb.data(), decoded_width, 0,
                              decoded_height, TJPF_RGB, 0) != 0) rgb.clear();
          }
        }
        if (!decoded_to_slot && rgb.empty()) {
          int channels = 0;
          if (bytes.size() > INT32_MAX) throw std::runtime_error("image file too large");
          unsigned char* pixels = stbi_load_from_memory(bytes.data(), int(bytes.size()),
                                                        &width, &height, &channels, 3);
          if (!pixels) throw std::runtime_error("cannot decode image: " + image.path);
          decoded_width = width; decoded_height = height;
          rgb.assign(pixels, pixels + size_t(width) * height * 3);
          stbi_image_free(pixels);
        }
        int already_chw = decoded_width > 1024 || decoded_height > 1024;
        if (already_chw) resize_chw(rgb.data(), decoded_width, decoded_height, slot.pixels);
        else if (!decoded_to_slot) std::memcpy(slot.pixels, rgb.data(), rgb.size());
        {
          std::lock_guard<std::mutex> lock(mu_);
          slot.width = width; slot.height = height;
          slot.decoded_width = decoded_width; slot.decoded_height = decoded_height;
          slot.already_chw = already_chw; slot.index = index; cv_.notify_all();
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu_); if (!error_) error_ = std::current_exception(); cv_.notify_all();
    }
    if (handle) tjDestroy(handle);
  }
  std::vector<Slot> slots_;
  std::vector<std::thread> threads_;
  std::mutex mu_; std::condition_variable cv_;
  const std::vector<Image>* images_ = nullptr;
  size_t next_ = 0, consumed_ = 0;
  int ready_ = 0; bool started_ = false, stopped_ = false;
  std::exception_ptr error_;
};

// Keep the metadata vector alive until every decode thread has stopped,
// including when a later image or an output operation fails.
struct DecodeStopGuard {
  DecodePool& pool;
  ~DecodeStopGuard() { pool.stop(); }
};

class Logger final : public nvinfer1::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) std::fprintf(stderr, "TensorRT: %s\n", message);
  }
};

struct OutputBatch {
  std::vector<int64_t> ids, labels;
  std::vector<float> boxes, scores;
};

class Engine {
 public:
  explicit Engine(const std::string& path) {
    // The generic plugin is loaded during model initialization, before READY.
    if (!dlopen("runtime/lib/libss_deform.so", RTLD_NOW | RTLD_GLOBAL))
      throw std::runtime_error(std::string("cannot load sampling plugin: ") + dlerror());
    auto blob = read_bytes(path);
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) throw std::runtime_error("cannot create TensorRT runtime");
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("cannot deserialize TensorRT engine");
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("cannot create TensorRT context");
    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaStreamCreate(&stream_), "cudaStreamCreate");
    cuda_check(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "create copy stream");
    add_tensor("images", {kBatch, 3, kSize, kSize}, nvinfer1::DataType::kUINT8, &images_, &dev_images_, kBatch * kPixels, kSlots * size_t(SS_RAW_STRIDE));
    add_tensor("sizes", {kBatch, 2}, nvinfer1::DataType::kINT64, &sizes_active_, &dev_sizes_, kBatch * 2 * sizeof(int64_t));
    add_tensor("labels", {kBatch, kQueries}, nvinfer1::DataType::kINT64, &labels_, &dev_labels_, kBatch * kQueries * sizeof(int64_t));
    add_tensor("boxes", {kBatch, kQueries, 4}, nvinfer1::DataType::kFLOAT, &boxes_, &dev_boxes_, kBatch * kQueries * 4 * sizeof(float));
    add_tensor("scores", {kBatch, kQueries}, nvinfer1::DataType::kFLOAT, &scores_, &dev_scores_, kBatch * kQueries * sizeof(float));
    cuda_check(cudaMalloc(&dev_resize_info_, kBatch * sizeof(SSResizeInfo)), "allocate resize metadata");
    cuda_check(cudaHostAlloc(&resize_info_active_, kBatch * sizeof(SSResizeInfo), 0), "allocate active resize metadata");
    std::memset(resize_info_active_, 0, kBatch * sizeof(SSResizeInfo));
    for (int i = 0; i < kBatch; ++i) static_cast<SSResizeInfo*>(resize_info_active_)[i].already_chw = 1;
    std::fill_n(static_cast<int64_t*>(sizes_active_), kBatch * 2, int64_t(kSize));
    for (int slot = 0; slot < kPipelineSlots; ++slot) {
      cuda_check(cudaMalloc(&dev_raw_[slot], kBatch * size_t(SS_RAW_STRIDE)), "allocate raw image buffer");
      cuda_check(cudaHostAlloc(&sizes_[slot], kBatch * 2 * sizeof(int64_t), 0), "allocate host size buffer");
      cuda_check(cudaHostAlloc(&resize_info_[slot], kBatch * sizeof(SSResizeInfo), 0), "allocate host resize metadata");
      cuda_check(cudaEventCreateWithFlags(&copy_ready_[slot], cudaEventDisableTiming), "create copy event");
      std::memset(resize_info_[slot], 0, kBatch * sizeof(SSResizeInfo));
      for (int i = 0; i < kBatch; ++i) static_cast<SSResizeInfo*>(resize_info_[slot])[i].already_chw = 1;
      std::fill_n(static_cast<int64_t*>(sizes_[slot]), kBatch * 2, int64_t(kSize));
    }
    cuda_check(cudaMalloc(&dev_raw_table_, kPipelineSlots * sizeof(void*)), "allocate input pointer table");
    cuda_check(cudaMemcpy(dev_raw_table_, dev_raw_.data(), kPipelineSlots * sizeof(void*), cudaMemcpyHostToDevice), "initialize input pointer table");
    cuda_check(cudaMemsetAsync(dev_raw_[0], 0, kBatch * size_t(SS_RAW_STRIDE), stream_), "initialize synthetic input");
    enqueue();
    cuda_check(cudaStreamSynchronize(stream_), "warmup synchronize");
    cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "begin graph capture");
    enqueue();
    cuda_check(cudaStreamEndCapture(stream_, &graph_), "end graph capture");
    cuda_check(cudaGraphInstantiateWithFlags(&graph_exec_, graph_, 0), "instantiate graph");
  }
  // On an error path, wait for any submitted work before TensorRT objects are
  // destroyed by normal C++ unwinding. Successful cleanup clears both streams.
  ~Engine() {
    if (copy_stream_) cudaStreamSynchronize(copy_stream_);
    if (stream_) cudaStreamSynchronize(stream_);
  }
  unsigned char* input_buffer() { return static_cast<unsigned char*>(images_); }
  unsigned char* image(int group, int index) {
    return input_buffer() + size_t(group * kBatch + index) * SS_RAW_STRIDE;
  }
  void set_size(int slot, int index, int width, int height) {
    auto* p = static_cast<int64_t*>(sizes_[slot]); p[2 * index] = width; p[2 * index + 1] = height;
  }
  void set_resize_info(int slot, int index, const DecodedInfo& decoded) {
    if (index == 0) { need_large_[slot] = false; copy_width_[slot] = 0; }
    size_t required = decoded.already_chw ? kPixels :
        size_t(decoded.decoded_width) * decoded.decoded_height * 3;
    if (required == 0 || required > size_t(SS_RAW_STRIDE))
      throw std::runtime_error("decoded input exceeds slot capacity");
    copy_width_[slot] = std::max(copy_width_[slot], required);
    auto& info = static_cast<SSResizeInfo*>(resize_info_[slot])[index];
    info.width = decoded.decoded_width; info.height = decoded.decoded_height;
    info.already_chw = decoded.already_chw;
    if (info.already_chw) return;
    if (info.width > kSize || info.height > kSize) need_large_[slot] = true;
    auto populate = [this](int dimension, SSResizeAxis* out) -> int {
      auto found = axis_cache_.find(dimension);
      if (found == axis_cache_.end()) {
        auto coefficients = make_coefficients(dimension, kSize);
        CachedAxis axis{}; axis.precision = coefficients.precision;
        for (int i = 0; i < kSize; ++i) {
          const auto& c = coefficients.entries[i];
          if (c.weights.empty() || c.weights.size() > 4) throw std::runtime_error("unsupported GPU resize span");
          axis.entries[i].first = c.first; axis.entries[i].count = c.weights.size();
          for (size_t j = 0; j < c.weights.size(); ++j) axis.entries[i].weights[j] = c.weights[j];
        }
        found = axis_cache_.emplace(dimension, axis).first;
      }
      std::memcpy(out, found->second.entries.data(), sizeof(SSResizeAxis) * kSize);
      return found->second.precision;
    };
    info.xprecision = populate(info.width, info.x);
    info.yprecision = populate(info.height, info.y);
  }
  void prepare(int slot, int group, const std::vector<int64_t>& ids) {
    int count = int(ids.size());
    if (slot < 0 || slot >= kPipelineSlots || count < 1 || count > kBatch ||
        group < 0 || group >= kGroups || active_slot_ == slot || !pending_ids_[slot].empty())
      throw std::runtime_error("invalid or already active pipeline slot");
    for (int i = count; i < kBatch; ++i) {
      std::memcpy(image(group, i), image(group, count - 1), copy_width_[slot]);
      auto* p = static_cast<int64_t*>(sizes_[slot]); p[2 * i] = p[2 * (count - 1)]; p[2 * i + 1] = p[2 * (count - 1) + 1];
      static_cast<SSResizeInfo*>(resize_info_[slot])[i] = static_cast<SSResizeInfo*>(resize_info_[slot])[count - 1];
    }
    // Copy into a separate device input on a nonblocking stream. The caller
    // waits for copy_ready_ before releasing the pinned decode ring slots.
    size_t width = (copy_width_[slot] + 127) & ~size_t(127);
    copy_images(slot, group, width);
    cuda_check(cudaEventRecord(copy_ready_[slot], copy_stream_), "record input copy completion");
    pending_ids_[slot] = ids;
  }
  void wait_copy(int slot) {
    if (slot < 0 || slot >= kPipelineSlots || pending_ids_[slot].empty())
      throw std::runtime_error("no pending input copy");
    cuda_check(cudaEventSynchronize(copy_ready_[slot]), "wait for input copy");
  }
  void launch(int slot) {
    if (slot < 0 || slot >= kPipelineSlots || active_slot_ != -1 || pending_ids_[slot].empty())
      throw std::runtime_error("invalid or overlapping inference");
    cuda_check(cudaStreamWaitEvent(stream_, copy_ready_[slot], 0), "wait for copied input");
    // The graph and TensorRT bindings stay fixed; only the resize kernel
    // selects one of two preallocated input buffers through device metadata.
    std::memcpy(sizes_active_, sizes_[slot], kBatch * 2 * sizeof(int64_t));
    std::memcpy(resize_info_active_, resize_info_[slot], kBatch * sizeof(SSResizeInfo));
    static_cast<SSResizeInfo*>(resize_info_active_)[0].batch_large = need_large_[slot] ? 1 : 0;
    static_cast<SSResizeInfo*>(resize_info_active_)[0].input_slot = slot;
    cuda_check(cudaGraphLaunch(graph_exec_, stream_), "graph launch");
    active_slot_ = slot;
  }
  OutputBatch collect(int slot) {
    if (slot < 0 || slot >= kPipelineSlots || active_slot_ != slot || pending_ids_[slot].empty())
      throw std::runtime_error("no matching pending inference");
    cuda_check(cudaStreamSynchronize(stream_), "graph synchronize");
    active_slot_ = -1;
    int count = int(pending_ids_[slot].size());
    OutputBatch out; out.ids.swap(pending_ids_[slot]);
    auto* labels = static_cast<int64_t*>(labels_); out.labels.assign(labels, labels + size_t(count) * kQueries);
    auto* boxes = static_cast<float*>(boxes_); out.boxes.assign(boxes, boxes + size_t(count) * kQueries * 4);
    auto* scores = static_cast<float*>(scores_); out.scores.assign(scores, scores + size_t(count) * kQueries);
    return out;
  }
  void synchronize() { cuda_check(cudaDeviceSynchronize(), "device synchronize"); }
  // Called only after decode and writer threads have joined and device work
  // has completed. Report cleanup failures instead of hiding them at exit.
  void cleanup() {
    cuda_check(cudaGraphExecDestroy(graph_exec_), "destroy graph executable");
    cuda_check(cudaGraphDestroy(graph_), "destroy graph");
    for (int slot = 0; slot < kPipelineSlots; ++slot) {
      cuda_check(cudaEventDestroy(copy_ready_[slot]), "destroy copy event");
    }
    context_.reset();
    engine_.reset();
    runtime_.reset();
    for (void* p : {dev_images_, dev_sizes_, dev_labels_, dev_boxes_, dev_scores_, dev_raw_table_, dev_raw_[0], dev_raw_[1], dev_resize_info_})
      cuda_check(cudaFree(p), "free device buffer");
    for (void* p : {images_, sizes_active_, sizes_[0], sizes_[1], labels_, boxes_, scores_, resize_info_active_, resize_info_[0], resize_info_[1]})
      cuda_check(cudaFreeHost(p), "free pinned host buffer");
    cuda_check(cudaStreamDestroy(copy_stream_), "destroy copy stream");
    copy_stream_ = nullptr;
    cuda_check(cudaStreamDestroy(stream_), "destroy CUDA stream");
    stream_ = nullptr;
  }
 private:
  void add_tensor(const char* name, std::initializer_list<int> shape, nvinfer1::DataType dtype,
                  void** host, void** device, size_t bytes, size_t host_bytes = 0) {
    auto dims = engine_->getTensorShape(name);
    if (dims.nbDims != int(shape.size()) || engine_->getTensorDataType(name) != dtype)
      throw std::runtime_error(std::string("unexpected engine tensor: ") + name);
    int i = 0; for (int x : shape) if (dims.d[i++] != x) throw std::runtime_error("unexpected engine shape");
    cuda_check(cudaHostAlloc(host, host_bytes ? host_bytes : bytes, 0), "cudaHostAlloc");
    cuda_check(cudaMalloc(device, bytes), "cudaMalloc");
    if (!context_->setTensorAddress(name, *device)) throw std::runtime_error("cannot bind tensor");
  }
  void copy_images(int slot, int group, size_t width) {
    if (width == 0 || width > size_t(SS_RAW_STRIDE)) throw std::runtime_error("invalid copy width");
    cuda_check(cudaMemcpy2DAsync(dev_raw_[slot], SS_RAW_STRIDE, image(group, 0), SS_RAW_STRIDE,
                                width, kBatch, cudaMemcpyHostToDevice, copy_stream_), "copy images");
  }
  void enqueue() {
    cuda_check(cudaMemcpyAsync(dev_resize_info_, resize_info_active_, kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, stream_), "copy resize metadata");
    cuda_check(ss_launch_resize_indirect(static_cast<const uint8_t* const*>(dev_raw_table_), static_cast<uint8_t*>(dev_images_),
                                        static_cast<const SSResizeInfo*>(dev_resize_info_), stream_), "resize images");
    cuda_check(cudaMemcpyAsync(dev_sizes_, sizes_active_, kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "copy sizes");
    if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
    cuda_check(cudaMemcpyAsync(labels_, dev_labels_, kBatch * kQueries * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "copy labels");
    cuda_check(cudaMemcpyAsync(boxes_, dev_boxes_, kBatch * kQueries * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy boxes");
    cuda_check(cudaMemcpyAsync(scores_, dev_scores_, kBatch * kQueries * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy scores");
  }
  Logger logger_; std::unique_ptr<nvinfer1::IRuntime> runtime_; std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  static_assert(kSlots % kBatch == 0, "decode slots must contain whole batches");
  static constexpr int kGroups = kSlots / kBatch;
  static constexpr int kPipelineSlots = 2;
  cudaStream_t stream_ = nullptr, copy_stream_ = nullptr;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
  std::array<cudaEvent_t, kPipelineSlots> copy_ready_{};
  void *images_ = nullptr, *labels_ = nullptr, *boxes_ = nullptr, *scores_ = nullptr;
  void *sizes_active_ = nullptr, *resize_info_active_ = nullptr, *dev_raw_table_ = nullptr;
  std::array<void*, kPipelineSlots> sizes_{}, resize_info_{}, dev_raw_{};
  void *dev_images_ = nullptr, *dev_sizes_ = nullptr, *dev_labels_ = nullptr, *dev_boxes_ = nullptr, *dev_scores_ = nullptr;
  void *dev_resize_info_ = nullptr;
  struct CachedAxis { int precision; std::array<SSResizeAxis, kSize> entries; };
  std::unordered_map<int, CachedAxis> axis_cache_;
  std::array<bool, kPipelineSlots> need_large_{};
  std::array<size_t, kPipelineSlots> copy_width_{};
  std::array<std::vector<int64_t>, kPipelineSlots> pending_ids_;
  int active_slot_ = -1;
};

class Writer {
 public:
  Writer(double threshold, int class_limit) : threshold_(threshold), class_limit_(class_limit) {
    thread_ = std::thread([this] { run(); });
  }
  ~Writer() { abort(); }
  void start(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_); path_ = path; started_ = true; cv_.notify_all();
  }
  void submit(OutputBatch batch) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return queue_.size() < 8 || error_; });
    if (error_) std::rethrow_exception(error_);
    queue_.push_back(std::move(batch)); cv_.notify_all();
  }
  int64_t finish() {
    { std::lock_guard<std::mutex> lock(mu_); finished_ = true; cv_.notify_all(); }
    if (thread_.joinable()) thread_.join();
    if (error_) std::rethrow_exception(error_);
    return count_;
  }
  void abort() {
    { std::lock_guard<std::mutex> lock(mu_); aborted_ = true; cv_.notify_all(); }
    if (thread_.joinable()) thread_.join();
  }
 private:
  void run() noexcept {
    FILE* file = nullptr;
    // setvbuf retains this storage through fclose, including error handling.
    std::vector<char> io_buffer;
    try {
      std::string path;
      { std::unique_lock<std::mutex> lock(mu_); cv_.wait(lock, [&] { return started_ || aborted_; });
        if (aborted_) return; path = path_; }
      auto parent = std::filesystem::path(path).parent_path();
      if (!parent.empty()) std::filesystem::create_directories(parent);
      file = std::fopen(path.c_str(), "wb");
      if (!file) throw std::runtime_error("cannot open output");
      io_buffer.resize(1 << 20);
      std::vector<char> formatted(size_t(kBatch) * kQueries * 256 + 1);
      if (std::setvbuf(file, io_buffer.data(), _IOFBF, io_buffer.size()) != 0 || std::fputc('[', file) == EOF)
        throw std::runtime_error("cannot initialize output");
      bool first = true;
      size_t bytes_since_writeback = 0;
      while (true) {
        OutputBatch batch;
        { std::unique_lock<std::mutex> lock(mu_); cv_.wait(lock, [&] { return !queue_.empty() || finished_ || aborted_; });
          if (aborted_) { std::fclose(file); return; }
          if (queue_.empty() && finished_) break;
          batch = std::move(queue_.front()); queue_.pop_front(); cv_.notify_all(); }
        int64_t written = 0;
        int64_t bytes = ss_format_coco_limited(batch.ids.data(), batch.labels.data(), batch.boxes.data(),
          batch.scores.data(), int(batch.ids.size()), kQueries, threshold_, class_limit_,
          formatted.data(), formatted.size(), &written);
        if (bytes < 0 || written < 0 || written > int64_t(batch.ids.size()) * kQueries)
          throw std::runtime_error("invalid detections");
        if (written) {
          if (!first && std::fputc(',', file) == EOF) throw std::runtime_error("cannot write output");
          if (std::fwrite(formatted.data(), 1, bytes, file) != size_t(bytes)) throw std::runtime_error("cannot write output");
          first = false;
          bytes_since_writeback += size_t(bytes) + 1;
          if (bytes_since_writeback >= (1u << 20)) {
            if (std::fflush(file) != 0) throw std::runtime_error("cannot flush output");
            // Begin ordinary writeback early; the final fsync still waits for
            // all data and metadata, including the closing JSON delimiter.
            if (sync_file_range(fileno(file), 0, 0, SYNC_FILE_RANGE_WRITE) != 0 &&
                errno != ENOSYS && errno != EINVAL && errno != EOPNOTSUPP)
              throw std::runtime_error("cannot start output writeback");
            bytes_since_writeback = 0;
          }
        }
        count_ += written;
      }
      if (std::fputc(']', file) == EOF || std::fflush(file) != 0 || fsync(fileno(file)) != 0)
        throw std::runtime_error("cannot finalize output");
      if (std::fclose(file) != 0) { file = nullptr; throw std::runtime_error("cannot close output"); }
      file = nullptr;
    } catch (...) {
      if (file) std::fclose(file);
      std::lock_guard<std::mutex> lock(mu_); error_ = std::current_exception(); cv_.notify_all();
    }
  }
  std::thread thread_; std::mutex mu_; std::condition_variable cv_; std::deque<OutputBatch> queue_;
  std::string path_; bool started_ = false, finished_ = false, aborted_ = false;
  int64_t count_ = 0; std::exception_ptr error_; double threshold_; int class_limit_;
};

int run() {
  double threshold = 0;
  if (const char* value = std::getenv("SS_SCORE_THRESHOLD")) {
    char* end = nullptr; threshold = std::strtod(value, &end);
    if (!end || end == value || *end || !std::isfinite(threshold) || threshold < 0 || threshold > 1)
      throw std::runtime_error("SS_SCORE_THRESHOLD must be between 0 and 1");
  }
  int class_limit = 0;
  if (const char* value = std::getenv("SS_PER_CLASS_LIMIT")) {
    if (std::string(value) == "100") class_limit = 100;
    else if (std::string(value) != "0") throw std::runtime_error("SS_PER_CLASS_LIMIT must be 0 or 100");
  }
  DecodePool pool;
  Writer writer(threshold, class_limit);
  Engine engine("runtime/model_lean.engine");
  std::printf("THU_RS_READY\n"); std::fflush(stdout);
  std::string line;
  if (!std::getline(std::cin, line)) throw std::runtime_error("missing worker request");
  Json request = Json::parse(line);
  for (const char* key : {"image_dir", "meta_file", "output_file"})
    if (!request.contains(key) || !request[key].is_string() || request[key].get<std::string>().empty())
      throw std::runtime_error("invalid worker request");
  std::string root = request["image_dir"], metadata = request["meta_file"], output = request["output_file"];
  auto raw = read_bytes(metadata); Json meta = Json::parse(raw);
  if (!meta.contains("images") || !meta["images"].is_array()) throw std::runtime_error("missing image metadata");
  std::vector<Image> images; std::set<int64_t> seen;
  for (const auto& item : meta["images"]) {
    if (!item.is_object() || !item.contains("id") || !item["id"].is_number_integer() ||
        !item.contains("file_name") || !item["file_name"].is_string()) throw std::runtime_error("invalid image metadata");
    int64_t id = item["id"].get<int64_t>();
    if (!seen.insert(id).second) throw std::runtime_error("duplicate image id");
    images.push_back({(std::filesystem::path(root) / item["file_name"].get<std::string>()).string(), id});
  }
  auto started = Clock::now();
  writer.start(output); pool.start(images, engine.input_buffer());
  DecodeStopGuard stop_on_exit{pool};
  size_t processed = 0, batch_index = 0;
  int pending_slot = -1;
  while (processed < images.size()) {
    int count = int(std::min<size_t>(kBatch, images.size() - processed));
    int group = int((processed / kBatch) % (kSlots / kBatch));
    int slot = int(batch_index % 2);
    std::vector<int64_t> ids; ids.reserve(count);
    for (int j = 0; j < count; ++j) {
      auto info = pool.acquire_image(processed + j);
      engine.set_size(slot, j, info.width, info.height); engine.set_resize_info(slot, j, info);
      ids.push_back(images[processed + j].id);
    }
    engine.prepare(slot, group, ids);
    engine.wait_copy(slot);
    // Decode workers may reuse these host slots only after H2D is complete.
    pool.release_through(processed + count);
    if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
    engine.launch(slot);
    pending_slot = slot;
    processed += count;
    ++batch_index;
  }
  if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
  pool.stop();
  int64_t detections = writer.finish();
  engine.synchronize();
  if (processed != images.size() || detections < 0 || detections > int64_t(images.size()) * kQueries)
    throw std::runtime_error("incomplete processing");
  engine.cleanup();
  double seconds = std::chrono::duration<double>(Clock::now() - started).count();
  std::fprintf(stderr, "wrote %ld detections for %zu images in %.3fs\n", long(detections), processed, seconds);
  std::fflush(stderr); std::fflush(stdout);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2 || std::string(argv[1]) != "--worker") throw std::runtime_error("expected --worker");
    return run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "SuperShip worker: %s\n", e.what());
    return 1;
  }
}
