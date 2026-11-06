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
constexpr int kSize = SS_SIZE, kBatch = SS_BATCH, kQueries = 300, kWorkers = 8, kSlots = 64;
constexpr size_t kPixels = size_t(3) * kSize * kSize;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

void cuda_check(cudaError_t result, const char* op) {
  if (result != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(result));
}

std::vector<unsigned char> read_bytes(const std::string& path) {
  // Read each regular file in bulk rather than pushing its bytes individually
  // through an input iterator. The file is still opened only when requested.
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
  std::unique_ptr<unsigned char[]> pixels{new unsigned char[SS_RAW_STRIDE]};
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
  void start(const std::vector<Image>& images) {
    std::lock_guard<std::mutex> lock(mu_);
    images_ = &images; started_ = true; cv_.notify_all();
  }
  DecodedInfo copy_image(size_t index, unsigned char* output) {
    std::unique_lock<std::mutex> lock(mu_);
    Slot& slot = slots_[index % kSlots];
    cv_.wait(lock, [&] { return slot.index == index || error_; });
    if (error_) std::rethrow_exception(error_);
    DecodedInfo info{slot.width, slot.height, slot.decoded_width, slot.decoded_height, slot.already_chw};
    size_t bytes = info.already_chw ? kPixels : size_t(info.decoded_width) * info.decoded_height * 3;
    lock.unlock();
    std::memcpy(output, slot.pixels.get(), bytes);
    lock.lock();
    if (error_) std::rethrow_exception(error_);
    slot.index = SIZE_MAX;
    consumed_ = index + 1;
    cv_.notify_all();
    return info;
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
          rgb.resize(size_t(decoded_width) * decoded_height * 3);
          if (tjDecompress2(handle, bytes.data(), bytes.size(), rgb.data(), decoded_width, 0,
                            decoded_height, TJPF_RGB, 0) != 0) rgb.clear();
        }
        if (rgb.empty()) {
          int channels = 0;
          if (bytes.size() > INT32_MAX) throw std::runtime_error("image file too large");
          unsigned char* pixels = stbi_load_from_memory(bytes.data(), int(bytes.size()),
                                                        &width, &height, &channels, 3);
          if (!pixels) throw std::runtime_error("cannot decode image: " + image.path);
          decoded_width = width; decoded_height = height;
          rgb.assign(pixels, pixels + size_t(width) * height * 3);
          stbi_image_free(pixels);
        }
        Slot& slot = slots_[index % kSlots];
        int already_chw = decoded_width > 1024 || decoded_height > 1024;
        if (already_chw) resize_chw(rgb.data(), decoded_width, decoded_height, slot.pixels.get());
        else std::memcpy(slot.pixels.get(), rgb.data(), rgb.size());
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

class Logger final : public nvinfer1::ILogger {
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kERROR) std::fprintf(stderr, "TensorRT: %s\n", message);
  }
};

// Stop decode threads before the request's image metadata is destroyed, also
// when an image, inference, or output operation raises an exception.
struct DecodeStopGuard {
  DecodePool& pool;
  ~DecodeStopGuard() { pool.stop(); }
};

struct OutputBatch {
  std::vector<int64_t> ids, labels;
  std::vector<float> boxes, scores;
};

class Engine {
 public:
  explicit Engine(const std::string& path) {
    // Load the generic sampling plugin before engine deserialization. This is
    // model initialization and occurs before the worker signals READY.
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
    add_tensor("images", {kBatch, 3, kSize, kSize}, nvinfer1::DataType::kUINT8, &images_, &dev_images_, kBatch * kPixels, kBatch * size_t(SS_RAW_STRIDE));
    add_tensor("sizes", {kBatch, 2}, nvinfer1::DataType::kINT64, &sizes_, &dev_sizes_, kBatch * 2 * sizeof(int64_t));
    add_tensor("labels", {kBatch, kQueries}, nvinfer1::DataType::kINT64, &labels_, &dev_labels_, kBatch * kQueries * sizeof(int64_t));
    add_tensor("boxes", {kBatch, kQueries, 4}, nvinfer1::DataType::kFLOAT, &boxes_, &dev_boxes_, kBatch * kQueries * 4 * sizeof(float));
    add_tensor("scores", {kBatch, kQueries}, nvinfer1::DataType::kFLOAT, &scores_, &dev_scores_, kBatch * kQueries * sizeof(float));
    cuda_check(cudaMalloc(&dev_raw_, kBatch * size_t(SS_RAW_STRIDE)), "allocate raw image buffer");
    cuda_check(cudaMalloc(&dev_resize_info_, kBatch * sizeof(SSResizeInfo)), "allocate resize metadata");
    cuda_check(cudaHostAlloc(&resize_info_, kBatch * sizeof(SSResizeInfo), 0), "allocate host resize metadata");
    std::memset(resize_info_, 0, kBatch * sizeof(SSResizeInfo));
    for (int i = 0; i < kBatch; ++i) static_cast<SSResizeInfo*>(resize_info_)[i].already_chw = 1;
    std::memset(images_, 0, kBatch * size_t(SS_RAW_STRIDE));
    std::fill_n(static_cast<int64_t*>(sizes_), kBatch * 2, int64_t(kSize));
    enqueue(false); cuda_check(cudaStreamSynchronize(stream_), "warmup synchronize");
    cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "begin graph capture");
    enqueue(false);
    cuda_check(cudaStreamEndCapture(stream_, &graph_), "end graph capture");
    cuda_check(cudaGraphInstantiateWithFlags(&graph_exec_, graph_, 0), "instantiate graph");
    cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "begin large graph capture");
    enqueue(true);
    cuda_check(cudaStreamEndCapture(stream_, &graph_large_), "end large graph capture");
    cuda_check(cudaGraphInstantiateWithFlags(&graph_exec_large_, graph_large_, 0), "instantiate large graph");
  }
  unsigned char* image(int index) { return static_cast<unsigned char*>(images_) + size_t(index) * SS_RAW_STRIDE; }
  void set_size(int index, int width, int height) {
    auto* p = static_cast<int64_t*>(sizes_); p[2 * index] = width; p[2 * index + 1] = height;
  }
  void set_resize_info(int index, const DecodedInfo& decoded) {
    if (index == 0) need_large_ = false;
    auto& info = static_cast<SSResizeInfo*>(resize_info_)[index];
    info.width = decoded.decoded_width; info.height = decoded.decoded_height;
    info.already_chw = decoded.already_chw;
    if (info.already_chw) return;
    if (info.width > kSize || info.height > kSize) need_large_ = true;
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
  OutputBatch infer(const std::vector<int64_t>& ids) {
    int count = int(ids.size());
    if (count < 1 || count > kBatch) throw std::runtime_error("invalid batch size");
    for (int i = count; i < kBatch; ++i) {
      size_t bytes = need_large_ ? SS_RAW_STRIDE : kPixels;
      std::memcpy(image(i), image(count - 1), bytes);
      auto* p = static_cast<int64_t*>(sizes_); p[2 * i] = p[2 * (count - 1)]; p[2 * i + 1] = p[2 * (count - 1) + 1];
      static_cast<SSResizeInfo*>(resize_info_)[i] = static_cast<SSResizeInfo*>(resize_info_)[count - 1];
    }
    cuda_check(cudaGraphLaunch(need_large_ ? graph_exec_large_ : graph_exec_, stream_), "graph launch");
    cuda_check(cudaStreamSynchronize(stream_), "graph synchronize");
    OutputBatch out; out.ids = ids;
    auto* labels = static_cast<int64_t*>(labels_); out.labels.assign(labels, labels + size_t(count) * kQueries);
    auto* boxes = static_cast<float*>(boxes_); out.boxes.assign(boxes, boxes + size_t(count) * kQueries * 4);
    auto* scores = static_cast<float*>(scores_); out.scores.assign(scores, scores + size_t(count) * kQueries);
    return out;
  }
  void synchronize() { cuda_check(cudaDeviceSynchronize(), "device synchronize"); }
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
  void enqueue(bool large) {
    cuda_check(cudaMemcpy2DAsync(dev_raw_, SS_RAW_STRIDE, images_, SS_RAW_STRIDE,
                                large ? SS_RAW_STRIDE : kPixels, kBatch, cudaMemcpyHostToDevice, stream_), "copy images");
    cuda_check(cudaMemcpyAsync(dev_resize_info_, resize_info_, kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, stream_), "copy resize metadata");
    auto resize = large ? ss_launch_resize_large : ss_launch_resize_small;
    cuda_check(resize(static_cast<const uint8_t*>(dev_raw_), static_cast<uint8_t*>(dev_images_),
                      static_cast<const SSResizeInfo*>(dev_resize_info_), stream_), "resize images");
    cuda_check(cudaMemcpyAsync(dev_sizes_, sizes_, kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "copy sizes");
    if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
    cuda_check(cudaMemcpyAsync(labels_, dev_labels_, kBatch * kQueries * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "copy labels");
    cuda_check(cudaMemcpyAsync(boxes_, dev_boxes_, kBatch * kQueries * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy boxes");
    cuda_check(cudaMemcpyAsync(scores_, dev_scores_, kBatch * kQueries * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy scores");
  }
  Logger logger_; std::unique_ptr<nvinfer1::IRuntime> runtime_; std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr; cudaGraph_t graph_ = nullptr, graph_large_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr, graph_exec_large_ = nullptr;
  void *images_ = nullptr, *sizes_ = nullptr, *labels_ = nullptr, *boxes_ = nullptr, *scores_ = nullptr;
  void *dev_images_ = nullptr, *dev_sizes_ = nullptr, *dev_labels_ = nullptr, *dev_boxes_ = nullptr, *dev_scores_ = nullptr;
  void *dev_raw_ = nullptr, *dev_resize_info_ = nullptr, *resize_info_ = nullptr;
  struct CachedAxis { int precision; std::array<SSResizeAxis, kSize> entries; };
  std::unordered_map<int, CachedAxis> axis_cache_;
  bool need_large_ = false;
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
            // Start normal writeback early, while decoding/inference continues.
            // The unconditional final fsync below still waits for all data and
            // metadata, including the trailing JSON delimiter, before exit.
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
  writer.start(output); pool.start(images);
  DecodeStopGuard stop_on_exit{pool};
  size_t processed = 0;
  while (processed < images.size()) {
    int count = int(std::min<size_t>(kBatch, images.size() - processed));
    std::vector<int64_t> ids; ids.reserve(count);
    for (int j = 0; j < count; ++j) {
      auto info = pool.copy_image(processed + j, engine.image(j));
      engine.set_size(j, info.width, info.height); engine.set_resize_info(j, info);
      ids.push_back(images[processed + j].id);
    }
    writer.submit(engine.infer(ids)); processed += count;
  }
  pool.stop();
  int64_t detections = writer.finish();
  engine.synchronize();
  if (processed != images.size() || detections < 0 || detections > int64_t(images.size()) * kQueries)
    throw std::runtime_error("incomplete processing");
  double seconds = std::chrono::duration<double>(Clock::now() - started).count();
  std::fprintf(stderr, "wrote %ld detections for %zu images in %.3fs\n", long(detections), processed, seconds);
  std::fflush(stderr); std::fflush(stdout);
  std::_Exit(0);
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
