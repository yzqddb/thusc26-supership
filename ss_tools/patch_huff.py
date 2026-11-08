"""Add the GPU Huffman pipeline (SS_GPU_HUFF=1) to the C++ worker (run inside runtime/ after patch_coef).

CPU threads only read files, parse JPEG headers and unstuff the entropy data (images that are not
baseline 4:2:0 1024x1024 are decoded on the CPU into CHW pixels instead). Every chunk of 40 images
is copied to the device and Huffman-decoded there into coefficient payloads; then each batch of 8
runs the captured graph (exact IDCT/upsampling/colour/resize kernels + TensorRT) with its input
pointer tables pointed at the chunk buffers.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:90]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, '#include "ss_coef.h"', '#include "ss_coef.h"\n#include "ss_huff.h"\n#include <atomic>')

# separate pointer table for coefficient payloads (defaults to the raw buffers: old behaviour)
s = sub(s, "    cuda_check(cudaMalloc(&dev_raw_table_, kPipelineSlots * sizeof(void*)), \"allocate input pointer table\");",
        "    cuda_check(cudaMalloc(&dev_raw_table_, kPipelineSlots * sizeof(void*)), \"allocate input pointer table\");\n"
        "    cuda_check(cudaMalloc(&dev_coef_table_, kPipelineSlots * sizeof(void*)), \"allocate coefficient pointer table\");\n"
        "    cuda_check(cudaMemcpy(dev_coef_table_, dev_raw_.data(), kPipelineSlots * sizeof(void*), cudaMemcpyHostToDevice), \"init coef table\");\n"
        "    for (int k = 0; k < kPipelineSlots; ++k) cuda_check(cudaHostAlloc(&table_host_[k], 2 * sizeof(void*), 0), \"pinned table\");")
s = sub(s, "    cuda_check(ss_launch_coef(static_cast<const uint8_t* const*>(dev_raw_table_),",
        "    cuda_check(ss_launch_coef(static_cast<const uint8_t* const*>(dev_coef_table_),")
s = sub(s, "  SSCoefTables coef_tables_{};",
        "  SSCoefTables coef_tables_{};\n  void* dev_coef_table_ = nullptr;\n  std::array<void*, 2> table_host_{};")

# Engine: stage a batch whose inputs already live on the device
s = sub(s, "  void wait_copy(int slot) {", r'''  // GPU Huffman path: inputs are already on the device. raw = CHW pixels (fallback images) and
  // coef = coefficient payloads, both with SS_RAW_STRIDE bytes per image.
  void stage_device(int slot, const std::vector<int64_t>& ids, void* raw, void* coef) {
    if (slot < 0 || slot >= kPipelineSlots || active_slot_ == slot || !pending_ids_[slot].empty())
      throw std::runtime_error("invalid or already active pipeline slot");
    int count = int(ids.size());
    for (int i = count; i < kBatch; ++i) {
      auto* p = static_cast<int64_t*>(sizes_[slot]); p[2 * i] = p[2 * (count - 1)]; p[2 * i + 1] = p[2 * (count - 1) + 1];
      static_cast<SSResizeInfo*>(resize_info_[slot])[i] = static_cast<SSResizeInfo*>(resize_info_[slot])[count - 1];
    }
    void** t = static_cast<void**>(table_host_[slot]);
    t[0] = raw; t[1] = coef;
    cuda_check(cudaMemcpyAsync(static_cast<void**>(dev_raw_table_) + slot, &t[0], sizeof(void*), cudaMemcpyHostToDevice, stream_), "raw table");
    cuda_check(cudaMemcpyAsync(static_cast<void**>(dev_coef_table_) + slot, &t[1], sizeof(void*), cudaMemcpyHostToDevice, stream_), "coef table");
    cuda_check(cudaEventRecord(copy_ready_[slot], stream_), "record staged input");
    pending_ids_[slot] = ids;
  }
  cudaStream_t stream() const { return stream_; }
  void wait_copy(int slot) {''')
open(p, "w").write(s)
# In GPU-Huffman mode the CPU decode ring (kSlots x SS_RAW_STRIDE of pinned memory) is never used:
# allocate only one image worth, since pinned host memory is expensive to release at process exit.
s = sub(s, 'add_tensor("images", {kBatch, 3, kSize, kSize}, nvinfer1::DataType::kUINT8, &images_, &dev_images_, kBatch * kPixels, kSlots * size_t(SS_RAW_STRIDE));',
        'add_tensor("images", {kBatch, 3, kSize, kSize}, nvinfer1::DataType::kUINT8, &images_, &dev_images_, kBatch * kPixels, '
        '(std::getenv("SS_GPU_HUFF") && std::string(std::getenv("SS_GPU_HUFF")) == "1") ? size_t(SS_RAW_STRIDE) : kSlots * size_t(SS_RAW_STRIDE));')
open(p, "w").write(s)
print("huff engine patched")

RUN_HUFF = r'''
// ---------------------------------------------------------------------------- GPU Huffman pipeline
namespace huffpipe {
#ifndef SS_HUFF_CHUNK
#define SS_HUFF_CHUNK 40
#endif
constexpr int kChunk = SS_HUFF_CHUNK;
#ifndef SS_HUFF_HOST_SLOT
#define SS_HUFF_HOST_SLOT 1310720  // entropy data or CHW fallback pixels; SS_CPU_FRAC needs SS_COEF_BYTES + 4096
#endif
constexpr size_t kHostSlot = SS_HUFF_HOST_SLOT;
struct ImgMeta { int width = 0, height = 0, eligible = 0; size_t bytes = 0; };  // eligible: 1 GPU, 2 CPU coefficients
struct HostChunk {
  unsigned char* slots = nullptr;  // pinned, kChunk * kHostSlot
  SSHuffImage* desc = nullptr;     // pinned, kChunk
  ImgMeta meta[kChunk];
  int done = 0;
};
}  // namespace huffpipe

using namespace huffpipe;
static HostChunk g_host[2];
static unsigned char* g_dev_raw[2] = {nullptr, nullptr};
static unsigned char* g_dev_coef[2] = {nullptr, nullptr};
static SSHuffImage* g_dev_desc[2] = {nullptr, nullptr};
static SSHuffWork g_work{};

// Called before READY: all allocations plus one launch of every kernel on an empty image.
void huff_setup(Engine& engine) {
  for (int b = 0; b < 2; ++b) {
    cuda_check(cudaHostAlloc((void**)&g_host[b].slots, kChunk * kHostSlot, 0), "huff host slots");
    cuda_check(cudaHostAlloc((void**)&g_host[b].desc, kChunk * sizeof(SSHuffImage), 0), "huff host desc");
    cuda_check(cudaMalloc((void**)&g_dev_raw[b], size_t(kChunk) * SS_RAW_STRIDE), "huff dev raw");
    cuda_check(cudaMalloc((void**)&g_dev_coef[b], size_t(kChunk) * SS_RAW_STRIDE), "huff dev coef");
    cuda_check(cudaMalloc((void**)&g_dev_desc[b], kChunk * sizeof(SSHuffImage)), "huff dev desc");
    std::memset(g_host[b].slots, 0, kChunk * kHostSlot);
    std::memset(g_host[b].desc, 0, kChunk * sizeof(SSHuffImage));
  }
  ss_huff_alloc(&g_work, int(kChunk * (kHostSlot * 8 / SS_HUFF_SEG_BITS + 1)));
  SSHuffImage& d = g_host[0].desc[0];
  d.width = 16; d.height = 16; d.nseg = 1; d.seg0 = 0; d.nbits = 0;
  cudaStream_t st = engine.stream();
  cuda_check(cudaMemcpyAsync(g_dev_desc[0], g_host[0].desc, sizeof(SSHuffImage), cudaMemcpyHostToDevice, st), "warm desc");
  for (int r = 0; r < 2; ++r)
    ss_huff_launch(g_dev_desc[0], g_dev_raw[0], SS_RAW_STRIDE, 1, 1, reinterpret_cast<short*>(g_dev_coef[0]),
                   SS_RAW_STRIDE / 2, &g_work, 40, st);
  cuda_check(cudaStreamSynchronize(st), "huff warm-up");
  std::memset(&d, 0, sizeof(d));
}

size_t run_huff(const std::vector<Image>& images, Writer& writer, Engine& engine) {
  using namespace huffpipe;
  const size_t n = images.size();
  if (n == 0) return 0;
  const size_t nchunks = (n + kChunk - 1) / kChunk;
  HostChunk* host = g_host;
  unsigned char** dev_raw = g_dev_raw;
  unsigned char** dev_coef = g_dev_coef;
  SSHuffImage** dev_desc = g_dev_desc;
  SSHuffWork& work = g_work;
  for (int b = 0; b < 2; ++b) host[b].done = 0;
  std::mutex mu; std::condition_variable cv;
  size_t released = 0;  // chunks whose host buffer may be refilled: chunk c needs released >= c - 1
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  auto prepare = [&]() {
    tjhandle tj = tjInitDecompress();
    try {
      while (true) {
        size_t idx = next.fetch_add(1);
        if (idx >= n) break;
        size_t c = idx / kChunk; int pos = int(idx % kChunk); HostChunk& h = host[c % 2];
        {
          std::unique_lock<std::mutex> lock(mu);
          cv.wait(lock, [&] { return error || c < 2 || released >= c - 1; });
          if (error) break;
        }
        auto bytes = read_bytes(images[idx].path);
        unsigned char* slot = h.slots + size_t(pos) * kHostSlot;
        SSHuffImage& d = h.desc[pos];
        ImgMeta m;
        int rc = bytes.empty() ? -1 : ss_huff_prepare(bytes.data(), bytes.size(), &d, slot, kHostSlot);
        static const double cpu_frac = std::getenv("SS_CPU_FRAC") ? std::atof(std::getenv("SS_CPU_FRAC")) : 0.0;
        bool on_cpu = cpu_frac > 0 && size_t(double(idx + 1) * cpu_frac) != size_t(double(idx) * cpu_frac);
        int cw = 0, ch = 0;
        if (rc == 0 && d.width == SS_COEF_EDGE && d.height == SS_COEF_EDGE && on_cpu && kHostSlot >= SS_COEF_BYTES &&
            ss_decode_coef(bytes.data(), bytes.size(), reinterpret_cast<short*>(slot), kHostSlot, &cw, &ch) == 0) {
          m.width = d.width; m.height = d.height; m.eligible = 2; m.bytes = SS_COEF_BYTES;
          std::memset(&d, 0, sizeof(d));
        } else if (rc == 0 && d.width == SS_COEF_EDGE && d.height == SS_COEF_EDGE) {
          m.width = d.width; m.height = d.height; m.eligible = 1; m.bytes = ss_huff_entropy_bytes(&d);
        } else {
          // CPU fallback: full RGB decode, then the worker's resize to CHW at the network size
          std::memset(&d, 0, sizeof(d));
          int w = 0, hh = 0, sub = 0, cs = 0;
          std::vector<unsigned char> rgb;
          if (!bytes.empty() && tjDecompressHeader3(tj, bytes.data(), bytes.size(), &w, &hh, &sub, &cs) == 0) {
            rgb.resize(size_t(w) * hh * 3);
            if (tjDecompress2(tj, bytes.data(), bytes.size(), rgb.data(), w, 0, hh, TJPF_RGB, 0) != 0) rgb.clear();
          }
          if (rgb.empty()) {
            int ch = 0;
            unsigned char* px = stbi_load_from_memory(bytes.data(), int(bytes.size()), &w, &hh, &ch, 3);
            if (!px) throw std::runtime_error("cannot decode image: " + images[idx].path);
            rgb.assign(px, px + size_t(w) * hh * 3); stbi_image_free(px);
          }
          resize_chw(rgb.data(), w, hh, slot);
          m.width = w; m.height = hh; m.eligible = 0; m.bytes = kPixels;
        }
        std::lock_guard<std::mutex> lock(mu);
        h.meta[pos] = m; ++h.done; cv.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu); if (!error) error = std::current_exception(); cv.notify_all();
    }
    if (tj) tjDestroy(tj);
  };
  std::vector<std::thread> threads;
  for (int i = 0; i < kWorkers; ++i) threads.emplace_back(prepare);
  struct Joiner { std::vector<std::thread>& t; std::mutex& mu; std::condition_variable& cv; std::exception_ptr& e;
    ~Joiner() { { std::lock_guard<std::mutex> l(mu); if (!e) e = std::make_exception_ptr(std::runtime_error("stopped")); cv.notify_all(); }
                for (auto& x : t) if (x.joinable()) x.join(); } };
  cudaStream_t st = engine.stream();
  static cudaStream_t hs = nullptr;  // Huffman stream: decodes chunk c + 1 while chunk c is inferred
  static cudaEvent_t buf_free[2], decoded[2];
  if (!hs) {
    cuda_check(cudaStreamCreateWithFlags(&hs, cudaStreamNonBlocking), "huff stream");
    for (int b = 0; b < 2; ++b) {
      cuda_check(cudaEventCreateWithFlags(&buf_free[b], cudaEventDisableTiming), "huff event");
      cuda_check(cudaEventCreateWithFlags(&decoded[b], cudaEventDisableTiming), "huff event");
    }
  }
  size_t processed = 0, batch_index = 0;
  int pending_slot = -1;
  ImgMeta meta[2][kChunk];
  int count_of[2] = {0, 0};
  // Wait for chunk c on the CPU side, copy it and launch its decode on hs (after the inference that
  // last used its device buffers), verify convergence, and release its host buffer.
  auto decode_chunk = [&](size_t c) {
    int b = int(c % 2); HostChunk& h = host[b];
    int m = int(std::min<size_t>(kChunk, n - c * kChunk));
    {
      std::unique_lock<std::mutex> lock(mu);
      cv.wait(lock, [&] { return error || h.done >= m; });
      if (error) std::rethrow_exception(error);
    }
    if (c == 0) ss_mark("chunk0_prepared");
    int total = 0;
    for (int i = 0; i < m; ++i) { h.desc[i].seg0 = total; total += h.meta[i].eligible == 1 ? h.desc[i].nseg : 0; }
    if (c >= 2) cuda_check(cudaStreamWaitEvent(hs, buf_free[b], 0), "wait buffer");
    for (int i = 0; i < m; ++i)
      if (h.meta[i].eligible != 2)
        cuda_check(cudaMemcpyAsync(dev_raw[b] + size_t(i) * SS_RAW_STRIDE, h.slots + size_t(i) * kHostSlot, h.meta[i].bytes,
                                   cudaMemcpyHostToDevice, hs), "huff copy");
    cuda_check(cudaMemcpyAsync(dev_desc[b], h.desc, m * sizeof(SSHuffImage), cudaMemcpyHostToDevice, hs), "desc copy");
    ss_huff_launch(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                   SS_RAW_STRIDE / 2, &work, 40, hs);
    // CPU-decoded coefficients go straight into the payload buffer, after the decoder cleared it
    for (int i = 0; i < m; ++i)
      if (h.meta[i].eligible == 2)
        cuda_check(cudaMemcpyAsync(dev_coef[b] + size_t(i) * SS_RAW_STRIDE, h.slots + size_t(i) * kHostSlot, SS_COEF_BYTES,
                                   cudaMemcpyHostToDevice, hs), "cpu coef copy");
    cuda_check(cudaStreamSynchronize(hs), "huff decode");
    if (*work.flag_host) {  // not converged within 40 passes: run again with more passes
      ss_huff_launch(dev_desc[b], dev_raw[b], SS_RAW_STRIDE, m, total, reinterpret_cast<short*>(dev_coef[b]),
                     SS_RAW_STRIDE / 2, &work, 256, hs);
      cuda_check(cudaStreamSynchronize(hs), "huff decode retry");
      if (*work.flag_host) throw std::runtime_error("GPU Huffman decoding did not converge");
    }
    cuda_check(cudaEventRecord(decoded[b], hs), "record decoded");
    std::copy(h.meta, h.meta + m, meta[b]); count_of[b] = m;
    std::lock_guard<std::mutex> lock(mu); released = c + 1; h.done = 0; cv.notify_all();
  };
  {
    Joiner joiner{threads, mu, cv, error};
    decode_chunk(0);
    for (size_t c = 0; c < nchunks; ++c) {
      int b = int(c % 2), m = count_of[b];
      cuda_check(cudaStreamWaitEvent(st, decoded[b], 0), "wait decoded");
      for (int k = 0; k * kBatch < m; ++k) {
        int count = std::min(kBatch, m - k * kBatch);
        int slot = int(batch_index % 2);
        std::vector<int64_t> ids; ids.reserve(count);
        for (int j = 0; j < count; ++j) {
          const ImgMeta& im = meta[b][k * kBatch + j];
          engine.set_size(slot, j, im.width, im.height);
          DecodedInfo di{im.width, im.height, im.eligible ? SS_COEF_EDGE : kSize, im.eligible ? SS_COEF_EDGE : kSize,
                         im.eligible ? 2 : 1};
          engine.set_resize_info(slot, j, di);
          ids.push_back(images[c * kChunk + k * kBatch + j].id);
        }
        engine.stage_device(slot, ids, dev_raw[b] + size_t(k) * kBatch * SS_RAW_STRIDE,
                            dev_coef[b] + size_t(k) * kBatch * SS_RAW_STRIDE);
        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
        engine.launch(slot);
        pending_slot = slot; processed += count; ++batch_index;
        // after the first batch of this chunk is queued, decode the next chunk concurrently
        if (k == 0 && c + 1 < nchunks) decode_chunk(c + 1);
      }
      cuda_check(cudaEventRecord(buf_free[b], st), "record buffer free");
    }
    if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
    { std::lock_guard<std::mutex> l(mu); if (!error) error = std::make_exception_ptr(std::runtime_error("done")); cv.notify_all(); }
  }
  return processed;
}
'''
s = open(p).read()
s = sub(s, "int run() {", RUN_HUFF + "\nint run() {")
s = sub(s, "  Engine engine(\"runtime/model_lean.engine\");", "  Engine engine(\"runtime/model_lean.engine\");\n"
        "  static const bool gpu_huff = std::getenv(\"SS_GPU_HUFF\") && std::string(std::getenv(\"SS_GPU_HUFF\")) == \"1\";\n"
        "  if (gpu_huff) huff_setup(engine);")
s = sub(s, "  writer.start(output); pool.start(images, engine.input_buffer());", r'''  if (gpu_huff) {
    writer.start(output);
    size_t done = run_huff(images, writer, engine);
    ss_mark("last_batch_collected");
    int64_t dets = writer.finish();
    ss_mark("writer_finished");
    engine.synchronize();
    if (done != images.size() || dets < 0 || dets > int64_t(images.size()) * kQueries)
      throw std::runtime_error("incomplete processing");
    if (const char* fe = std::getenv("SS_FAST_EXIT"); fe && std::string(fe) == "1") {
      std::fflush(stderr); std::fflush(stdout); _exit(0);
    }
    pool.stop();
    engine.cleanup();
    return 0;
  }
  writer.start(output); pool.start(images, engine.input_buffer());''')
open(p, "w").write(s)
print("huff pipeline patched")
