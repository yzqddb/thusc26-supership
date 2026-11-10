"""Split inference (SPLIT_G=G build, -DSS_SPLIT_G=G), run inside runtime/ after all other patches.

The detector runs as two TensorRT engines:
  A (runtime/model_lean.engine, batch 8): images -> encoder maps + selected query vectors / anchors
  B (runtime/model_b.engine, batch 8*G; runtime/model_b8.engine, batch 8): decoder layers, heads, postprocessing
The decoder is a long chain of tiny kernels whose time hardly depends on the batch size, so it runs once
for every G batches of A. A's outputs are written straight into B's input buffers at the batch's position
(one captured CUDA graph per position), B's results are fetched per group and handed to the writer as the
same per-batch records as before. A final group of one batch uses the batch-8 decoder engine; other
incomplete groups run the big one with the unused positions ignored. Same computation per image.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:120]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()

# ---- engines and contexts
s = sub(s, """    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("cannot create TensorRT context");
""", """    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("cannot create TensorRT context");
#ifdef SS_SPLIT_G
    {
      auto pos = path.rfind("model_lean.engine");
      if (pos == std::string::npos) throw std::runtime_error("unexpected engine path");
      auto blob_b = read_bytes(path.substr(0, pos) + "model_b.engine");
      engine_b_.reset(runtime_->deserializeCudaEngine(blob_b.data(), blob_b.size()));
      auto blob_b8 = read_bytes(path.substr(0, pos) + "model_b8.engine");
      engine_b8_.reset(runtime_->deserializeCudaEngine(blob_b8.data(), blob_b8.size()));
      if (!engine_b_ || !engine_b8_) throw std::runtime_error("cannot deserialize decoder engine");
      context_b_.reset(engine_b_->createExecutionContext());
      context_b8_.reset(engine_b8_->createExecutionContext());
      if (!context_b_ || !context_b8_) throw std::runtime_error("cannot create decoder context");
    }
#endif
""")

old_bind = """    add_tensor("sizes", {kBatch, 2}, nvinfer1::DataType::kINT64, &sizes_active_, &dev_sizes_, kBatch * 2 * sizeof(int64_t));
    add_tensor("labels", {kBatch, kQueries}, nvinfer1::DataType::kINT64, &labels_, &dev_labels_, kBatch * kQueries * sizeof(int64_t));
    add_tensor("boxes", {kBatch, kQueries, 4}, nvinfer1::DataType::kFLOAT, &boxes_, &dev_boxes_, kBatch * kQueries * 4 * sizeof(float));
    add_tensor("scores", {kBatch, kQueries}, nvinfer1::DataType::kFLOAT, &scores_, &dev_scores_, kBatch * kQueries * sizeof(float));
"""
s = sub(s, old_bind, "#ifdef SS_SPLIT_G\n    split_bind();\n#else\n" + old_bind + "#endif\n")

# ---- captured graphs: A per (input slot, position), B, B8; group output buffers
s = sub(s, """    if (!context_->setTensorAddress("images", dev_images_)) throw std::runtime_error("cannot rebind input");
""", """#ifdef SS_SPLIT_G
    for (int k = 0; k < kPipelineSlots; ++k)
      for (int j = 0; j < SS_SPLIT_G; ++j) {
        if (!context_->setTensorAddress("images", input_buf_[k])) throw std::runtime_error("cannot bind input buffer");
        for (auto& f : feat_)
          if (!context_->setTensorAddress(f.name.c_str(), static_cast<char*>(f.buf) + size_t(j) * f.bytes))
            throw std::runtime_error("cannot bind feature tensor");
        if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT warm-up failed");
        cuda_check(cudaStreamSynchronize(stream_), "trt warm-up");
        cudaGraph_t g = nullptr;
        cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "begin trt capture");
        if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
        cuda_check(cudaStreamEndCapture(stream_, &g), "end trt capture");
        cuda_check(cudaGraphInstantiateWithFlags(&trt_exec_a_[k][j], g, 0), "instantiate trt graph");
        cuda_check(cudaGraphLaunch(trt_exec_a_[k][j], stream_), "trt graph warm-up");
        cuda_check(cudaStreamSynchronize(stream_), "trt graph warm-up sync");
      }
    for (auto& f : feat_)
      if (!context_->setTensorAddress(f.name.c_str(), f.buf)) throw std::runtime_error("cannot rebind feature tensor");
    for (int v = 0; v < 2; ++v) {
      nvinfer1::IExecutionContext* c = v ? context_b8_.get() : context_b_.get();
      if (!c->enqueueV3(stream_)) throw std::runtime_error("decoder warm-up failed");
      cuda_check(cudaStreamSynchronize(stream_), "decoder warm-up");
      cudaGraph_t g = nullptr;
      cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "begin decoder capture");
      if (!c->enqueueV3(stream_)) throw std::runtime_error("decoder enqueue failed");
      cuda_check(cudaStreamEndCapture(stream_, &g), "end decoder capture");
      cuda_check(cudaGraphInstantiateWithFlags(&trt_exec_b_[v], g, 0), "instantiate decoder graph");
      cuda_check(cudaGraphLaunch(trt_exec_b_[v], stream_), "decoder graph warm-up");
      cuda_check(cudaStreamSynchronize(stream_), "decoder graph warm-up sync");
    }
    for (int h = 0; h < 2; ++h) {
      cuda_check(cudaHostAlloc(&out_labels_g_[h], size_t(kSplitBatch) * kQueries * sizeof(int64_t), 0), "pinned group labels");
      cuda_check(cudaHostAlloc(&out_boxes_g_[h], size_t(kSplitBatch) * kQueries * 4 * sizeof(float), 0), "pinned group boxes");
      cuda_check(cudaHostAlloc(&out_scores_g_[h], size_t(kSplitBatch) * kQueries * sizeof(float), 0), "pinned group scores");
      std::memset(out_labels_g_[h], 0, size_t(kSplitBatch) * kQueries * sizeof(int64_t));
      std::memset(out_boxes_g_[h], 0, size_t(kSplitBatch) * kQueries * 4 * sizeof(float));
      std::memset(out_scores_g_[h], 0, size_t(kSplitBatch) * kQueries * sizeof(float));
      cuda_check(cudaEventCreateWithFlags(&g_done_[h], cudaEventDisableTiming), "group event");
    }
    for (int k = 0; k < kPipelineSlots; ++k) cuda_check(cudaEventCreateWithFlags(&a_done_[k], cudaEventDisableTiming), "encoder event");
#endif
    if (!context_->setTensorAddress("images", dev_images_)) throw std::runtime_error("cannot rebind input");
""")

# ---- launch: A graph at the batch's position, B when the group is complete
old_tail = """    cuda_check(cudaEventRecord(prep_done_[slot], ps), "record prep done");
    cuda_check(cudaMemcpyAsync(dev_sizes_, sizes_[slot], kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "copy sizes");
    cuda_check(cudaStreamWaitEvent(stream_, prep_done_[slot], 0), "wait for preprocessing");
    cuda_check(cudaGraphLaunch(trt_exec_[slot], stream_), "trt graph launch");
    cuda_check(cudaEventRecord(input_free_[slot], stream_), "record input free");
    cuda_check(cudaMemcpyAsync(out_labels_[slot], dev_labels_, kBatch * kQueries * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "copy labels");
    cuda_check(cudaMemcpyAsync(out_boxes_[slot], dev_boxes_, kBatch * kQueries * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy boxes");
    cuda_check(cudaMemcpyAsync(out_scores_[slot], dev_scores_, kBatch * kQueries * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy scores");
    cuda_check(cudaEventRecord(done_[slot], stream_), "record batch done");
    in_flight_[slot] = true;
  }
"""
new_tail = """    cuda_check(cudaEventRecord(prep_done_[slot], ps), "record prep done");
#ifdef SS_SPLIT_G
    const int j = grp_fill_;
    cuda_check(cudaMemcpyAsync(static_cast<char*>(dev_sizes_) + size_t(j) * kBatch * 2 * sizeof(int64_t), sizes_[slot],
                               kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "copy sizes");
    cuda_check(cudaStreamWaitEvent(stream_, prep_done_[slot], 0), "wait for preprocessing");
    cuda_check(cudaGraphLaunch(trt_exec_a_[slot][j], stream_), "trt graph launch");
    cuda_check(cudaEventRecord(input_free_[slot], stream_), "record input free");
    cuda_check(cudaEventRecord(a_done_[slot], stream_), "record encoder done");
    grp_ids_.push_back(pending_ids_[slot]);
    ends_group_[slot] = false;
    if (++grp_fill_ == SS_SPLIT_G || last) {
      const int h = grp_host_; grp_host_ ^= 1;
      const size_t nimg = size_t(grp_fill_) * kBatch;
      cuda_check(cudaGraphLaunch(trt_exec_b_[grp_fill_ == 1 ? 1 : 0], stream_), "decoder graph launch");
      cuda_check(cudaMemcpyAsync(out_labels_g_[h], dev_labels_, nimg * kQueries * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "copy labels");
      cuda_check(cudaMemcpyAsync(out_boxes_g_[h], dev_boxes_, nimg * kQueries * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy boxes");
      cuda_check(cudaMemcpyAsync(out_scores_g_[h], dev_scores_, nimg * kQueries * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy scores");
      cuda_check(cudaEventRecord(g_done_[h], stream_), "record group done");
      ends_group_[slot] = true; ends_host_[slot] = h;
      done_ids_[h] = std::move(grp_ids_); grp_ids_.clear(); grp_fill_ = 0;
    }
    in_flight_[slot] = true;
  }
  // Waits for the encoder part of this batch (so its host metadata may be reused) and, if the batch
  // completed a group, for the group's decoder; returns that group's results as per-batch records.
  std::vector<OutputBatch> collect_split(int slot) {
    if (slot < 0 || slot >= kPipelineSlots || !in_flight_[slot] || pending_ids_[slot].empty())
      throw std::runtime_error("no matching pending inference");
    cuda_check(cudaEventSynchronize(a_done_[slot]), "batch synchronize");
    in_flight_[slot] = false; pending_ids_[slot].clear();
    std::vector<OutputBatch> outs;
    if (!ends_group_[slot]) return outs;
    const int h = ends_host_[slot];
    cuda_check(cudaEventSynchronize(g_done_[h]), "group synchronize");
    for (size_t j = 0; j < done_ids_[h].size(); ++j) {
      OutputBatch out; out.ids = std::move(done_ids_[h][j]);
      const size_t count = out.ids.size(), base = j * kBatch * kQueries;
      auto* labels = static_cast<int64_t*>(out_labels_g_[h]) + base; out.labels.assign(labels, labels + count * kQueries);
      auto* boxes = static_cast<float*>(out_boxes_g_[h]) + base * 4; out.boxes.assign(boxes, boxes + count * kQueries * 4);
      auto* scores = static_cast<float*>(out_scores_g_[h]) + base; out.scores.assign(scores, scores + count * kQueries);
      outs.push_back(std::move(out));
    }
    done_ids_[h].clear(); ends_group_[slot] = false;
    return outs;
  }
#else
    (void)last;
""" + old_tail[len("""    cuda_check(cudaEventRecord(prep_done_[slot], ps), "record prep done");\n"""):] + "#endif\n"
s = sub(s, old_tail, new_tail)
s = sub(s, "  void launch_split(int slot) {", "  void launch_split(int slot, bool last = false) {")

# ---- binding helper and members
s = sub(s, """  void copy_images(int slot, int group, size_t width) {""", """#ifdef SS_SPLIT_G
  static constexpr int kSplitBatch = kBatch * SS_SPLIT_G;
  struct Feature { std::string name; void* buf; size_t bytes; };
  static size_t elem_size(nvinfer1::DataType t) {
    switch (t) {
      case nvinfer1::DataType::kFLOAT: case nvinfer1::DataType::kINT32: return 4;
      case nvinfer1::DataType::kHALF: return 2;
      case nvinfer1::DataType::kINT64: return 8;
      case nvinfer1::DataType::kUINT8: case nvinfer1::DataType::kINT8: case nvinfer1::DataType::kBOOL: return 1;
      default: throw std::runtime_error("unsupported tensor type");
    }
  }
  static size_t tensor_bytes(nvinfer1::ICudaEngine& e, const char* name) {
    auto d = e.getTensorShape(name);
    if (d.nbDims < 1) throw std::runtime_error(std::string("missing engine tensor: ") + name);
    size_t n = elem_size(e.getTensorDataType(name));
    for (int i = 0; i < d.nbDims; ++i) { if (d.d[i] <= 0) throw std::runtime_error("dynamic engine tensor"); n *= size_t(d.d[i]); }
    return n;
  }
  // Decoder engines: sizes / labels / boxes / scores at their batch size; every output of the encoder
  // engine is an input of both decoder engines under the same name (one buffer, kSplitBatch images).
  void split_bind() {
    auto expect = [](nvinfer1::ICudaEngine& e, const char* name, std::initializer_list<int> shape, nvinfer1::DataType dt) {
      auto dims = e.getTensorShape(name);
      if (dims.nbDims != int(shape.size()) || e.getTensorDataType(name) != dt) throw std::runtime_error(std::string("unexpected engine tensor: ") + name);
      int i = 0; for (int x : shape) if (dims.d[i++] != x) throw std::runtime_error("unexpected engine shape");
    };
    for (int v = 0; v < 2; ++v) {
      nvinfer1::ICudaEngine& e = v ? *engine_b8_ : *engine_b_; const int nb = v ? kBatch : kSplitBatch;
      expect(e, "sizes", {nb, 2}, nvinfer1::DataType::kINT64);
      expect(e, "labels", {nb, kQueries}, nvinfer1::DataType::kINT64);
      expect(e, "boxes", {nb, kQueries, 4}, nvinfer1::DataType::kFLOAT);
      expect(e, "scores", {nb, kQueries}, nvinfer1::DataType::kFLOAT);
    }
    const size_t nsz = size_t(kSplitBatch) * 2 * sizeof(int64_t), nl = size_t(kSplitBatch) * kQueries * sizeof(int64_t),
                 nbx = size_t(kSplitBatch) * kQueries * 4 * sizeof(float), nsc = size_t(kSplitBatch) * kQueries * sizeof(float);
    cuda_check(cudaHostAlloc(&sizes_active_, nsz, 0), "cudaHostAlloc"); cuda_check(cudaMalloc(&dev_sizes_, nsz), "cudaMalloc");
    cuda_check(cudaHostAlloc(&labels_, nl, 0), "cudaHostAlloc"); cuda_check(cudaMalloc(&dev_labels_, nl), "cudaMalloc");
    cuda_check(cudaHostAlloc(&boxes_, nbx, 0), "cudaHostAlloc"); cuda_check(cudaMalloc(&dev_boxes_, nbx), "cudaMalloc");
    cuda_check(cudaHostAlloc(&scores_, nsc, 0), "cudaHostAlloc"); cuda_check(cudaMalloc(&dev_scores_, nsc), "cudaMalloc");
    std::fill_n(static_cast<int64_t*>(sizes_active_), size_t(kSplitBatch) * 2, int64_t(kSize));
    cuda_check(cudaMemcpy(dev_sizes_, sizes_active_, nsz, cudaMemcpyHostToDevice), "init decoder sizes");
    int outputs = 0;
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
      const char* name = engine_->getIOTensorName(i);
      if (engine_->getTensorIOMode(name) != nvinfer1::TensorIOMode::kOUTPUT) continue;
      const size_t bytes = tensor_bytes(*engine_, name);
      if (engine_b_->getTensorIOMode(name) != nvinfer1::TensorIOMode::kINPUT || engine_b8_->getTensorIOMode(name) != nvinfer1::TensorIOMode::kINPUT ||
          engine_b_->getTensorDataType(name) != engine_->getTensorDataType(name) || engine_b8_->getTensorDataType(name) != engine_->getTensorDataType(name) ||
          tensor_bytes(*engine_b_, name) != bytes * SS_SPLIT_G || tensor_bytes(*engine_b8_, name) != bytes)
        throw std::runtime_error(std::string("encoder / decoder engines do not match: ") + name);
      void* buf = nullptr;
      cuda_check(cudaMalloc(&buf, bytes * SS_SPLIT_G), "allocate feature buffer");
      cuda_check(cudaMemset(buf, 0, bytes * SS_SPLIT_G), "clear feature buffer");
      feat_.push_back(Feature{name, buf, bytes});
      if (!context_->setTensorAddress(name, buf) || !context_b_->setTensorAddress(name, buf) || !context_b8_->setTensorAddress(name, buf))
        throw std::runtime_error("cannot bind feature tensor");
      ++outputs;
    }
    if (outputs == 0 || engine_->getNbIOTensors() != outputs + 1 || engine_b_->getNbIOTensors() != outputs + 4 ||
        engine_b8_->getNbIOTensors() != outputs + 4)
      throw std::runtime_error("unexpected split engine interface");
    for (nvinfer1::IExecutionContext* c : {context_b_.get(), context_b8_.get()})
      if (!c->setTensorAddress("sizes", dev_sizes_) || !c->setTensorAddress("labels", dev_labels_) ||
          !c->setTensorAddress("boxes", dev_boxes_) || !c->setTensorAddress("scores", dev_scores_))
        throw std::runtime_error("cannot bind decoder tensor");
  }
#endif
  void copy_images(int slot, int group, size_t width) {""")
s = sub(s, """  std::unique_ptr<nvinfer1::IExecutionContext> context_;
""", """  std::unique_ptr<nvinfer1::IExecutionContext> context_;
#ifdef SS_SPLIT_G
  std::unique_ptr<nvinfer1::ICudaEngine> engine_b_, engine_b8_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_b_, context_b8_;
  std::vector<Feature> feat_;
  std::array<std::array<cudaGraphExec_t, SS_SPLIT_G>, 2> trt_exec_a_{};
  std::array<cudaGraphExec_t, 2> trt_exec_b_{};
  std::array<void*, 2> out_labels_g_{}, out_boxes_g_{}, out_scores_g_{};
  std::array<cudaEvent_t, 2> g_done_{}, a_done_{};
  std::array<bool, 2> ends_group_{}; std::array<int, 2> ends_host_{};
  std::array<std::vector<std::vector<int64_t>>, 2> done_ids_;
  std::vector<std::vector<int64_t>> grp_ids_;
  int grp_fill_ = 0, grp_host_ = 0;
#endif
""")

# ---- request loop (GPU Huffman pipeline)
s = sub(s, "        if (split) engine.launch_split(slot); else engine.launch(slot);\n        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));",
        """#ifdef SS_SPLIT_G
        if (!split) throw std::runtime_error("split engines need the preprocessing stream");
        engine.launch_split(slot, processed + size_t(count) >= n);
        if (pending_slot != -1) for (auto& ob : engine.collect_split(pending_slot)) writer.submit(std::move(ob));
#else
        if (split) engine.launch_split(slot); else engine.launch(slot);
        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
#endif""")
s = sub(s, """    if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
    { std::lock_guard<std::mutex> l(mu); if (!error) error = std::make_exception_ptr(std::runtime_error("done")); cv.notify_all(); }""",
        """#ifdef SS_SPLIT_G
    if (pending_slot != -1) for (auto& ob : engine.collect_split(pending_slot)) writer.submit(std::move(ob));
#else
    if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
#endif
    { std::lock_guard<std::mutex> l(mu); if (!error) error = std::make_exception_ptr(std::runtime_error("done")); cv.notify_all(); }""")
s = sub(s, """  if (gpu_huff) huff_setup(engine);
""", """  if (gpu_huff) huff_setup(engine);
#ifdef SS_SPLIT_G
  if (!gpu_huff) throw std::runtime_error("split engines need SS_GPU_HUFF=1");
#endif
""")
open(p, "w").write(s)
print("split patched")
