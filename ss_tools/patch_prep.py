"""Overlap the preprocessing of batch k + 1 with the inference of batch k (run inside runtime/ after patch_async).

Before, every batch ran one CUDA graph on the inference stream: coefficient IDCT / upsampling /
colour / resize kernels, then TensorRT. Now (GPU Huffman path only) the preprocessing kernels of a
batch run on their own stream into one of two TensorRT input buffers, with per-slot metadata, and
the inference stream runs a TensorRT-only graph captured for that input buffer once the
preprocessing event has fired. The kernels and their inputs are unchanged, so results are identical.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()

# extra resources + TensorRT-only graphs, created after the original graph
s = sub(s, """    cuda_check(cudaGraphInstantiateWithFlags(&graph_exec_, graph_, 0), "instantiate graph");
  }""", """    cuda_check(cudaGraphInstantiateWithFlags(&graph_exec_, graph_, 0), "instantiate graph");
    // Split pipeline: two TensorRT input buffers, per-slot device metadata, a preprocessing stream.
    input_buf_[0] = dev_images_;
    cuda_check(cudaMalloc(&input_buf_[1], kBatch * kPixels), "second input buffer");
    cuda_check(cudaMemset(input_buf_[1], 0, kBatch * kPixels), "clear second input buffer");
    cuda_check(cudaStreamCreateWithFlags(&prep_stream_, cudaStreamNonBlocking), "preprocessing stream");
    for (int k = 0; k < kPipelineSlots; ++k) {
      cuda_check(cudaMalloc(&dev_resize_info_slot_[k], kBatch * sizeof(SSResizeInfo)), "per-slot resize metadata");
      cuda_check(cudaMemcpy(dev_resize_info_slot_[k], resize_info_active_, kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice), "init per-slot metadata");
      cuda_check(cudaEventCreateWithFlags(&prep_done_[k], cudaEventDisableTiming), "prep event");
      cuda_check(cudaEventCreateWithFlags(&input_free_[k], cudaEventDisableTiming), "input free event");
      cuda_check(cudaEventRecord(input_free_[k], stream_), "init input free");
    }
    for (int k = 0; k < kPipelineSlots; ++k) {
      if (!context_->setTensorAddress("images", input_buf_[k])) throw std::runtime_error("cannot bind input buffer");
      if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT warm-up failed");
      cuda_check(cudaStreamSynchronize(stream_), "trt warm-up");
      cudaGraph_t g = nullptr;
      cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "begin trt capture");
      if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
      cuda_check(cudaStreamEndCapture(stream_, &g), "end trt capture");
      cuda_check(cudaGraphInstantiateWithFlags(&trt_exec_[k], g, 0), "instantiate trt graph");
      cuda_check(cudaGraphLaunch(trt_exec_[k], stream_), "trt graph warm-up");
      cuda_check(cudaStreamSynchronize(stream_), "trt graph warm-up sync");
    }
    if (!context_->setTensorAddress("images", dev_images_)) throw std::runtime_error("cannot rebind input");
    // warm the preprocessing kernels on the new stream as well
    for (int k = 0; k < kPipelineSlots; ++k) {
      cuda_check(ss_launch_coef(static_cast<const uint8_t* const*>(dev_coef_table_), static_cast<uint8_t*>(input_buf_[k]),
                                static_cast<const SSResizeInfo*>(dev_resize_info_slot_[k]), &coef_tables_, prep_stream_), "prep warm-up");
      cuda_check(ss_launch_resize_indirect(static_cast<const uint8_t* const*>(dev_raw_table_), static_cast<uint8_t*>(input_buf_[k]),
                                           static_cast<const SSResizeInfo*>(dev_resize_info_slot_[k]), prep_stream_), "prep warm-up");
    }
    cuda_check(cudaStreamSynchronize(prep_stream_), "prep warm-up sync");
  }""")

# launch_split next to launch
s = sub(s, """  OutputBatch collect(int slot) {""", """  // GPU Huffman path: preprocessing on prep_stream_ into input_buf_[slot], then the TensorRT-only graph.
  void launch_split(int slot) {
    if (slot < 0 || slot >= kPipelineSlots || in_flight_[slot] || pending_ids_[slot].empty())
      throw std::runtime_error("invalid or overlapping inference");
    static_cast<SSResizeInfo*>(resize_info_[slot])[0].batch_large = need_large_[slot] ? 1 : 0;
    static_cast<SSResizeInfo*>(resize_info_[slot])[0].input_slot = slot;
    cudaStream_t ps = prep_stream_;
    cuda_check(cudaStreamWaitEvent(ps, copy_ready_[slot], 0), "prep waits for staged input");
    cuda_check(cudaStreamWaitEvent(ps, input_free_[slot], 0), "prep waits for free input buffer");
    cuda_check(cudaMemcpyAsync(dev_resize_info_slot_[slot], resize_info_[slot], kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, ps), "copy resize metadata");
    cuda_check(ss_launch_coef(static_cast<const uint8_t* const*>(dev_coef_table_), static_cast<uint8_t*>(input_buf_[slot]),
                              static_cast<const SSResizeInfo*>(dev_resize_info_slot_[slot]), &coef_tables_, ps), "coefficient preprocessing");
    cuda_check(ss_launch_resize_indirect(static_cast<const uint8_t* const*>(dev_raw_table_), static_cast<uint8_t*>(input_buf_[slot]),
                                         static_cast<const SSResizeInfo*>(dev_resize_info_slot_[slot]), ps), "resize images");
    cuda_check(cudaEventRecord(prep_done_[slot], ps), "record prep done");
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
  OutputBatch collect(int slot) {""")

s = sub(s, "  std::array<cudaEvent_t, 2> done_{};\n};", """  std::array<cudaEvent_t, 2> done_{};
  cudaStream_t prep_stream_ = nullptr;
  std::array<void*, 2> input_buf_{}, dev_resize_info_slot_{};
  std::array<cudaEvent_t, 2> prep_done_{}, input_free_{};
  std::array<cudaGraphExec_t, 2> trt_exec_{};
};""")

# GPU Huffman main loop uses the split launch (SS_PREP_SPLIT=0 keeps the single graph)
old = """        engine.launch(slot);
        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
        pending_slot = slot; processed += count; ++batch_index;"""
new = """        static const bool split = !std::getenv("SS_PREP_SPLIT") || std::string(std::getenv("SS_PREP_SPLIT")) != "0";
        if (split) engine.launch_split(slot); else engine.launch(slot);
        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
        pending_slot = slot; processed += count; ++batch_index;"""
s = sub(s, old, new)
open(p, "w").write(s)
print("prep split patched")
