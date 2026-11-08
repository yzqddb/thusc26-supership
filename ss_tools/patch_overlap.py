"""Keep the GPU fed: launch batch k before collecting batch k-1 (run inside runtime/ after patch_huff).

The captured graph now holds only the kernels (coefficient preprocessing, resize, TensorRT). The
per-batch metadata upload and the result download happen around the graph launch from per-slot
pinned buffers, and each slot has its own completion event, so two batches can be in flight.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()

# graph: kernels only
s = sub(s, """  void enqueue() {
    cuda_check(cudaMemcpyAsync(dev_resize_info_, resize_info_active_, kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, stream_), "copy resize metadata");
""", """  void enqueue() {
""")
s = sub(s, """    cuda_check(cudaMemcpyAsync(dev_sizes_, sizes_active_, kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "copy sizes");
    if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
    cuda_check(cudaMemcpyAsync(labels_, dev_labels_, kBatch * kQueries * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "copy labels");
    cuda_check(cudaMemcpyAsync(boxes_, dev_boxes_, kBatch * kQueries * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy boxes");
    cuda_check(cudaMemcpyAsync(scores_, dev_scores_, kBatch * kQueries * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy scores");
  }""", """    if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
  }""")

# initialise device metadata before the warm-up run (the graph no longer uploads it)
s = sub(s, """    ss_coef_init(&coef_tables_);""", """    ss_coef_init(&coef_tables_);
    cuda_check(cudaMemcpy(dev_resize_info_, resize_info_active_, kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice), "init resize metadata");
    cuda_check(cudaMemcpy(dev_sizes_, sizes_active_, kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice), "init sizes");
    for (int k = 0; k < kPipelineSlots; ++k) {
      cuda_check(cudaHostAlloc(&out_labels_[k], kBatch * kQueries * sizeof(int64_t), 0), "pinned labels");
      cuda_check(cudaHostAlloc(&out_boxes_[k], kBatch * kQueries * 4 * sizeof(float), 0), "pinned boxes");
      cuda_check(cudaHostAlloc(&out_scores_[k], kBatch * kQueries * sizeof(float), 0), "pinned scores");
      cuda_check(cudaEventCreateWithFlags(&done_[k], cudaEventDisableTiming), "batch event");
    }""")

# launch: per-slot metadata upload, graph, per-slot download, event
s = sub(s, """    if (slot < 0 || slot >= kPipelineSlots || active_slot_ != -1 || pending_ids_[slot].empty())
      throw std::runtime_error("invalid or overlapping inference");
    cuda_check(cudaStreamWaitEvent(stream_, copy_ready_[slot], 0), "wait for copied input");
    // The graph and TensorRT bindings stay fixed; only the resize kernel
    // selects one of two preallocated input buffers through device metadata.
    std::memcpy(sizes_active_, sizes_[slot], kBatch * 2 * sizeof(int64_t));
    std::memcpy(resize_info_active_, resize_info_[slot], kBatch * sizeof(SSResizeInfo));
    static_cast<SSResizeInfo*>(resize_info_active_)[0].batch_large = need_large_[slot] ? 1 : 0;
    static_cast<SSResizeInfo*>(resize_info_active_)[0].input_slot = slot;
    cuda_check(cudaGraphLaunch(graph_exec_, stream_), "graph launch");
    active_slot_ = slot;""", """    if (slot < 0 || slot >= kPipelineSlots || in_flight_[slot] || pending_ids_[slot].empty())
      throw std::runtime_error("invalid or overlapping inference");
    cuda_check(cudaStreamWaitEvent(stream_, copy_ready_[slot], 0), "wait for copied input");
    // The graph and TensorRT bindings stay fixed; the per-slot metadata is uploaded right before the
    // graph runs, and the results are downloaded into per-slot buffers, so batch k + 1 can be queued
    // while batch k is still running.
    static_cast<SSResizeInfo*>(resize_info_[slot])[0].batch_large = need_large_[slot] ? 1 : 0;
    static_cast<SSResizeInfo*>(resize_info_[slot])[0].input_slot = slot;
    cuda_check(cudaMemcpyAsync(dev_resize_info_, resize_info_[slot], kBatch * sizeof(SSResizeInfo), cudaMemcpyHostToDevice, stream_), "copy resize metadata");
    cuda_check(cudaMemcpyAsync(dev_sizes_, sizes_[slot], kBatch * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_), "copy sizes");
    cuda_check(cudaGraphLaunch(graph_exec_, stream_), "graph launch");
    cuda_check(cudaMemcpyAsync(out_labels_[slot], dev_labels_, kBatch * kQueries * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_), "copy labels");
    cuda_check(cudaMemcpyAsync(out_boxes_[slot], dev_boxes_, kBatch * kQueries * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy boxes");
    cuda_check(cudaMemcpyAsync(out_scores_[slot], dev_scores_, kBatch * kQueries * sizeof(float), cudaMemcpyDeviceToHost, stream_), "copy scores");
    cuda_check(cudaEventRecord(done_[slot], stream_), "record batch done");
    in_flight_[slot] = true;""")

s = sub(s, """    if (slot < 0 || slot >= kPipelineSlots || active_slot_ != slot || pending_ids_[slot].empty())
      throw std::runtime_error("no matching pending inference");
    cuda_check(cudaStreamSynchronize(stream_), "graph synchronize");
    active_slot_ = -1;
    int count = int(pending_ids_[slot].size());
    OutputBatch out; out.ids.swap(pending_ids_[slot]);
    auto* labels = static_cast<int64_t*>(labels_); out.labels.assign(labels, labels + size_t(count) * kQueries);
    auto* boxes = static_cast<float*>(boxes_); out.boxes.assign(boxes, boxes + size_t(count) * kQueries * 4);
    auto* scores = static_cast<float*>(scores_); out.scores.assign(scores, scores + size_t(count) * kQueries);""",
        """    if (slot < 0 || slot >= kPipelineSlots || !in_flight_[slot] || pending_ids_[slot].empty())
      throw std::runtime_error("no matching pending inference");
    cuda_check(cudaEventSynchronize(done_[slot]), "batch synchronize");
    in_flight_[slot] = false;
    int count = int(pending_ids_[slot].size());
    OutputBatch out; out.ids.swap(pending_ids_[slot]);
    auto* labels = static_cast<int64_t*>(out_labels_[slot]); out.labels.assign(labels, labels + size_t(count) * kQueries);
    auto* boxes = static_cast<float*>(out_boxes_[slot]); out.boxes.assign(boxes, boxes + size_t(count) * kQueries * 4);
    auto* scores = static_cast<float*>(out_scores_[slot]); out.scores.assign(scores, scores + size_t(count) * kQueries);""")

# slot guards in prepare / stage_device
s = s.replace("group < 0 || group >= kGroups || active_slot_ == slot || !pending_ids_[slot].empty())",
              "group < 0 || group >= kGroups || in_flight_[slot] || !pending_ids_[slot].empty())")
s = s.replace("    if (slot < 0 || slot >= kPipelineSlots || active_slot_ == slot || !pending_ids_[slot].empty())\n      throw std::runtime_error(\"invalid or already active pipeline slot\");\n    int count = int(ids.size());",
              "    if (slot < 0 || slot >= kPipelineSlots || in_flight_[slot] || !pending_ids_[slot].empty())\n      throw std::runtime_error(\"invalid or already active pipeline slot\");\n    int count = int(ids.size());")
s = sub(s, "  int active_slot_ = -1;", """  int active_slot_ = -1;
  std::array<bool, 2> in_flight_{};
  std::array<void*, 2> out_labels_{}, out_boxes_{}, out_scores_{};
  std::array<cudaEvent_t, 2> done_{};""")

# main loops: launch the new batch first, then collect the previous one
old_cpu = """    if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
    engine.launch(slot);
    pending_slot = slot;
    processed += count;"""
new_cpu = """    engine.launch(slot);
    if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
    pending_slot = slot;
    processed += count;"""
s = sub(s, old_cpu, new_cpu)
old_huff = """        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
        engine.launch(slot);
        pending_slot = slot; processed += count; ++batch_index;"""
new_huff = """        engine.launch(slot);
        if (pending_slot != -1) writer.submit(engine.collect(pending_slot));
        pending_slot = slot; processed += count; ++batch_index;"""
s = sub(s, old_huff, new_huff)
open(p, "w").write(s)
print("overlap patched")
