"""Apply an opt-in GPU entropy path to a copy of the existing w3 worker."""
from pathlib import Path

p = Path("supership_cuda_variable.cpp")
s = p.read_text()


def replace(old, new):
    global s
    assert s.count(old) == 1, (old[:100], s.count(old))
    s = s.replace(old, new, 1)


replace('#include "ss_coef.h"', '#include "ss_coef.h"\n#include "gpu_huff.h"')
replace("struct Slot {", "struct Slot {\n  HuffImage huff{};\n  bool gpu_huff = false;")
replace("struct DecodedInfo { int width, height, decoded_width, decoded_height, already_chw; };",
        "struct DecodedInfo { int width, height, decoded_width, decoded_height, already_chw; const HuffImage* huff; };")
replace("return {slot.width, slot.height, slot.decoded_width, slot.decoded_height, slot.already_chw};",
        "return {slot.width, slot.height, slot.decoded_width, slot.decoded_height, slot.already_chw, slot.gpu_huff ? &slot.huff : nullptr};")
replace("        bool decoded_to_slot = false, coef_slot = false;",
        "        bool decoded_to_slot = false, coef_slot = false;\n        slot.gpu_huff = false;")
replace("""            int cw = 0, ch = 0;
            if (ss_decode_coef""", """            static const bool use_huff = !(std::getenv("SS_GPU_HUFF") && std::string(std::getenv("SS_GPU_HUFF")) == "0");
            if (use_huff && huff_prepare(bytes.data(), bytes.size(), slot.pixels, SS_RAW_STRIDE, &slot.huff) == 0) {
              decoded_width = width; decoded_height = height;
              decoded_to_slot = true; coef_slot = true; slot.gpu_huff = true;
            }
            int cw = 0, ch = 0;
            if (!coef_slot && ss_decode_coef""")
replace("    ss_coef_init(&coef_tables_);", """    ss_coef_init(&coef_tables_);
    for (int slot = 0; slot < kPipelineSlots; ++slot) {
      cuda_check(cudaMalloc(&huff_entropy_[slot], kBatch * size_t(SS_RAW_STRIDE)), "allocate entropy input");
      cuda_check(cudaMalloc(&huff_device_[slot], kBatch * sizeof(HuffImage)), "allocate entropy metadata");
      cuda_check(cudaMallocHost(&huff_host_[slot], kBatch * sizeof(HuffImage)), "allocate entropy host metadata");
      cuda_check(cudaMallocHost(&huff_status_[slot], kBatch * sizeof(int)), "allocate entropy status");
      std::memset(huff_host_[slot], 0, kBatch*sizeof(HuffImage));
      cuda_check(huff_alloc(&huff_scratch_[slot], kBatch, kBatch*kMaxHuffSegments), "allocate entropy scratch");
    }""")
replace("    size_t required = decoded.already_chw == 2 ? size_t(SS_COEF_BYTES) : decoded.already_chw ? kPixels :",
        "    huff_host_[slot][index] = decoded.huff ? *decoded.huff : HuffImage{};\n"
        "    size_t required = decoded.huff ? size_t(decoded.huff->bytes+8) : decoded.already_chw == 2 ? size_t(SS_COEF_BYTES) : decoded.already_chw ? kPixels :")
replace("      std::memcpy(image(group, i), image(group, count - 1), copy_width_[slot]);",
        "      huff_host_[slot][i] = huff_host_[slot][count-1];\n"
        "      std::memcpy(image(group, i), image(group, count - 1), copy_width_[slot]);")
replace('    cuda_check(cudaEventSynchronize(copy_ready_[slot]), "wait for input copy");',
        '    cuda_check(cudaEventSynchronize(copy_ready_[slot]), "wait for input copy");\n'
        '    if (huff_used_[slot]) for (int i=0;i<kBatch;++i) if (huff_status_[slot][i]<0) throw std::runtime_error("GPU JPEG entropy decode failed");')
replace("""      cuda_check(cudaEventDestroy(copy_ready_[slot]), "destroy copy event");""", """      cuda_check(cudaEventDestroy(copy_ready_[slot]), "destroy copy event");
      huff_free(&huff_scratch_[slot]);
      cuda_check(cudaFree(huff_entropy_[slot]), "free entropy input");
      cuda_check(cudaFree(huff_device_[slot]), "free entropy metadata");
      cuda_check(cudaFreeHost(huff_host_[slot]), "free entropy host metadata");
      cuda_check(cudaFreeHost(huff_status_[slot]), "free entropy host status");""")
replace("""    cuda_check(cudaMemcpy2DAsync(dev_raw_[slot], SS_RAW_STRIDE, image(group, 0), SS_RAW_STRIDE,
                                width, kBatch, cudaMemcpyHostToDevice, copy_stream_), "copy images");""", """    huff_used_[slot] = false;
    for (int i=0;i<kBatch;++i) if (huff_host_[slot][i].bytes) huff_used_[slot] = true;
    if (!huff_used_[slot]) {
      cuda_check(cudaMemcpy2DAsync(dev_raw_[slot], SS_RAW_STRIDE, image(group, 0), SS_RAW_STRIDE,
                                  width, kBatch, cudaMemcpyHostToDevice, copy_stream_), "copy images");
      return;
    }
    for (int i=0;i<kBatch;++i) {
      auto& im = huff_host_[slot][i];
      if (!im.bytes) continue;
      im.offset = size_t(i)*SS_RAW_STRIDE;
      im.segment0 = i*kMaxHuffSegments; im.segments = (im.bytes*8+kHuffBits-1)/kHuffBits;
      if (im.segments>kMaxHuffSegments) throw std::runtime_error("entropy scratch capacity exceeded");
      cuda_check(cudaMemcpyAsync(huff_entropy_[slot]+im.offset, image(group,i), im.bytes+8,
                                 cudaMemcpyHostToDevice, copy_stream_), "copy JPEG entropy");
    }
    cuda_check(cudaMemcpyAsync(huff_device_[slot], huff_host_[slot], kBatch*sizeof(HuffImage),
                               cudaMemcpyHostToDevice, copy_stream_), "copy JPEG metadata");
    cuda_check(huff_decode(huff_entropy_[slot], huff_device_[slot], kBatch, kHuffBits,
                          static_cast<int16_t*>(dev_raw_[slot]), SS_RAW_STRIDE/2,
                          &huff_scratch_[slot], copy_stream_), "GPU JPEG entropy decode");
    cuda_check(cudaMemcpyAsync(huff_status_[slot], huff_scratch_[slot].passes, kBatch*sizeof(int),
                               cudaMemcpyDeviceToHost, copy_stream_), "copy JPEG decode status");
    // huff_decode clears the output batch. Restore unsupported images afterwards.
    for (int i=0;i<kBatch;++i) if (!huff_host_[slot][i].bytes) {
      const auto& info = static_cast<SSResizeInfo*>(resize_info_[slot])[i];
      size_t bytes = info.already_chw==2 ? size_t(SS_COEF_BYTES) : info.already_chw ? kPixels :
                     size_t(info.width)*info.height*3;
      cuda_check(cudaMemcpyAsync(static_cast<uint8_t*>(dev_raw_[slot])+size_t(i)*SS_RAW_STRIDE,
                                 image(group,i), bytes, cudaMemcpyHostToDevice, copy_stream_), "copy fallback pixels");
    }""")
replace("  SSCoefTables coef_tables_{};", """  SSCoefTables coef_tables_{};
  static constexpr int kHuffBits = 8192;
  static constexpr int kMaxHuffSegments = (SS_RAW_STRIDE*8+kHuffBits-1)/kHuffBits;
  std::array<uint8_t*,kPipelineSlots> huff_entropy_{};
  std::array<HuffImage*,kPipelineSlots> huff_host_{}, huff_device_{};
  std::array<int*,kPipelineSlots> huff_status_{};
  std::array<HuffScratch,kPipelineSlots> huff_scratch_{};
  std::array<bool,kPipelineSlots> huff_used_{};""")
p.write_text(s)
print("GPU Huffman worker candidate patched")
