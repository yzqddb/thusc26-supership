"""Add the Huffman-only coefficient path to the C++ worker (run inside the worker's runtime/ dir).

CPU decode threads entropy-decode 1024x1024 4:2:0 baseline JPEGs into DCT coefficients only;
the GPU (ss_coef.cu, captured in the same CUDA graph) does the exact ISLOW IDCT, fancy upsampling,
color conversion and PIL BILINEAR resize. Other images keep the original path. SS_COEF=0 disables.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:80]
    return s.replace(old, new, count)


h = open("ss_resize_variable.h").read()
h = sub(h, "constexpr int SS_RAW_STRIDE = 3 * 1024 * 1024;", "constexpr int SS_RAW_STRIDE = 3 * 1024 * 1024 + 4096;")
open("ss_resize_variable.h", "w").write(h)

cu = open("ss_resize_variable.cu").read()
cu = sub(cu, "  if (image.already_chw) {", "  if (image.already_chw == 2) return;  // handled by ss_coef.cu\n  if (image.already_chw) {")
open("ss_resize_variable.cu", "w").write(cu)

p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, '#include "ss_resize_variable.h"', '#include "ss_resize_variable.h"\n#include "ss_coef.h"')
s = sub(s, "        bool decoded_to_slot = false;", "        bool decoded_to_slot = false, coef_slot = false;")
s = sub(s, "          tjscalingfactor factor{1, 1};", r'''          static const bool use_coef = !(std::getenv("SS_COEF") && std::string(std::getenv("SS_COEF")) == "0");
          if (use_coef && width == SS_COEF_EDGE && height == SS_COEF_EDGE && subsample == TJSAMP_420) {
            int cw = 0, ch = 0;
            if (ss_decode_coef(bytes.data(), bytes.size(), reinterpret_cast<short*>(slot.pixels),
                               SS_RAW_STRIDE, &cw, &ch) == 0) {
              decoded_width = decoded_height = SS_COEF_EDGE; decoded_to_slot = true; coef_slot = true;
            }
          }
          if (!coef_slot) {
          tjscalingfactor factor{1, 1};''')
s = sub(s, """                              decoded_height, TJPF_RGB, 0) != 0) rgb.clear();
          }
        }""", """                              decoded_height, TJPF_RGB, 0) != 0) rgb.clear();
          }
          }
        }""")
s = sub(s, "        int already_chw = decoded_width > 1024 || decoded_height > 1024;",
        "        int already_chw = coef_slot ? 2 : (decoded_width > 1024 || decoded_height > 1024);")
s = sub(s, "        if (already_chw) resize_chw(rgb.data(), decoded_width, decoded_height, slot.pixels);",
        "        if (already_chw == 1) resize_chw(rgb.data(), decoded_width, decoded_height, slot.pixels);")
s = sub(s, "    size_t required = decoded.already_chw ? kPixels :",
        "    size_t required = decoded.already_chw == 2 ? size_t(SS_COEF_BYTES) : decoded.already_chw ? kPixels :")
s = sub(s, "    cuda_check(cudaMemsetAsync(dev_raw_[0], 0, kBatch * size_t(SS_RAW_STRIDE), stream_), \"initialize synthetic input\");",
        "    ss_coef_init(&coef_tables_);\n    cuda_check(cudaMemsetAsync(dev_raw_[0], 0, kBatch * size_t(SS_RAW_STRIDE), stream_), \"initialize synthetic input\");")
s = sub(s, "    cuda_check(ss_launch_resize_indirect(",
        "    cuda_check(ss_launch_coef(static_cast<const uint8_t* const*>(dev_raw_table_), static_cast<uint8_t*>(dev_images_),\n"
        "                              static_cast<const SSResizeInfo*>(dev_resize_info_), &coef_tables_, stream_), \"coefficient preprocessing\");\n"
        "    cuda_check(ss_launch_resize_indirect(")
s = sub(s, "  cudaGraphExec_t graph_exec_ = nullptr;", "  cudaGraphExec_t graph_exec_ = nullptr;\n  SSCoefTables coef_tables_{};")
open(p, "w").write(s)
print("coef patched")
