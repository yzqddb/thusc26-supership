"""Patch the C++ candidate worker in the current directory (runtime/):
* NVRTC build of the original resize kernel (no nvcc needed on this server),
* CPU warm-up before READY,
* optional fast exit after the output is complete, fsynced and closed (SS_FAST_EXIT=1).
"""
cu = open("ss_resize_variable.cu").read()
kernel = cu[cu.index("__global__"):cu.index('extern "C" cudaError_t ss_launch_resize_indirect')]
hdr = open("ss_resize_variable.h").read()
structs = hdr[hdr.index("struct SSResizeAxis"):hdr.index('extern "C"')]

src = (
    '// NVRTC build of the original resize kernel (same source, compiled at init).\n'
    '#include "ss_resize_variable.h"\n#include <cuda.h>\n#include <nvrtc.h>\n#include <stdexcept>\n'
    '#include <string>\n#include <vector>\n\n'
    'static const char* kSource = R"KSRC(\n'
    'typedef unsigned char uint8_t; typedef int int32_t; typedef short int16_t;\n'
    'typedef unsigned long long size_t;\n'
    'constexpr int SS_SIZE = SS_MODEL_SIZE; constexpr int SS_BATCH = SS_MODEL_BATCH;\n'
    'constexpr int SS_RAW_STRIDE = 3 * 1024 * 1024;\n'
    + structs + 'extern "C" ' + kernel + ')KSRC";\n\n'
    r'''static CUfunction g_fn = nullptr;

static void ensure_kernel() {
  if (g_fn) return;
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, kSource, "ss_resize.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS)
    throw std::runtime_error("nvrtcCreateProgram");
  std::string d1 = "-DSS_MODEL_SIZE=" + std::to_string(SS_MODEL_SIZE);
  std::string d2 = "-DSS_MODEL_BATCH=" + std::to_string(SS_MODEL_BATCH);
  const char* opts[] = {"--gpu-architecture=sm_89", "--std=c++14", d1.c_str(), d2.c_str()};
  if (nvrtcCompileProgram(prog, 4, opts) != NVRTC_SUCCESS) {
    size_t n; nvrtcGetProgramLogSize(prog, &n); std::string log(n, 0); nvrtcGetProgramLog(prog, &log[0]);
    throw std::runtime_error("nvrtc: " + log);
  }
  size_t n; nvrtcGetCUBINSize(prog, &n); std::vector<char> cubin(n); nvrtcGetCUBIN(prog, cubin.data());
  nvrtcDestroyProgram(&prog);
  CUmodule mod;
  if (cuModuleLoadData(&mod, cubin.data()) != CUDA_SUCCESS) throw std::runtime_error("cuModuleLoadData");
  if (cuModuleGetFunction(&g_fn, mod, "ss_resize_kernel") != CUDA_SUCCESS)
    throw std::runtime_error("cuModuleGetFunction");
}

extern "C" cudaError_t ss_launch_resize_indirect(const uint8_t* const* inputs, uint8_t* output,
                                                  const SSResizeInfo* info, cudaStream_t stream) {
  ensure_kernel();
  constexpr int threads = 256, total = SS_BATCH * SS_SIZE * SS_SIZE;
  void* args[] = {(void*)&inputs, (void*)&output, (void*)&info};
  CUresult r = cuLaunchKernel(g_fn, (total + threads - 1) / threads, 1, 1, threads, 1, 1, 0,
                              (CUstream)stream, args, nullptr);
  return r == CUDA_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
}
''')
open("ss_resize_nvrtc.cpp", "w").write(src)

p = "supership_cuda_variable.cpp"
s = open(p).read()
old = '  std::printf("THU_RS_READY\\n"); std::fflush(stdout);'
new = r'''  {
    // CPU warm-up (untimed, no evaluation data): keep every core busy briefly so the VM's vCPUs
    // are awake and at full speed when the request arrives.
    double warm = 0.6;
    if (const char* v = std::getenv("SS_SPIN_WARM")) warm = std::strtod(v, nullptr);
    unsigned n = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> spin;
    auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(warm));
    if (const char* g = std::getenv("SS_GPU_WARM"); g && std::string(g) == "1") ss_gpu_warm(warm);
    for (unsigned i = 0; i < n; ++i) spin.emplace_back([until] { while (Clock::now() < until) {} });
    for (auto& t : spin) t.join();
    if (const char* g = std::getenv("SS_GPU_WARM"); g && std::string(g) == "1") cudaDeviceSynchronize();
  }
  std::printf("THU_RS_READY\n"); std::fflush(stdout);'''
assert old in s, "READY line not found"
s = s.replace(old, new, 1)
old = "  engine.cleanup();\n  double seconds"
new = r'''  if (const char* fe = std::getenv("SS_FAST_EXIT"); fe && std::string(fe) == "1") {
    // Output is complete, fsynced and closed: leave without tearing objects down one by one.
    std::fflush(stderr); std::fflush(stdout);
    _exit(0);
  }
  engine.cleanup();
  double seconds'''
assert old in s, "cleanup line not found"
s = s.replace(old, new, 1)
if "#include <unistd.h>" not in s:
    s = "#include <unistd.h>\n" + s
s = s.replace("namespace {", 'extern "C" void ss_gpu_warm(double seconds);\nnamespace {', 1)
# Timeline marks (CLOCK_MONOTONIC, comparable with Python's time.monotonic) when SS_MARKS=1.
s = s.replace("namespace {", r"""namespace {
static void ss_mark(const char* name) {
  static const bool on = std::getenv("SS_MARKS") && std::string(std::getenv("SS_MARKS")) == "1";
  if (!on) return;
  timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  std::fprintf(stderr, "MARK %s %.6f\n", name, ts.tv_sec + ts.tv_nsec * 1e-9); std::fflush(stderr);
}""", 1)
for old, name in (("  Json request = Json::parse(line);", "request"),
                  ("  if (pending_slot != -1) writer.submit(engine.collect(pending_slot));\n  pool.stop();", "last_batch_collected"),
                  ("  int64_t detections = writer.finish();", "writer_finished")):
    assert old in s, old
    s = s.replace(old, old + '\n  ss_mark("%s");' % name, 1)
s = s.replace("  auto started = Clock::now();", '  ss_mark("meta_parsed");\n  auto started = Clock::now();', 1)
old_b = "    engine.prepare(slot, group, ids);"
assert old_b in s
s = s.replace(old_b, '    { char nm[32]; std::snprintf(nm, sizeof nm, "batch%03zu_ready", batch_index); ss_mark(nm); }\n' + old_b, 1)
open(p, "w").write(s)
print("patched")
