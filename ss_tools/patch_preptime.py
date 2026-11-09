"""Diagnostics only (PREPTIME=1 builds): per-image read / prepare times of the first 16 images,
relative to the request, printed to stderr after the output is written."""
def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)
p = "supership_cuda_variable.cpp"
s = open(p).read()
s = sub(s, "static void ss_mark(const char* name) {", """static double ss_now() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
static double g_req_t = 0; static double g_pt[16][4];
static void ss_mark(const char* name) {""")
s = sub(s, """  ss_mark("request");
""", """  ss_mark("request"); g_req_t = ss_now();
""")
head = "        h.src[pos] = h.slots + size_t(pos) * kHostSlot;\n"
for rd in ("read_bytes(images[idx].path)", "read_view(images[idx].path, wid)"):
    line = head + "        auto bytes = " + rd + ";"
    if line in s:
        s = s.replace(line, head + "        double t0 = ss_now();\n        auto bytes = " + rd + ";\n        double t1 = ss_now();", 1)
        break
else:
    raise AssertionError("read line")
s = sub(s, """        std::lock_guard<std::mutex> lock(mu);
        h.meta[pos] = m; ++h.done; cv.notify_all();""", """        if (idx < 16) { g_pt[idx][0] = t0 - g_req_t; g_pt[idx][1] = t1 - t0; g_pt[idx][2] = ss_now() - t1; g_pt[idx][3] = double(bytes.size()); }
        std::lock_guard<std::mutex> lock(mu);
        h.meta[pos] = m; ++h.done; cv.notify_all();""")
s = sub(s, """    ss_mark("writer_finished");
""", """    ss_mark("writer_finished");
    for (int i = 0; i < 16; ++i) std::fprintf(stderr, "PREP %2d start %.3f read %.3f prep %.3f bytes %.0f\\n", i, g_pt[i][0] * 1e3, g_pt[i][1] * 1e3, g_pt[i][2] * 1e3, g_pt[i][3]);
""")
open(p, "w").write(s)
print("preptime patched")
