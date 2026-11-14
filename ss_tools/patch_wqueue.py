"""Writer queue sized to the decoder group (run inside runtime/ after patch_split).

Writer::submit blocked once 8 batches were queued. With split inference a whole decoder group (SS_SPLIT_G batches)
is handed to the writer at once, so with SS_SPLIT_G >= 8 the main thread could wait for the writer while the GPU
ran out of queued work. The limit is now SS_WRITER_QUEUE (default 2 * SS_SPLIT_G, at least 8). Same output."""
p = "supership_cuda_variable.cpp"; s = open(p).read()
old = "cv_.wait(lock, [&] { return queue_.size() < 8 || error_; });"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, "cv_.wait(lock, [&] { return queue_.size() < size_t(SS_WRITER_QUEUE) || error_; });")
s = s.replace("#include <unistd.h>\n", """#include <unistd.h>
#ifndef SS_WRITER_QUEUE
#ifdef SS_SPLIT_G
#define SS_WRITER_QUEUE (2 * SS_SPLIT_G > 8 ? 2 * SS_SPLIT_G : 8)
#else
#define SS_WRITER_QUEUE 8
#endif
#endif
""", 1)
open(p, "w").write(s)
print("writer queue sized to the decoder group")
