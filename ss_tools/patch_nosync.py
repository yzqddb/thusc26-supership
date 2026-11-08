"""Make durable-storage syncing of the output optional (run inside runtime/ after patch_writer).

The timing rule ends when the output file has been fully written and closed; it does not require
the data to be flushed to the disk. By default the writer now only writes and closes the file (the
page cache serves the content to any reader immediately). SS_FSYNC=1 restores the previous
fallocate + sync_file_range + fsync behaviour.
"""


def sub(s, old, new, count=1):
    assert old in s, old[:100]
    return s.replace(old, new, count)


p = "supership_cuda_variable.cpp"
s = open(p).read()

s = sub(s, """      if (expected_ > 0) {""", """      const char* sync_env = std::getenv("SS_FSYNC");
      const bool durable = sync_env && std::string(sync_env) == "1";
      if (durable && expected_ > 0) {""")
s = sub(s, """          if (bytes_since_writeback >= (1u << 20)) {""", """          if (durable && bytes_since_writeback >= (1u << 20)) {""")
s = sub(s, """      if (std::fputc(']', file) == EOF || std::fflush(file) != 0 || fsync(fileno(file)) != 0)""",
        """      if (std::fputc(']', file) == EOF || std::fflush(file) != 0 || (durable && fsync(fileno(file)) != 0))""")
open(p, "w").write(s)
print("nosync patched")
