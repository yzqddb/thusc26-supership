"""Create supership/benchmark_submission_close.py (+ benchmark_reference_close.sh) from the official
timing script, changing only the end point of the clock to the last close of the output file."""
import shutil

src, dst = "supership/benchmark_submission.py", "supership/benchmark_submission_close.py"
s = open(src).read()

doc_old = '"""Measure end-to-end inference after an untimed initialization stage."""'
doc_new = '''"""Measure end-to-end inference after an untimed initialization stage.

Variant of benchmark_submission.py following the clarified SuperShip timing rule: the clock stops
when the output file is closed for the last time (observed with inotify IN_CLOSE_WRITE). The worker
must still exit with code 0, and the output must not be reopened or modified after that close.
"""'''
assert doc_old in s
s = s.replace(doc_old, doc_new, 1)
s = s.replace("import time\n", "import time\nimport ctypes\nimport struct\n", 1)

watcher = '''

IN_MODIFY, IN_CLOSE_WRITE, IN_OPEN = 0x2, 0x8, 0x20
_libc = ctypes.CDLL("libc.so.6", use_errno=True)


class CloseWatcher:
    """Record (monotonic_ns, mask) inotify events for one output file."""

    def __init__(self, path):
        self.name = os.path.basename(path).encode()
        self.fd = _libc.inotify_init1(os.O_NONBLOCK)
        if self.fd < 0 or _libc.inotify_add_watch(
                self.fd, os.path.dirname(path).encode(), IN_CLOSE_WRITE | IN_MODIFY | IN_OPEN) < 0:
            raise OSError(ctypes.get_errno(), "inotify")
        self.events = []
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        buf = b""
        with selectors.DefaultSelector() as sel:
            sel.register(self.fd, selectors.EVENT_READ)
            while not self.stopped.is_set():
                if not sel.select(0.002):
                    continue
                now = time.monotonic_ns()
                try:
                    buf += os.read(self.fd, 65536)
                except BlockingIOError:
                    continue
                while len(buf) >= 16:
                    _, mask, _, length = struct.unpack_from("iIII", buf)
                    name = buf[16:16 + length].rstrip(b"\\0")
                    buf = buf[16 + length:]
                    if name == self.name:
                        self.events.append((now, mask))

    def stop(self):
        time.sleep(0.05)  # drain trailing events
        self.stopped.set()
        self.thread.join()
        os.close(self.fd)

    def last_close_ns(self):
        closes = [t for t, m in self.events if m & IN_CLOSE_WRITE]
        if not closes:
            raise RuntimeError("output file was never closed after writing")
        last = closes[-1]
        if any(t > last and m & (IN_OPEN | IN_MODIFY) for t, m in self.events):
            raise RuntimeError("output file reopened or modified after its last close")
        return last
'''
anchor = "\n\ndef output_path_for_run("
assert anchor in s
s = s.replace(anchor, watcher + anchor, 1)

old = "    process = subprocess.Popen(\n        args.command,"
assert old in s
s = s.replace(old, "    watcher = CloseWatcher(os.path.abspath(output_file))\n" + old, 1)

old = '''        group_end_ns = wait_for_group(process.pid, deadline)
        end_ns = group_end_ns if group_end_ns is not None else exit_result["end_ns"]
        elapsed_seconds = (end_ns - start_ns) / 1_000_000_000'''
new = '''        wait_for_group(process.pid, deadline)
        watcher.stop()
        end_ns = watcher.last_close_ns()  # clarified rule: last close of the output file
        elapsed_seconds = (end_ns - start_ns) / 1_000_000_000'''
assert old in s
s = s.replace(old, new, 1)
open(dst, "w").write(s)

b = open("benchmark_reference.sh").read()
assert "supership/benchmark_submission.py" in b
open("benchmark_reference_close.sh", "w").write(b.replace("supership/benchmark_submission.py",
                                                           "supership/benchmark_submission_close.py"))
shutil.copymode("benchmark_reference.sh", "benchmark_reference_close.sh")
print("written", dst, "and benchmark_reference_close.sh")
