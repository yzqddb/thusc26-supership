"""GPU decode + resize (DALI) feeding a TensorRT engine without host copies.

The CPU decode pool in :mod:`supership.fast_pipeline` saturates the CPU: JPEG
decode plus the resize to 640x640 costs ~1.2 ms per image on eight workers and
the host to device copy of the uint8 batch competes with them for the same
cores.  DALI does decode (nvJPEG) and resize on the GPU, and the resulting
device buffer is handed to ONNX Runtime through ``io_binding`` as a raw CUDA
pointer, so nothing but the few hundred detection numbers ever crosses the
PCIe bus.
"""

import queue
import threading

import numpy as np


def available():
    try:
        import nvidia.dali  # noqa: F401
    except Exception:
        return False
    return True


class DaliStream:
    """Decode + resize a stream of JPEG files on the GPU.

    ``batched`` yields ``(cuda_ptr, image_ids, sizes)`` where ``cuda_ptr`` is
    the address of a ``(batch, 3, 640, 640)`` uint8 buffer holding the same
    ``v2.Resize([640, 640])`` geometry the CPU path produces (plain stretch,
    bilinear).
    """

    def __init__(self, batch_size=16, prefetch=2, num_threads=4, device_id=0):
        from nvidia.dali import fn, pipeline_def, types

        self.batch_size = batch_size
        self.prefetch = max(2, prefetch)
        self.num_threads = num_threads
        self.device_id = device_id
        self.failed = None
        self._types = types

        @pipeline_def(
            batch_size=batch_size,
            num_threads=num_threads,
            device_id=device_id,
            prefetch_queue_depth=self.prefetch,
        )
        def factory():
            encoded = fn.external_source(name="encoded", dtype=types.UINT8, ndim=1, batch=True)
            images = fn.decoders.image(encoded, device="mixed", output_type=types.RGB)
            images = fn.resize(images, device="gpu", resize_x=640, resize_y=640)
            return fn.transpose(images, device="gpu", perm=[2, 0, 1])

        self._factory = factory
        self.pipeline = factory()

    @staticmethod
    def _jpeg_blob(size=1024):
        """A synthetic JPEG used to warm the decoder up during init."""
        import torch
        import torchvision

        tensor = torch.randint(0, 255, (3, size, size), dtype=torch.uint8)
        return np.frombuffer(torchvision.io.encode_jpeg(tensor, quality=90).numpy(), dtype=np.uint8)

    def warmup(self, batches=4):
        """Pay DALI's first-call cost (nvJPEG init, pools) while init is untimed.

        A throwaway pipeline does the paying: draining a pipeline exactly is not
        possible (the external source peeks ahead), so the leftovers are simply
        dropped together with the pipeline object.
        """
        pipeline = self._factory()
        blob = self._jpeg_blob()
        payload = [blob] * self.batch_size
        for _ in range(self.prefetch + batches):
            pipeline.feed_input("encoded", payload)
        for _ in range(batches):
            pipeline.run()
        del pipeline

    @staticmethod
    def _read(paths):
        payload = []
        for path in paths:
            with open(path, "rb") as handle:
                payload.append(np.frombuffer(handle.read(), dtype=np.uint8))
        return payload

    def _feed_ahead(self, pipeline, chunks, index):
        """Keep DALI's input queue fed without blocking the consumer."""
        nxt = index + self.prefetch
        if nxt < len(chunks):
            pipeline.feed_input("encoded", self._read(chunks[nxt]))

    def batched(self, paths, sizes):
        """Yield ``(cuda_ptr, offset, sizes_subarray)`` for every full batch."""
        batch = self.batch_size
        count = len(paths) // batch
        chunks = [paths[i * batch : (i + 1) * batch] for i in range(count)]
        if not chunks:
            return
        size_array = np.asarray(sizes, dtype=np.int64)
        pipeline = self.pipeline

        # DALI peeks ahead by roughly ``prefetch`` batches, so they have to be
        # queued before the first output can be produced.
        for chunk in chunks[: self.prefetch]:
            pipeline.feed_input("encoded", self._read(chunk))

        def feed(rest, filler):
            try:
                for chunk in rest:
                    pipeline.feed_input("encoded", self._read(chunk))
                sentinel = self._read(filler)
                for _ in range(self.prefetch + 1):
                    pipeline.feed_input("encoded", sentinel)
            except BaseException as exc:  # surfaced by the consumer
                self.failed = exc

        feeder = threading.Thread(target=feed, args=(chunks[self.prefetch :], chunks[0]), daemon=True)
        feeder.start()
        try:
            for index, chunk in enumerate(chunks):
                out = pipeline.run()[0].as_tensor()
                pointer = out.__cuda_array_interface__["data"][0]
                offset = index * batch
                yield pointer, offset, size_array[offset : offset + batch]
        finally:
            feeder.join()
            if self.failed is not None:
                raise self.failed

    def overlapped(self, paths, sizes, slots=3):
        """Like :meth:`batched`, but decoding of batch i+1 runs while the caller
        (TensorRT) works on batch i.

        DALI's output buffers are recycled by the next ``run()``, so each batch
        is copied device-to-device into a private slot (about 0.04 ms) and the
        pipeline is rescheduled before yielding.
        """
        import torch

        batch = self.batch_size
        count = len(paths) // batch
        chunks = [paths[i * batch : (i + 1) * batch] for i in range(count)]
        if not chunks:
            return
        size_array = np.asarray(sizes, dtype=np.int64)
        pipeline = self.pipeline
        buffers = [
            torch.empty(batch * 3 * 640 * 640, dtype=torch.uint8, device="cuda")
            for _ in range(max(2, slots))
        ]

        for chunk in chunks[: self.prefetch]:
            pipeline.feed_input("encoded", self._read(chunk))
        pipeline.schedule_run()
        try:
            for index in range(count):
                self._feed_ahead(pipeline, chunks, index)
                out = torch.as_tensor(pipeline.share_outputs()[0].as_tensor())
                slot = index % len(buffers)
                buffers[slot].copy_(out.reshape(-1))
                torch.cuda.current_stream().synchronize()
                pipeline.release_outputs()
                if index + 1 < count:
                    pipeline.schedule_run()
                yield buffers[slot].data_ptr(), index * batch, size_array[index * batch : (index + 1) * batch]
        finally:
            try:
                pipeline.release_outputs()
            except BaseException:
                pass

    def close(self):
        # Dropping the pipeline frees its CUDA buffers; nothing else to unwind.
        self.pipeline = None
