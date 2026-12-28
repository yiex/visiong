# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run on RV1106 with a YOLO 640x640 RGB model and a fixed 640x640 test image."""
import gc
import mmap
import os
import signal
import sys
import time
import zlib

import numpy as np
import visiong as vg


def bench(name, fn):
    n = int(os.environ.get("VG_IO_N", "24"))
    samples = []
    out = fn()
    for _ in range(n):
        t = time.monotonic_ns()
        out = fn()
        samples.append((time.monotonic_ns() - t) // 1000)
    print("BENCH", name, "median_us", sorted(samples)[n // 2])
    return out


def check():
    model = vg.LowLevelNPU(sys.argv[1])
    data = vg.ImageBuffer.load(sys.argv[2]).data
    info = model.input_tensor(0)
    assert info.size_bytes == info.size_with_stride_bytes == len(data) == 640 * 640 * 3
    with mmap.mmap(model.input_dma_fd(0), len(data), flags=mmap.MAP_SHARED, prot=mmap.PROT_READ) as view:
        bench("write_bytes", lambda: model.set_input_bytes(0, data))
        assert memoryview(view) == data
        model.set_input_bytes(0, b"hello", False)
        assert view[:5] == b"hello" and view[5:] == data[5:]
        model.set_input_bytes(0, b"hello")
        assert view[:5] == b"hello" and view[5:] == bytes(len(data) - 5)
        try:
            model.set_input_bytes(0, data + b"!")
            raise AssertionError("overlong input accepted")
        except ValueError:
            pass
        # The models used here have signed 8-bit input. Check clipping and
        # round-to-nearest without automatic affine quantization.
        if info.type == "INT8":
            floats = np.array([-300, -127.7, -1, 0, 1, 15.9, 157], dtype=np.float32)
            model.set_input_array(0, floats, False)
            assert view[:7] == bytes([128, 128, 255, 0, 1, 16, 127])
            assert view[7:128] == bytes(121)
            if "--strict" in sys.argv:
                try:
                    model.set_input_array(0, np.zeros(len(data) + 1, dtype=np.float32))
                except ValueError:
                    pass
                else:
                    raise AssertionError("overlong float input accepted")
        src = np.frombuffer(data, np.uint8)
        bench("write_array", lambda: model.set_input_array(0, src))
        assert memoryview(view) == data
        model.run()
        idx = max(range(model.num_outputs()), key=lambda i: model.output_tensor(i).size_bytes)
        raw = bench("read_bytes", lambda: model.output_bytes(idx, False, False))
        as_u8 = bench("read_array", lambda: model.output_array(idx, False, False))
        as_f32 = bench("read_float", lambda: model.output_float(idx, True, False))
        assert as_u8.tobytes() == raw
        assert model.output_array(idx, True, False).tobytes() == as_f32.tobytes()
        assert list(as_f32.shape) == list(model.output_shape(idx))
        assert model.output_bytes(idx, True)[:len(raw)] == raw
        assert model.output_float(idx, False, False).dtype == np.float32
        ref = zlib.crc32(as_f32)
        print("TEST", len(raw), "raw", hex(zlib.crc32(raw)), "float", hex(ref))
        if "--strict" in sys.argv:
            image = vg.ImageBuffer.load(sys.argv[2])
            model.set_input_image(0, image, keep_aspect=False)
            assert memoryview(view) == data
            model.set_input_image(0, image, keep_aspect=True)
            assert memoryview(view) == data
        model.set_input_bytes(0, bytes(len(data)))
        model.run()
        assert raw != model.output_bytes(idx)
    del model
    gc.collect()
    assert as_u8.tobytes() == raw
    assert zlib.crc32(as_f32) == ref
    print("PASS retained byte and array results survive another run and model release")


if __name__ == "__main__":
    signal.alarm(90)
    check()
    signal.alarm(0)
