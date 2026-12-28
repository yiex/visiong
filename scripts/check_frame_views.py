# SPDX-License-Identifier: LGPL-3.0-or-later
"""ARM tests for storage aliasing, NumPy strides, format changes and GIL release."""
import gc
import signal

import numpy as np
import visiong as vg

from bench_camera_isp import cma_used, rga_count


def address(array):
    return array.__array_interface__["data"][0]


def readonly(a):
    assert not a.flags.writeable
    try:
        a.setflags(write=True)
    except ValueError:
        return
    raise AssertionError("view could be made writable")


def cpu():
    w, h = 66, 50
    src = np.arange(w*h*3, dtype=np.uint8).reshape(h*3//2, w*2)[:, ::-2]
    assert not src.flags.c_contiguous
    for token in ("nv12", "nv21"):
        frame = vg.ImageBuffer.from_bytes(src, w, h, token)
        assert frame.data == src.tobytes()
        y, uv = frame.yuv_planes()
        assert tuple(y.shape) == (h, w) and tuple(uv.shape) == (h//2, w//2, 2)
        assert y.tobytes() == src[:h].tobytes()
        assert uv.tobytes() == src[h:].tobytes()
        readonly(y)
        readonly(uv)
        assert address(y) == address(frame.luma_view())
        assert y.tobytes() + uv.tobytes() == frame.data == frame.copy().data
        del frame
        gc.collect()
        assert y.tobytes() + uv.tobytes() == src.tobytes()
    raw = src[:h].copy()
    img = vg.ImageBuffer.from_numpy_zero_copy(raw)
    mem = memoryview(img)
    assert mem.readonly and mem.tobytes() == raw.tobytes()
    lum = img.luma_view()
    assert address(lum) == address(raw)
    raw[0, 0] = 192
    assert lum[0, 0] == 192
    del raw, img
    gc.collect()
    assert mem.tobytes() == lum.tobytes() and lum[0, 0] == 192
    for args in [(b"x", 1073741824, 4, "gray8"), (b"", 0, 2, "gray8"),
                 (b"1234", 2, 2, "nv12"), (b"123456", 1, 4, "nv12")]:
        try:
            vg.ImageBuffer.from_bytes(*args)
            raise AssertionError("Invalid layout accepted")
        except (ValueError, RuntimeError, OverflowError):
            pass
    print("PASS CPU planes, negative strides, read-only memoryview, source retention and dimensions")


def capture():
    c = vg.Camera(640, 480)
    try:
        c.skip(24)
        a = c.snapshot()
        assert a.is_valid()
        before = rga_count()
        y, uv = a.yuv_planes()
        yy = a.luma_view()
        readonly(y)
        readonly(uv)
        assert address(y) == address(yy)
        assert address(uv) == address(y) + 640*480
        assert y.strides == (640, 1) and uv.strides == (640, 2, 1)
        expected = a.data
        assert y.tobytes() + uv.tobytes() == expected
        assert rga_count() == before
        a.binarize(pre_blur_kernel_size=3)
        assert a.data == expected and rga_count() == before, "preprocessing changed the input"
        assert a.to_grayscale().data == y.tobytes()
        cached = a.numpy_view()
        readonly(cached)
        color_before = cached.tobytes()
        assert cached.shape == (480, 640, 3)
        a.draw_rectangle(10, 10, 20, 20, (240, 60, 20), 2)
        assert a.format == "YUV420SP" and a.data != expected
        assert a.numpy_view().tobytes() != color_before
        expected = a.data
        assert y.tobytes() + uv.tobytes() == expected
        patch = vg.ImageBuffer.from_bytes(bytes([240, 60, 20, 255]) * 16 * 16, 16, 16, "rgba8888")
        a.blend(patch, 10, 10)
        assert a.format == "BGR888"
        mem = memoryview(a)
        assert mem.readonly and mem.tobytes() == a.data
        for _ in range(12):
            assert c.snapshot().is_valid()
        del a
        gc.collect()
        assert y.tobytes() + uv.tobytes() == expected
        assert cached.tobytes() == color_before
        assert mem.tobytes() != color_before
        assert not c.capture_info()["pressure_copies"]
    finally:
        c.release()
    assert y.tobytes() + uv.tobytes() == expected
    assert cached.tobytes() == color_before
    print("PASS DMA Y, UV, cached BGR and memoryview survive draw, reuse and close")


if __name__ == "__main__":
    signal.alarm(35)
    cpu()
    capture()
    gc.collect()
    print("PASS view release, CMA KiB", cma_used())
    signal.alarm(0)
