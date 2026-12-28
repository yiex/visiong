# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate MPP and the DisplayUSB framing code with a board-local socket.
Pass a fixed, non-private JPEG. No live camera image is saved or sent.
"""
import gc
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import zlib

import visiong as vg
from bench_camera_isp import cma_used, rga_count


def exact(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    offset = 0
    while offset < n:
        got = sock.recv_into(view[offset:])
        if got == 0:
            raise EOFError("truncated display frame")
        offset += got
    return data


def dimensions(packet):
    p = 2
    while p + 9 <= len(packet):
        if packet[p] != 255:
            break
        if packet[p+1] in (192, 193, 194):
            h, w = struct.unpack_from(">HH", packet, p+5)
            return w, h
        p += 2 + struct.unpack_from(">H", packet, p+2)[0]
    raise ValueError("cannot find JPEG SOF")


def receive(sock):
    size, w, h = struct.unpack("<III", exact(sock, 12))
    assert 4 <= size <= 4194304
    frame = exact(sock, size)
    assert frame[:2] == b"\xff\xd8" and frame[-2:] == b"\xff\xd9"
    assert (w, h) == dimensions(frame), (w, h, dimensions(frame))
    return frame


def bench(img, key):
    count = int(os.environ.get("VG_MPP_N", "30"))
    first_cma = cma_used()
    tx, rx = socket.socketpair()
    rx.settimeout(5)
    os.environ["VGP_FD"] = str(tx.fileno())
    display = vg.DisplayUSB(85)
    frames = []
    done = []
    errors = []

    def drain():
        try:
            for i in range(count + 1):
                frame = receive(rx)
                if i == 0:
                    frames.append(frame)
                else:
                    assert frame == frames[0], ("encoding changed for fixed input", key, i,
                                                hex(zlib.crc32(frame)), hex(zlib.crc32(frames[0])))
            done.append(True)
        except BaseException as exc:
            errors.append(exc)
            print("ERR receiver", repr(exc))
            rx.close()

    worker = threading.Thread(target=drain)
    worker.start()
    try:
        assert display.display(img), key
        before_irq = rga_count()
        before_fd = len(os.listdir("/proc/self/fd"))
        cpu = time.thread_time_ns()
        started = time.monotonic_ns()
        for _ in range(count):
            assert display.show(img), key
        wall = (time.monotonic_ns() - started) // count // 1000
        cpu = (time.thread_time_ns() - cpu) // count // 1000
        worker.join(6)
        if errors:
            raise errors[0]
        assert done
        assert len(os.listdir("/proc/self/fd")) <= before_fd + 1
        stats = display.stats() if hasattr(display, "stats") else {}
        if stats:
            assert stats["sent"] == count + 1 and stats["errors"] == 0
            assert stats["dma_inputs"] + stats["staged_inputs"] == count + 1
            if key in {"cpu", "gray"} or os.getenv("VISIONG_MPP_DMA") == "0":
                assert stats["staged_inputs"] == count + 1
            elif "zero-copy" in str(img):
                assert stats["dma_inputs"] == count + 1
        print("RESULT", json.dumps(dict(key=key, image=str(img), wall_us=wall, cpu_us=cpu,
                                        irq=(rga_count()-before_irq)/count, cma_kib=cma_used()-first_cma,
                                        length=len(frames[0]), crc=hex(zlib.crc32(frames[0])),
                                        stats=stats), separators=(',', ':')))
        return frames[0]
    finally:
        display.close()
        tx.close()
        worker.join(6)
        rx.close()
        del os.environ["VGP_FD"]


def main():
    src = vg.ImageBuffer.load(sys.argv[1])
    keys = sys.argv[2:] or ["yuv", "cpu", "bgr", "gray", "pitch", "hd"]
    reference = None
    for key in keys:
        w, h = dict(pitch=(638, 478), hd=(1280, 720), full=(1920, 1080)).get(key, (640, 480))
        base = src.resize(w, h)
        if key == "bgr":
            img = base.to_format("bgr888")
        elif key == "gray":
            img = base.to_grayscale()
        else:
            img = base.to_format("nv12")
        if key == "cpu":
            img = vg.ImageBuffer.from_bytes(img.data, w, h, "nv12")
        out = bench(img, key)
        if key == "yuv":
            reference = out
        if key == "cpu" and reference:
            assert reference == out, "DMA and CPU paths disagree"
        del img, base
        gc.collect()
    print("PASS MPP stable JPEG content, dimensions, framing and fd counts")


if __name__ == "__main__":
    signal.alarm(75)
    main()
    signal.alarm(0)
