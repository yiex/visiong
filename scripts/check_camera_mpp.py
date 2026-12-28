# SPDX-License-Identifier: LGPL-3.0-or-later
"""Same-frame comparison through imported camera DMA and encoder CPU staging."""
import gc
import os
import signal
import socket
import zlib

import visiong as vg
from bench_camera_isp import cma_used
from check_mpp_path import receive


def sender(direct):
    tx, rx = socket.socketpair()
    tx.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024)
    rx.settimeout(3)
    os.environ["VGP_FD"] = str(tx.fileno())
    obj = vg.DisplayUSB(78)
    tx.close()
    del os.environ["VGP_FD"]
    return obj, rx, direct


def encode(pair, image):
    screen, peer, direct = pair
    if screen.get_mpp_channel() < 0:
        os.environ["VISIONG_MPP_DMA"] = str(int(direct))
    assert screen.show(image)
    return receive(peer)


def chroma_order():
    from bench_ive_color import pattern
    for w, h in [(640, 480), (638, 478), (1280, 720)]:
        nv12, nv21 = (img.to_dma() for img in pattern(w, h))
        a, b = sender(True), sender(True)
        try:
            assert nv12.to_format('bgr').data == nv21.to_format('bgr').data
            assert encode(a, nv12) == encode(b, nv21)
            assert a[0].stats()['dma_inputs'] == b[0].stats()['dma_inputs'] == 1
        finally:
            for display, peer, _ in (a, b):
                display.close()
                peer.close()
            os.environ.pop("VISIONG_MPP_DMA", None)
    print('PASS RGA BGR and MPP JPEG match for equivalent NV12 and NV21 patterns')


def check(w, h, fmt):
    cam = vg.Camera(w, h, fmt)
    direct = sender(True)
    staged = sender(False)
    try:
        cam.skip(20)
        visible = set()
        n = int(os.environ.get("VG_MPP_N", "60"))
        for i in range(n):
            img = cam.snapshot_latest()
            if not i:
                fds = len(os.listdir("/proc/self/fd"))
            a, b = encode(direct, img), encode(staged, img)
            assert a == b, (w, h, i, len(a), len(b))
            visible.add(zlib.crc32(a))
            if i == 3:
                fds = len(os.listdir("/proc/self/fd"))
            del img
        stats = direct[0].stats()
        info = cam.capture_info()
        print("TEST", w, h, fmt, "distinct", len(visible), "camera copies", info["cpu_copies"],
              "MPP imports", stats["dma_inputs"], "staged", staged[0].stats()["staged_inputs"],
              "wrapped", stats["wrapped_packets"])
        assert len(os.listdir("/proc/self/fd")) <= fds + 1
        assert stats["sent"] == n and stats["dma_inputs"] == n
        assert staged[0].stats()["staged_inputs"] == n
        assert not info["cpu_copies"]
    finally:
        for obj, sock, _ in (direct, staged):
            obj.close()
            sock.close()
        cam.release()
        os.environ.pop("VISIONG_MPP_DMA", None)


if __name__ == "__main__":
    signal.alarm(70)
    chroma_order()
    cma = cma_used()
    for case in [(640, 480, "yuv"), (640, 480, "nv21"), (640, 480, "bgr"),
                 (640, 480, "rgb565"), (1280, 720, "yuv")]:
        check(*case)
        gc.collect()
    print("PASS camera DMA equals forced copy on each exposure, CMA delta KiB", cma_used() - cma)
    signal.alarm(0)
