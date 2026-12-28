# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stress DisplayUSB queue bounds, retained DMA, races and recovery on the board."""
import gc
import os
import signal
import socket
import sys
import threading
import time

import visiong as vg
from bench_camera_isp import cma_used
from check_mpp_path import receive


def open_display(reuse=None, small=False):
    tx, rx = socket.socketpair()
    tx.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096 if small else 1024 * 1024)
    rx.settimeout(5)
    os.environ["VGP_FD"] = str(tx.fileno())
    if reuse is None:
        obj = vg.DisplayUSB(85)
    else:
        obj = reuse
        assert obj.init(85)
    del os.environ["VGP_FD"]
    tx.close()
    return obj, rx


def stress(a, b):
    screen, peer = open_display(small=True)
    assert screen.submit(a)
    until = time.monotonic() + 1
    while not screen.stats()["busy"] and time.monotonic() < until:
        time.sleep(.001)
    assert screen.stats()["busy"]
    assert not screen.flush(1)
    # Reader is deliberately paused. No new queue slots are allocated.
    start = time.monotonic()
    for _ in range(300):
        assert screen.submit(a)
    assert screen.submit(b)
    elapsed = time.monotonic() - start
    first, last = receive(peer), receive(peer)
    assert screen.flush(2000)
    stats = screen.stats()
    assert first != last and stats["submitted"] == 302 and stats["superseded"] == 300, stats
    assert stats["sent"] == stats["dma_inputs"] == 2 and not stats["queue_copies"]
    assert elapsed < .45 and not stats["pending"] and not stats["busy"]
    print("TEST replaced", stats["superseded"], "in", round(elapsed * 1000, 1), "ms")
    screen.close()
    peer.close()
    assert not screen.submit(a)
    assert not screen.is_initialized()
    assert screen.get_mpp_channel() == -1

    screen, peer = open_display(screen)
    assert screen.submit(a, copy=True)
    assert screen.show(b) and screen.flush()
    assert receive(peer) == first
    assert receive(peer) == last
    cpu = vg.ImageBuffer.from_bytes(a.data, a.width, a.height, "nv12")
    assert screen.submit(cpu)
    del cpu
    gc.collect()
    assert screen.flush() and receive(peer) == first
    assert screen.stats()["queue_copies"] == 2
    screen.close()
    peer.close()


def failure(a):
    screen, peer = open_display(small=True)
    assert screen.submit(a)
    began = time.monotonic()
    try:
        screen.flush(2000)
    except RuntimeError:
        pass
    else:
        raise AssertionError("stalled receiver did not report failure")
    assert screen.stats()["errors"] == 1
    screen.close()
    peer.close()
    assert time.monotonic() - began < 2
    screen, peer = open_display(screen)
    assert screen.submit(a)
    assert screen.flush() and receive(peer)
    screen.close()
    peer.close()
    print("PASS stalled connection handled, channel reopened")


def use_camera():
    camera = vg.Camera(640, 480, "yuv")
    screen, peer = open_display()
    camera.skip(10)
    frame = camera.snapshot()
    assert screen.submit(frame)
    del frame
    camera.release()
    # Finalization must release the retained camera slot before returning.
    screen.close()
    assert receive(peer) and screen.stats()["dma_inputs"] == 1
    peer.close()
    print("PASS close with an outstanding camera frame")


def race(a):
    screen, peer = open_display()
    errors = []
    packets = []

    def drain():
        try:
            while True:
                receive(peer)
                packets.append(1)
        except EOFError:
            pass
        except BaseException as exc:
            errors.append(exc)

    def producer():
        try:
            for _ in range(250):
                if not screen.submit(a):
                    break
                time.sleep(.0005)
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=fn) for fn in (drain, producer, producer)]
    for t in workers:
        t.start()
    time.sleep(.08)
    screen.close()
    for t in workers:
        t.join(5)
        assert not t.is_alive()
    peer.close()
    stats = screen.stats()
    assert not errors and packets, errors
    assert stats["sent"] == len(packets) == stats["submitted"] - stats["superseded"], stats
    print("PASS racing two producers and close", stats["submitted"], len(packets))


if __name__ == "__main__":
    signal.alarm(45)
    before = cma_used()
    if len(sys.argv) > 1:
        a = vg.ImageBuffer.load(sys.argv[1]).resize(640, 480).to_format("nv12")
    else:
        # A flat or small JPEG can fit entirely in the socket buffer even
        # with the receiver stalled. Use a reproducible textured frame.
        tile = bytes((i * 67 ^ (i >> 4) * 173 ^ i // 3) & 255 for i in range(4096))
        rgb = b"".join(tile[p:p+1920] for p in ((y * 883) % 2048 for y in range(480)))
        a = vg.ImageBuffer.from_bytes(rgb, 640, 480, "rgb").to_format("nv12")
    b = a.flip(True, True)
    stress(a, b)
    failure(a)
    race(a)
    del a, b
    gc.collect()
    use_camera()
    gc.collect()
    print("PASS queue tests, CMA delta KiB", cma_used() - before)
    signal.alarm(0)
