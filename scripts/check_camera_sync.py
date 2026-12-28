# SPDX-License-Identifier: LGPL-3.0-or-later
"""Force main/sub queue skew and verify synchronization before conversion."""
import signal
import time

import visiong as vg

from bench_camera_isp import rga_count


def run():
    c = vg.Camera(640, 480, "yuv", isp_path="main")
    try:
        c.sub(320, 240, "bgr", isp_path="self")
        c.skip(20)
        max_delta = 0
        for latest in (False, True):
            for n in range(48):
                if n % 12 == 4:
                    # Let only main advance. Correcting this must not convert
                    # the obsolete BGR frames in the secondary queue.
                    assert c.snapshot().is_valid()
                if latest and n % 12 == 0:
                    time.sleep(.1)
                before = rga_count()
                a, b = c.snapshots_sync(latest=latest)
                irq = rga_count() - before
                main, sub = c.capture_info(), c.sub_capture_info()
                delta = abs(main["timestamp_us"] - sub["timestamp_us"])
                max_delta = max(max_delta, delta)
                assert a.is_valid() and b.is_valid()
                assert a.format == "YUV420SP" and b.format == "BGR888"
                assert (a.width, a.height, b.width, b.height) == (640, 480, 320, 240)
                assert irq == 1, irq
                assert main["sequence"] == sub["sequence"] and delta < 4000, (main, sub)
                assert not any(t[k] for t in (main, sub) for k in ("requeue_errors", "damaged", "cpu_copies"))
                del a, b
            print("TEST synced", latest, n + 1, "max_delta_us", max_delta,
                  "skipped", main["skipped"], sub["skipped"])
        c.snapshot()
        try:
            c.snapshots_sync(max_drop=0)
            raise AssertionError("Expected a synchronization failure when dropping is forbidden")
        except RuntimeError as exc:
            assert "drop budget" in str(exc), exc
        a, b = c.snapshots_sync()
        assert a.is_valid() and b.is_valid()
        del a, b
        c.close_sub()
        assert not c.has_sub() and c.snapshot().is_valid()
        print("PASS sync drop budget, recovery, RGB conversion count and secondary teardown")
    finally:
        c.release()


if __name__ == "__main__":
    signal.alarm(35)
    run()
    signal.alarm(0)
