# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check tensor repeatability without camera, RGA or postprocessing.

Use a 640x640 RGB JPEG or pass --pattern instead for deterministic input.
"""
import mmap
import os
import signal
import sys
import zlib
import visiong as vg


def run():
    model_path, image_path = sys.argv[1:3]
    model = vg.LowLevelNPU(model_path)
    if image_path == "--pattern":
        # A small deterministic RGB tile plus row offsets exercises non-zero
        # activations on boards without any external test images or NumPy.
        tile = bytes((i * 67 ^ (i >> 4) * 173 ^ i // 3) & 255 for i in range(4096))
        data = b"".join(tile[p:p+1920] for p in ((y * 883) % 2048 for y in range(640)))
    else:
        data = vg.ImageBuffer.load(image_path).data
    shape = list(model.input_shape(0))
    assert shape == [1, 640, 640, 3] and len(data) == 640*640*3
    times = []
    results = set()
    reference = []
    changed = 0
    num = int(os.environ.get("VG_REPEAT_N", "16"))
    if num < 2:
        raise ValueError("Set VG_REPEAT_N to at least 2")
    clock = None
    if os.path.isfile("/proc/rknpu/freq"):
        with open("/proc/rknpu/freq") as f:
            clock = f.read().strip()
    print("TEST", model.sdk_versions(), os.path.basename(model_path), "Hz", clock)
    model.set_input_bytes(0, data)
    fd = model.input_dma_fd(0)
    with mmap.mmap(fd, len(data), flags=mmap.MAP_SHARED, prot=mmap.PROT_READ) as view:
        assert memoryview(view) == data
        for iteration in range(num):
            model.run()
            times.append(model.last_run_us)
            crc = 0
            different = False
            for j in range(model.num_outputs()):
                payload = model.output_bytes(j, False, False)
                if iteration == 0:
                    reference.append(payload)
                else:
                    different |= payload != reference[j]
                crc = zlib.crc32(payload, crc)
            results.add(crc)
            changed += int(different)
            assert memoryview(view) == data, "input changed"
    print("TEST runs", num, "distinct outputs", len(results), "median_us", sorted(times)[num//2],
          "input", hex(zlib.crc32(data)), "output", [hex(x) for x in sorted(results)[:4]])
    if "--require-stable" in sys.argv:
        assert changed == 0, (changed, "runs differ from the first")
    if not changed:
        print("PASS bit-exact repeated tensor output")
    else:
        print("WARN", changed, "runs differ from the first with identical input")


if __name__ == "__main__":
    signal.alarm(80)
    run()
    signal.alarm(0)
