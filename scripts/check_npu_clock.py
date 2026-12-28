# SPDX-License-Identifier: LGPL-3.0-or-later
"""On an idle VisionG board, exercise the readback, busy gate and rollback."""
import json
import os
import subprocess
import time

import visiong as vg


def expect_error(fn, reason):
    try:
        fn()
    except (ValueError, TypeError, RuntimeError) as exc:
        assert reason in str(exc), (reason, str(exc))
        return
    raise AssertionError("Expected " + reason)


def check():
    before = vg.npu_clock()
    assert before["rates_mhz"] and 297 in before["rates_mhz"]
    clock = vg.NpuClock()
    assert clock.info()["rates_mhz"] == clock.supported_rates_mhz()
    assert clock.status().current_rate_hz == before["current_mhz"] * 1000000
    assert before["current_mhz"] == int(open("/proc/rknpu/freq").read()) / 1000000
    print("PASS runtime and driver agree", before)
    table = vg.npu_clock(scan=True)
    assert table["scanned"] and table["rates_mhz"] == sorted(set(table["rates_mhz"]))
    assert table["current_mhz"] == before["current_mhz"] and table["saved_mhz"] == before["saved_mhz"]
    assert set(before["rates_mhz"]) <= set(table["rates_mhz"])
    assert table["rates_mhz"] == clock.supported_rates_mhz()
    assert table["current_trim"] >= -1 and table["saved_trim"] >= -1
    assert any(420 < rate < 700 for rate in table["rates_mhz"])
    print("PASS fine scan and restore", table)
    expect_error(lambda: vg.npu_clock(scan=1), "boolean")
    expect_error(lambda: vg.tune_npu(min_mhz=400, max_mhz=390), "min_mhz")
    expect_error(lambda: vg.tune_npu(step_mhz=-1), "step_mhz")
    expect_error(lambda: vg.tune_npu(seconds=2, save=True), "seconds")
    expect_error(lambda: vg.tune_npu(max_mhz=801), "max_mhz")
    expect_error(lambda: vg.tune_npu(max_temp=71), "max_temp")
    expect_error(lambda: vg.tune_npu(on_progress="x"), "callable")
    expect_error(lambda: vg.tune_npu(model="/no/such/visiong-model"), "model_file")
    expect_error(lambda: clock.set_rate_mhz(700), "Managed")
    with open("/dev/rknpu", "rb", buffering=0):
        expect_error(lambda: vg.tune_npu(seconds=1), "npu_busy")
    print("PASS invalid options and busy device")

    def unchanged():
        state = vg.npu_clock()
        for k in ("current_mhz", "saved_mhz", "pending"):
            assert state[k] == before[k], (before, state)
    test = [vg._CLOCK_PROGRAM, "test", "--max-mhz", "297", "--seconds", "3"]
    with subprocess.Popen(test, stdout=subprocess.PIPE) as child:
        try:
            for line in child.stdout:
                if not line.startswith(b"@VG "):
                    continue
                event = json.loads(line[4:])
                if event["event"] == "progress":
                    assert event["mhz"] == 297 and event["runs"] > 0
                    assert open("/proc/rknpu/freq").read().strip() == "297000000"
                    expect_error(lambda: vg.tune_npu(seconds=1), "npu_busy")
                    break
            else:
                raise AssertionError("No active test")
        finally:
            if child.poll() is None:
                child.kill()
    time.sleep(.20)
    unchanged()
    print("PASS SIGKILL with live RKNN handles, restored", before["current_mhz"])

    def cancel(s):
        if s["event"] == "progress":
            raise RuntimeError("interrupted")
    expect_error(lambda: vg.tune_npu(max_mhz=297, seconds=3, on_progress=cancel), "interrupted")
    time.sleep(.20)
    unchanged()
    print("PASS cancelled callback")
    report = clock.test(seconds=1, max_mhz=420)
    unchanged()
    assert not report["saved"] and not report["applied"]
    assert report["mhz"] in table["rates_mhz"] and report["mhz"] <= 420
    assert report["ranked_mhz"][0] == report["mhz"]
    assert set(report["ranked_mhz"]) | set(report["rejected"]) == {r for r in table["rates_mhz"] if r<=420}
    samples = report["samples"]
    assert samples[0]["phase"] == "reference" and samples[0]["mhz"] == 297
    assert samples[-1]["phase"] == "verify" and not samples[-1]["error"]
    assert samples[-1]["runs"] >= 64
    print("PASS verified dry run", report["mhz"], "MHz", samples[-1]["runs"], "checks")
    rate = next(m for m in table["rates_mhz"] if 420 < m < 700)
    one = vg.tune_npu(seconds=1, min_mhz=rate, max_mhz=rate)
    unchanged()
    assert one["ranked_mhz"] == [rate] and one["mhz"] == rate
    assert not one["rejected"]
    assert [s["mhz"] for s in one["samples"]] == [297, rate, 297, rate]
    final = one["samples"][-1]
    assert final["trim"] >= 0 and 0 < final["min_measured_mhz"] <= final["max_measured_mhz"]
    print("PASS isolated fine point", rate, "trim", final["trim"])


if __name__ == "__main__":
    check()
