# SPDX-License-Identifier: LGPL-3.0-or-later
"""空闲时用 VigIDE 运行。默认只测，结束后恢复原档位。"""
import visiong as vg


def progress(s):
    if s["event"] != "sample":
        return
    measured = ""
    if s["min_measured_mhz"]:
        measured = f"实测 {s['min_measured_mhz']}~{s['max_measured_mhz']} MHz"
    print(s["phase"], s["workload"], s["mhz"], "MHz", measured,
          s["runs"], "次", "中位", s["median_us"], "us", "P95", s["p95_us"], "us",
          s["peak_c"], "°C", s["error"] or "OK", flush=True)


print("本板候选档", vg.npu_clock(scan=True)["rates_mhz"])
# 如果希望复测通过后立即生效并在下次开机恢复，改为 save=True。
result = vg.tune_npu(save=False, on_progress=progress)
print("推荐", result["mhz"], "当前", result["current_mhz"], "已保存", result["saved_mhz"], "MHz")
print("按耗时排序", result["ranked_mhz"], "淘汰原因", result["rejected"])

# 只测试选定范围内的每一个细分档
# result = vg.tune_npu(min_mhz=500, max_mhz=600, step_mhz=0, seconds=8)
# 附加自己项目中的模型
# result = vg.tune_npu("model/yolo11/pose/yolo11n-pose_320.rknn", save=True)
# 清除当前芯片的记录并恢复默认档位
# vg.reset_npu()
