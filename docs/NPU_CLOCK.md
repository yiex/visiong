<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# RV1106 NPU 逐板调频

在配套的 VisionG 固件上停止其他推理脚本，保持供电、散热和实际项目接近。首次建议用 VigIDE 直接运行 [gui_npu.py](../examples/gui_npu.py)，点击图传窗口或触摸屏操作。不需要另装模型。只想看终端输出时可运行 [npu_clock.py](../examples/npu_clock.py)。

![在实板选择频率范围](images/touch-npu-home.png)
![检测结果与淘汰档](images/touch-npu-report.png)
![点击任意档位查看校验统计](images/touch-npu-detail.png)

1. 选择起点、上限和每档秒数。默认只测。过程中可以停止，空闲后恢复原设置。
2. 点开结果里的任一档查看实测范围、推理次数、中位耗时、P95 和峰值温度。曲线按**档位顺序**画，横轴相邻点不代表相同的 MHz 间隔。
3. 可在设置页开启“测试后固定”，或打开一档通过结果，点击“复测此档并固定”。只有复测通过才会保存，下次开机重新校验。点“恢复默认”会删除本机选择并切回 420 MHz。
4. 要测试自己的模型，修改示例开头的 `MODEL` 路径。内置校验仍会运行。截屏使用一块 RV1106 和 YOLO11n-pose 320 的测试数据。

## 直接写在脚本里

```python
import visiong as vg

# 查看这块芯片的实际档位。后续测试会复用本次开机测得的表。
print(vg.npu_clock(scan=True)["rates_mhz"])

# 默认逐档。不要提前创建 NPU 模型对象。
report = vg.tune_npu(save=True)
print(report["mhz"], report["current_mhz"], report["saved_mhz"])
print(report["ranked_mhz"], report["rejected"])
```

| 调用 | 效果 |
| --- | --- |
| `vg.npu_clock()` | 只读。未扫描且无保存记录时可能只列基本时钟源 |
| `vg.npu_clock(scan=True)` | 独占空闲 NPU，首次测出细分档后恢复原档。不做推理，不保存 |
| `vg.tune_npu()` | 测试并返回报告，恢复进入测试前的频率 |
| `vg.tune_npu(apply=True)` | 此次开机立即使用推荐档，不改原保存记录 |
| `vg.tune_npu(save=True)` | 复测通过后立即生效并写入本芯片的配置 |
| `vg.tune_npu(min_mhz=500, max_mhz=600)` | 只比较名义频率在区间内的候选档，始终另测 297 MHz 参考档 |
| `vg.tune_npu(min_mhz=f, max_mhz=f, save=True)` | 只复测并固定这次列表中的某一档 `f`，不自动取邻近档 |
| `vg.tune_npu(step_mhz=20, seconds=2)` | 快速初筛，细分档的名义间距至少 20 MHz，范围内固定档仍单测 |
| `vg.reset_npu()` | 清除当前芯片的记录，立刻回到固件默认 420 MHz |

`vg.NpuClock().test()`、`.info()`、`.reset()` 提供同一套接口。新固件停用旧的设备树覆盖写入。缺少驱动的旧固件无法通过单换 Python 文件增加频点，`npu_clock()` 只尝试读回 `/proc/rknpu/freq`。

### 加入项目负载

```python
def show(s):
    if s["event"] == "sample":
        print(s["mhz"], s["workload"], s["runs"], s["median_us"], s["error"] or "OK")

result = vg.tune_npu("model/yolo11/pose/yolo11n-pose_320.rknn",
                     seconds=30, max_temp=68, save=True, on_progress=show)
```

- 支持单输入，输入为 INT8 或 UINT8 的确定性 RKNN 模型。文件最多 32 MiB，输入和所有输出合计分别不超过 3 MiB。需要足够的系统内存和 CMA。脚本运行期间请勿替换模型文件。
- `seconds` 为每档**每个负载**的测试秒数，默认 8，支持 1 到 1800，保存时至少 8。复测持续至少两倍时间，普通检测至少 4 秒，保存至少 60 秒。失败档会提前结束。选择一个额外模型约需双倍时间。长时间检测可覆盖更多热态波动，无法保证以后在任意电源、温度和模型下都稳定。
- `min_mhz`、`max_mhz` 限定 297 到 700 MHz 内的候选范围。默认 `step_mhz=0` 测表中的全部实际档位。指定 1 到 200 仅用于疏选。驱动无法合成任意整数频率。范围内没有通过的目标时返回 `no_stable_rate`，不会把范围外的参考档当成结果。
- `max_temp` 为 30 到 70 °C 的整数，默认 70。温度来自 SoC。温度不可读、超温将终止检测，频率偏离容限的档位会被淘汰。测试结束后没有常驻温控程序。开机使用已保存档时另做温度和计算检查。
- `on_progress` 收到开始、约每秒一次的进度和每项结果。回调里使用事件数据，避免另开 NPU。回调抛异常会中断测试。终端也可用 `vg-npu status`、`vg-npu scan`、`vg-npu test --min-mhz 500 --seconds 30 --save`、`vg-npu reset`。带 `@VG ` 前缀的行是 JSON。
- 错误 `npu_busy` 表示还有应用占用 NPU。关闭所有模型实例后重试。测试时可使用相机、显示与 JPEG 编码，系统负载会影响耗时排名。

### 报告

| 字段 | 含义 |
| --- | --- |
| `mhz` | 完成最终复测的推荐档。查询状态时为 0 |
| `current_mhz`、`saved_mhz` | 当前名义档与保存时的名义档，未保存时后者为 0 |
| `measured_mhz` | 此刻片内振荡器计数。非振荡器来源为 `None` |
| `current_trim`、`saved_trim` | 当前及保存的振荡器环长度。固定源或未保存时为 -1。0 是有效长度 |
| `scanned`、`rates_mhz` | 本次开机是否已测量细分档、当前的候选表 |
| `pending` | 曾在启动复核过程中中断或失败，该记录不会再次自动加载 |
| `ranked_mhz`、`rejected` | 通过初筛的档位按耗时排序，剔除复测失败档。后者按名义 MHz 记录淘汰原因。只有 `mhz` 通过了最终复测 |
| `samples` | 每个阶段的模型类型、有效次数、耗时、温度、片内读数和首个异常原因 |

`samples` 中的 `phase` 为 reference、scan、recheck 或 verify。推理时间 `median_us`、`p95_us` 只计 `rknn_run`，不含输入拷贝、输出比对、预处理、后处理和图传。长测保留最近 4096 个计时样本，每次推理仍然校验。未完成一次有效计时时 0 代表没有可用时间。非振荡器输入的 `min_measured_mhz` 和 `max_measured_mhz` 为 0。测试时钟标签与负载读数有差异，例如同一块板的出厂 420 MHz 档在负载下可能读到 431–432 MHz，附近某些更高的数字标签反而稍慢。

## 选档和启动保护

- 驱动先确认 NPU 空闲并关闭门控，临时选择 297 MHz。按 SDK 的 PVTPLL1 环长度方法调整，读取片内平均计数器三次并取中值。只在已断开该源且底层选择器通过检查时调整。ISP 和编码器不能选择调节中的 PVTPLL1。不改 DDR 等共用时钟、CPU PLL 和电压，不解除绑定。硬件选择器见 [RV1106 TRM 第一册](https://rockchip.fr/Rockchip%20RV1106%20TRM%20V0.3%20Part1.pdf)，SDK 的校准流程见 [Luckfox 时钟驱动](https://github.com/LuckfoxTECH/luckfox-pico/blob/main/sysdrv/source/kernel/drivers/clk/rockchip/clk-rv1106.c)。
- 扫描剔除重复读数，细分档最高允许 680 MHz，700 MHz 来自独立的原板级时钟选择。可测上限随芯片和环境变化。测试板实测得到 36 个候选点，最短环长对应 583 MHz，700 MHz 内置测试输出不一致，两者之间没有可用档位。
- 297 MHz 下对四组非零输入的两组输出核对预先记录的校验值。此后每次均逐字节核对输入和原始输出。额外模型用两组输入与同一模型在参考档的输出比较。这个测试衡量计算一致性，不能代替模型精度评估。
- 任一输出不一致即淘汰。以项目模型为准，没有时使用内置模型。按中位耗时、P95、名义频率从小到大排序。在 297 MHz 重新核对基准，再对最快档进行长测。复测失败会继续检查下一个候选。
- 驱动只接受一个测试会话。进程退出、被杀或超时后在最后一个句柄关闭且设备空闲时回滚。原档偏离允许范围时回退默认档。
- 保存记录位于 `/userdata/system/npu-芯片序列号.cfg`，与芯片、基础时钟和测试版本绑定。启动先用默认档，临时把记录移到 `.pending`，在正常系统按同一环长度重新测量，允许约 2.86% 的名义漂移，做 12 次检查。通过才恢复记录。中途掉电或校验失败会保留 `.pending`，下次跳过。诊断见 `/run/vg-npu.log`。恢复系统忽略此配置。
