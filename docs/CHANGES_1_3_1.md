<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# VisionG 1.3.1 更新与迁移

对照主线 1.3.0。主要变化是 RV1106 采集与推理之间的缓冲区复用、新的触屏 API，以及 VigIDE 的 USB 预览与素材输入。本说明针对库。驱动、IQ 文件、调频服务和模型需要分别准备。

**先检查两处不兼容变更。** 旧 GUI 的窗口和画布接口已删除。C++ 对象布局与部分函数签名已改变，所有链接 VisionG 的应用和扩展都要重新编译。普通 Python 相机、推理和 UDP 预览脚本可先原样运行。

## 哪些项目需要改

| 项目 | 迁移建议 | 验证方式 |
| --- | --- | --- |
| Python 基础项目 | 同批替换 `visiong.py` 和 `_visiong.so`。保留 `Camera.snapshot()`、`model.infer(image)` 和原有 UDP 地址设置 | 先跑原脚本，再按需使用新功能 |
| 旧 GUI | 将多窗口调用改成每帧绘制一个页面。旧名 `vg.GUI` 仍存在，检查 `hasattr(vg.GUI, "screen")` 才能区分两代接口 | 运行 `examples/gui_simple.py`，再试 `gui_vision.py` |
| C++ 或自编 Python 扩展 | 清理旧构建目录，使用同一 SDK 的头文件、库和生成的 `build_config.h`。特别检查 `Camera`、`ImageBuffer`、`IVE`、`Detection` 和 `NPUPreprocessInfo` | 重新编译并链接下游程序，运行一次完整采集与推理 |
| 固定颜色阈值 | 相机 YUV 范围标记会传给后续转换。外部 NV12/NV21 字节默认按视频范围处理，全范围输入可调用 `set_yuv_range("full")` | 用同一光照和固定素材复测 RGB、HSV 阈值 |
| 异步推理和图传 | 最新帧模式允许用新帧覆盖等待中的帧。传给异步显示的 DMA 图像应等 `flush()` 完成后再改写，或使用 `copy=True` | 检查输出序号和 `stats()`。需要逐帧结果时使用同步推理 |

## 按能力选择路径

| 功能 | 默认行为 | 可选能力和边界 |
| --- | --- | --- |
| [相机与 ISP](HW_ACCEL_RV1106.md) | GC2093 的 `sensor_mode="auto"` 保留全幅读出。640×360 与 1080p 的画面范围一致。异比例输出按 `crop_mode` 处理 | `sensor_mode="window"` 按主副流尺寸、驱动和 IQ 选档，缺档可回退。强制具体档名时不支持会失败。HDR 走全幅。当前未启用 2×2 合并 |
| 图像与硬件加速 | 优先复用采集槽和 DMA 缓冲，格式、行距或内存不符合要求时保留转换和拷贝路径 | `isp_roi` 控制输出通道的取景，`sensor_origin` 控制线性小窗起点。通过 `capture_info()` 和 `sub_capture_info()` 查看实际路径。长时间持有视图会延迟缓冲归还 |
| [IVE 和识别](IVE.md) | 复用临时缓冲，改进线程间资源保活，优化模板匹配、跟踪和文字识别 | 可用 `ncc_many` 批量匹配。比较新旧算法时应使用同一图像和模型 |
| [YOLO11](YOLO11_RV1106.md) | 沿用 `yolo11_pose` 和 `yolo11_seg` 名称，`infer(image)` 返回检测结果 | 新增 RV1106 分支输出解码、关键点和实例掩膜绘制。`infer(image, draw=True)` 会修改目标图像。320 和 640 使用各自的模型 |
| [USB 和 UDP](USB.md) | `vg.Display()` 检测启动会话，USB 可用时走 USB，否则走 UDP。显式 `DisplayUDP` 继续可用 | `DisplayUSB` 需要配套固件和启动器。`Display(latest=True)` 的异步预览仅在 USB 下生效 |
| [素材输入](MEDIA_INPUT.md) | 普通运行使用实体相机。发起素材会话后，兼容的单路 `Camera` 接收主机帧 | `vg.Media()` 可遍历输入并读取帧号和时间戳。电脑完成解码、缩放和裁切。此方式不覆盖传感器、ISP、HDR 或双流 |
| [触屏 GUI](GUI_TOUCH.md) | 启用 GUI 的构建提供 37 个组件。VigIDE 使用虚拟触摸，独立运行可使用屏幕和触摸设备 | 列表和图库仅访问可见项。框选与选点可直接返回原图坐标。需准备支持目标文字的字体 |
| [NPU 调频](NPU_CLOCK.md) | `vg.npu_clock()` 可读状态。缺少配套服务时支持档位列表为空。导入模块不会自动调频 | 扫描、测试和保存需要配套固件。`tune_npu()` 默认测试后恢复，`apply=True` 临时应用，`save=True` 才为本板保存。频率结果不能跨板复用 |

## 迁移旧 GUI

| 旧调用 | 新做法 |
| --- | --- |
| `begin_frame`、`begin_window`、`end_window`、`end_frame` | 用 `with ui.frame(title=..., page=...)` 管理一次输入和显示。已有图像可传 `ui.frame(image, overlay=True)` |
| `layout_row_dynamic`、`layout_row_static` | 等宽列用 `ui.row(2)`，按比例用 `ui.row((2, 1))`，固定位置传 `rect=(x, y, w, h)` |
| `edit_string`、`property_int`、`property_float` | 文字用 `ui.input`，数字键盘用 `ui.number`，增减用 `ui.stepper` |
| `combo_begin` 和 `combo_item` | `ui.select` 返回选中文字，`ui.radio` 返回索引 |
| `tree_node`、`tree_pop` | 用 `if ui.collapse("高级设置"):` 包住需要折叠的内容 |

`default=` 给出第一次显示的值。传入 `value=` 时由应用保存返回值。页面标题动态变化时保持 `page` 固定，同页重名控件使用不同的 `key`。默认状态容量是 256，长期配置请由应用保存。

```python
import visiong as vg

with vg.GUI.screen() as ui:
    while True:
        with ui.frame(title="图像设置", page="settings", action="退出"):
            if ui.action:
                break
            mirror = ui.switch("水平镜像", default=False)
            gain = ui.slider("增益", min=1, max=16, default=4)
            if ui.button("应用", primary=True):
                print(mirror, gain)
```

## 构建与回归

- 对照 `VISIONG_COMPONENTS.txt` 核对 C++ 和 Python 包的 IVE、NPU 和 GUI 开关。检查 `scripts/check_release_archives.py` 的结果。模型文件与板端运行库单独提供。
- 在 Linux 源码根目录执行 `bash scripts/check_hw_host.sh`，进行内存边界、几何、张量、解码和模拟触摸测试。可选参数为包含 `iq/` 的板级构建目录。
- 板端先复测常规拍摄和原项目。再用 `scripts/check_gui_camera.py` 验证采集释放，按 [YOLO11 说明](YOLO11_RV1106.md) 验证模型。实机检查摄像头和调频需要独占对应设备。
- 需要回退时，一并恢复旧版 Python 包装、原生扩展、C++ 库和对应应用。已迁移的新 GUI 脚本需要与新库配套保留。
