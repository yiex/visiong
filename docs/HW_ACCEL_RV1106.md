<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# RV1106 硬件加速

测试配置为 RV1106、128 MiB RAM、CMA 66 MiB、GC2093、固件 0.7 和 Linux 5.10.160。VisionG 1.3.1 更新了部分 C++ 对象的内存布局，应用需使用配套头文件重新编译。

## 触屏与实例识别

- [NPU 频率测试](NPU_CLOCK.md) 使用 `vg.npu_clock(scan=True)` 获取每块板的实际档位，用 `vg.tune_npu()` 逐档比较。只有明确要求才会保存。
- [触屏界面](GUI_TOUCH.md) 支持 `GUI.screen()`、`ui.frame()`、原生绘制、短按、长按、滑动、数字和字母键盘。VigIDE 预览与板端 Framebuffer 共用脚本。此分支已移除旧 GUI。
- [YOLO11n 姿态与实例分割](YOLO11_RV1106.md) 使用原生分块输出、INT8 筛选、NEON 点积和局部掩膜。`model.infer(image, draw=True)` 可以一次完成推理和绘制。
- C++ 的 `Detection` 和 `NPUPreprocessInfo` 增加字段。请整体更新头文件、动态库、Python 扩展和包装层。旧脚本默认的 `infer(image)` 不绘制。

## 先用默认配置

```python
import visiong as vg

with vg.Camera(640, 480, "yuv") as cam:
    cam.skip(20)
    img = cam.snapshot()
    print(cam.capture_info())
    print(cam.get_exposure_info())
```

默认启用线性自动曝光和 `sensor_mode="auto"`。默认使用全幅输入和原厂 IQ。640×360、960×540、1280×720 与 1920×1080 的取景相同，均由 ISP 缩放。需要缩小视场换取帧率时使用 `sensor_mode="window"`。普通脚本保留 `snapshot()`、`display.display(img)` 和 VigIDE 原有停止方式。要看实时预览，用 [isp_preview.py](../examples/isp_preview.py)。无需模型，也无需定义退出命令。

| 任务 | 建议格式和调用 | 板端数据路径 |
| --- | --- | --- |
| 普通预览和模型检测 | `"yuv"`，即 NV12 | ISP 裁切缩放 → 共享 DMA → MPP 和 RGA/RKNN |
| 阈值、形态学和灰度识别 | `"gray"` 或 `frame.luma()` | 支持 GREY 的输出直接采集亮度，其他输出共享 Y 平面 |
| 找彩色色块 | `"nv21"` 和 `find_blobs()` | ISP 输出 VU → RVE 范围映射和 HSV → NEON 阈值 → 可选 RVE 形态学 → CPU 轮廓 |
| 已有 RGB/BGR 脚本 | `"rgb"` 或 `"bgr"` | ISP 完成初始裁切和缩放，RGA 只负责颜色转换 |
| 低延迟预览 | `snapshot_latest()` 和 `display.submit(img)` | 先丢过期帧，再做像素转换，编码和采集并行 |
| 需要每个结果的检测 | `model.infer(img)` | 同步返回。使用异步接口时等待帧可以被更新帧替换 |

### 读懂输出

- `capture_info()["crop_backend"]` 为 `isp` 表示输出通道完成裁切，`none` 表示无需额外裁切，`post` 表示兼容后处理。`crop` 按 `[左, 上, 宽, 高]` 记录当前 ISP 输出缩放前的像素坐标。相机输出仍遵守硬件尺寸对齐。
- `sensor_mode`、`sensor_width`、`sensor_height`、`sensor_max_fps` 描述传感器。`capture_format`、`stride` 和 `frame_bytes` 描述驱动实际交付的缓冲区。`dma_imports`、`dma_exports` 按缓冲槽计数，`cpu_copies` 和 `pressure_copies` 按帧计数。
- `capture_fps` 取最近最多 16 个有效出队时间戳间隔，包含预热和主动跳过的帧。`sequence_gaps` 统计驱动序号缺口，`skipped` 统计应用主动丢弃的帧，`damaged`、`requeue_errors` 分别表示坏帧和归还失败。它们和 PC 解码帧率分开看。
- `get_exposure_info()` 读取一次最新的线性 RKAIQ 统计。`time_s` 单位为秒，`analog_gain`、`digital_gain`、`isp_gain` 为增益倍数，`reported_fps` 是 AIQ 报告值。`mean_luma` 为 AE 统计，和输出 ROI 的像素平均值可能不同。`converged` 与 `at_limit` 可同时为真。已排队的图像没有绑定这份统计。
- GC2093 在极低照度下测得以下曝光时间。60、45、30 fps 下曝光分别约为 10、20、30 ms，模拟增益达到 128 倍。`cam.set_frame_rate(0)` 交由 AE 控制，实测约为 25 fps 和 40 ms。曝光时间延长有利于收集更多光线，同时也可能增加运动拖影。切换后等待 AE 稳定再读数。新接口没有用整帧亮度阈值判故障。

## ISP、驱动与 IQ

主路和副路使用各自视频节点的 [V4L2 Selection](https://docs.kernel.org/userspace-api/media/v4l/vidioc-g-selection.html)。先取 `CROP_BOUNDS`，按目标比例算偶数中心窗，设置后回读，启动流后再核对。旧窗口会被清理，避免下一次切换分辨率时沿用窄视野。参考 [Luckfox 的 RKISP v3.2 输出实现](https://raw.githubusercontent.com/LuckfoxTECH/luckfox-pico/main/sysdrv/source/kernel/drivers/media/platform/rockchip/isp/capture_v32.c)。保留 `crop_mode="off"` 和指定比例的旧语义，处理固定比例脚本时按原先中间画布计算视场。

| 输出 | 全幅传感器下实测裁切窗口 | 缩放前的内容 |
| --- | --- | --- |
| 640×480 | `[240, 0, 1440, 1080]` | 4∶3 居中 |
| 320×320、480×480、640×640 | `[420, 0, 1080, 1080]` | 正方形居中 |
| 1280×720 | `[0, 0, 1920, 1080]` | 保留全宽 |

从主路 1280×720 和同一曝光的副路 960×720、720×720 取相同区域，在相同缩放倍率下比对 Y。中心对齐的平均绝对差为 0.102～0.131 个灰度级，故意横移两像素时至少 2.54。测试说明位置和比例吻合。黑暗环境无法验证分辨率、白平衡、暗角、噪点或运动细节。缩放滤波和取整可能改变像素，已有颜色阈值应在有光环境复核。

### 副路直接取局部画面

`isp_roi=(x, y, w, h)` 在输出通道的缩放器之前生效。坐标相对于当前传感器输出，完整视野是 1920×1080，明确选择 720p90 后为 1280×720。所有参数用偶数，原点非负，区域不能越界或小于输出。默认 `crop_mode="auto"` 在指定区域内再按输出比例居中取景，`"off"` 将指定区域直接缩放到目标尺寸。两个操作合并为一次 ISP 裁切。`capture_info()["crop"]` 是最终窗口。

```python
with vg.Camera(960, 540, "yuv", isp_path="main", sensor_mode="full") as cam:
    cam.sub(320, 240, "gray", isp_path="self", isp_roi=(1280, 600, 640, 480))
    cam.skip(16)
    preview, patch = cam.snapshots_sync(latest=True)
    print(cam.sub_capture_info()["crop"])
```

上例保留完整预览，灰度副路对应预览中的右下角 `(640, 300, 320, 240)`。`Camera`、`init`、`open_stream` 和 `sub` 都接受 `isp_roi`。主路同时指定 `isp_roi` 和 `sensor_mode="auto"` 会固定全幅，避免坐标随驱动或 IQ 可用性漂移。副路继承主路的实际传感器模式。需换区域时重新打开相应通道。驱动若静默修改所选区域或禁用硬件裁切，构造会抛出异常，`init` 返回失败或报告参数错误。

同曝光主、副路测了左上、右下、宽窄不同比例和偏心 16∶9 等 5 个窗口，每个各测原比例和 1/2 缩放，合计 360 对图像。原尺寸各组抽样亮度平均绝对差的中位数都是 0，1/2 缩放时约 0.40～0.79 个灰度级。RGA 中断增量为 0。另测 320×240、224×224、160×120、128×128、96×96 和 64×64 的常规 NV12 输出，各 90 帧均无需 RGA。极小输出仍需在正常光照下观察锯齿和细节。

### 亮度范围和 RGB565

本板使用的 IQ 中 `csm.full_range=1`、`cgc_yuv_limit=0`，CSM 系数为 BT.601，流启动后读到 `V4L2_QUANTIZATION_FULL_RANGE`。旧转换把全范围样本按视频范围解释，灰阶 8、16 被压成 0，235 被提到 255。新路径使用 [RGA 的全范围转换选项](https://github.com/airockchip/librga/blob/main/include/im2d_type.h)。合成的 256 级中性灰，NV12、NV21 转 RGB、BGR 均逐像素匹配。同一曝光的实拍取样相对 BT.601 计算值，旧路径每通道平均绝对差约 11～13，修正后约 0.2～0.4。对照 10 档灰阶，NV12、NV21、RGB、灰度直接编码的 JPEG 解码后中心采样误差至多 1。

- `cam.capture_info()["yuv_range"]` 记录本次采集的解释方式。`frame.yuv_range` 报告 NV12/NV21 的有效值，其他格式返回 `None`。改变显示和推理时的颜色转换不会修改相机 Y 平面、曝光或 JPEG 原始输入。已有 RGB、HSV 阈值需要复核，`VISIONG_CAMERA_RANGE=limited` 可对照旧行为。
- 外部 `from_bytes` 导入的 NV12/NV21 默认沿用视频范围。需要时用 `frame.set_yuv_range("full")` 标注。只修改描述并丢弃本对象的转换缓存，原始字节不变。`copy()`、`to_dma()` 和同格式几何变换保留标记。IVE 的 `input_full_range` 仍可显式覆盖。
- 全范围 NV21 输入 RVE 时，用两次硬件 LUT 把 Y、VU 映射到转换器期望的范围，保留原始采集缓冲供并行编码和推理。`csc_range_mapped` 每帧加一。无连续地址或硬件拒绝时恢复软件归一化。对照视频范围时也可以用原有的单次颜色转换。
- `Camera(320, 240, "rgb565", isp_path="self")` 适合 RGB565 小屏。`img.rgb565_view()` 返回只读的 `uint16` 二维数组，红色占高 5 位。`stride` 以像素为单位，每个像素两字节。参考 [V4L2 打包像素格式](https://cdn.kernel.org/doc/html/latest/userspace-api/media/v4l/pixfmt-rgb.html)。RGB565 的量化损失使其不适合作为默认模型输入。
- 此板先开主路再启用原生 RGB565，12 轮都在副路首帧后超时。库在这个顺序下让 ISP 先裁切并输出 NV12，再用 RGA 转成 RGB565，12 轮均已通过。要完全省去这次 RGA 操作，先开 `self` 的 RGB565，随后以 `sub(..., isp_path="main")` 打开 YUV。检查 `capture_format` 区分两条路径。验证覆盖 ISP、内存视图和 USB，未接物理小屏。

### 视场和帧率

```python
with vg.Camera(640, 360) as camera:
    print(camera.capture_info()["sensor_mode"])  # full，1920×1080 输入
with vg.Camera(640, 360, sensor_mode="window") as camera:
    print(camera.capture_info()["sensor_mode"])  # 支持该模式时输出 540p120
```

`auto` 和 `full` 在当前 GC2093 上均用全幅。前者为默认策略，后者固定全幅读出。输出 960×540 时，默认使用 ISP 缩小整个 1920×1080 画面。显式 `sensor_mode="540p120"` 则取中心 960×540 像素，覆盖全幅的四分之一面积。当前驱动未启用传感器 2×2 合并。传感器开窗与输出比例处理是两层设置。默认 `crop_mode="auto"` 仍按比例适配 4∶3 或方形输出。若需要异比例完整视场，可用 `crop_mode="off"`，图像会按目标宽高拉伸。


1. `set_frame_rate(30)`、`set_frame_rate(45)`、`set_frame_rate(60)` 不换传感器视野，只调整时序。标准驱动实测 29.99、44.99、59.98 fps，测试区间均无序号缺口。降低 ISP 输出分辨率本身不会增加传感器曝光次数。
2. 需要高速中央开窗时，在 `Camera` 或 `init` 指定 `sensor_mode="window"`。取主路和 `sub_size` 各自宽高的最大值，再按下表顺序匹配。传感器驱动要报告对应的线性时序，IQ 必须匹配。缺档时继续查找，开窗启动校验失败则重试全幅。传入具体档名为强制模式，失败会报错或返回初始化失败。

| `window` 选档条件 | 档名 | 默认起点 | 传感器输入 | 线性目标帧率 |
| --- | --- | --- | --- | --- |
| 宽高相等且不超过 640 | `640x640p105` | (640, 220) | 640×640 | 105 |
| 宽 ≤ 320，高 ≤ 240 | `480p126` | (640, 300) | 640×480 | 126 |
| 宽 ≤ 640，高 ≤ 480 | `540p120` | (480, 270) | 960×540 | 120 |
| 宽 ≤ 1280，高 ≤ 720 | `720p90` | (320, 180) | 1280×720 | 90 |
| 其余受支持尺寸 | `full` | (0, 0) | 1920×1080 | 60 |

`vg.Camera.sensor_modes()` 列出驱动报告的尺寸、标称帧率、HDR 和 IQ 可用性。实际选档看 `capture_info()["sensor_mode"]`。未设置 `sensor_origin` 且主路指定 `isp_roi` 或固定裁切比例时，`window` 仍使用全幅。主辅共用传感器、曝光、翻转和帧率，ISP 各自裁切缩放。副路尺寸超过当前开窗时需要在打开主路前声明 `sub_size` 或指定 `full`。后加副路不会重启主路。

```python
print(vg.Camera.sensor_modes())
with vg.Camera(320, 240, "yuv", sub_size=(1280, 720)) as cam:
    cam.sub(1280, 720, "gray")
    cam.skip(20)
    small, wide = cam.snapshots_sync(latest=True, max_drop=16)
    print(cam.capture_info(), cam.sub_capture_info())
```

### 移动传感器窗口

在 `Camera` 或 `init` 末尾加可选参数 `sensor_origin=(x, y)`。省略时四档沿用表中的中心起点。下面从传感器左上侧取 960×540，再由 ISP 输出两种宽高比。

```python
with vg.Camera(640, 360, sensor_mode="540p120", sensor_origin=(54, 82)) as cam:
    cam.sub(320, 240, "gray")
    cam.skip(10)
    wide, small = cam.snapshots_sync(latest=True)
    print(cam.capture_info()["sensor_origin"])  # [54, 82]
    print(cam.sub_capture_info()["crop"])       # [120, 0, 720, 540]
```

- 坐标从未翻转的 1920×1080 有效区左上角开始，向右和向下增加。两项都要是非负偶数，满足 `x + 窗宽 <= 1920` 和 `y + 窗高 <= 1080`，以保持 Bayer 相位。540p120 可取 x=0…960、y=0…540。
- `sensor_origin` 只用于指定的线性窗口或 `sensor_mode="window"`。后者先按主辅输出选档，再检查起点。传感器起点由主辅路共享。ISP 的 `isp_roi` 和 `crop` 均相对所选窗口。需要确定窗口大小时直接指定档名。全幅、HDR、无配套驱动或不匹配的 IQ 会拒绝偏移请求。旧固件仍能使用其支持的居中档。
- 传感器位置和 AIQ 在同一会话内固定。换位置时释放所有流，再重新初始化。C++ 可用 `Camera::get_sensor_origin()` 查询。内核拒绝运行中重定位，预热后再从 I²C 回读行列寄存器。
- 偏移时库核对全幅和中心窗的 IQ 二进制文件，再按目标位置从全幅重采样昼夜共 29 套、各 4 通道的 17×17 LSC 网格。使用临时目录交给 AIQ，准备完毕就清理。原始 IQ 保持不变。此操作补偿位置变化，不能替代实拍均匀光源和色卡标定。

### 2×2 合并的核验状态

GC2093 CSP V1.1（2020-10-12）第 4 页列有 2×2 binning。第 26～27、31～32 页公开的 `0x0009…0x0010` 和 `0x0191…0x0198` 是阵列与输出窗口。手册将 `0x0190` 标为 Win_mode，未给出合并开关与时序。[Rockchip](https://github.com/rockchip-linux/kernel/blob/develop-5.10/drivers/media/i2c/gc2093.c)、[K230](https://github.com/kendryte/k230_sdk/blob/main/src/big/mpp/kernel/sensor/src/gc2093_csi2_drv.c) 和 [OpenIPC](https://github.com/OpenIPC/sensors/blob/master/sigmastar/infinity6e/sensor_gc2093_mipi.c) 的公开表也未验证全幅合并到 960×540 的路径。

现有 540p120 使用四分之一有效面积。默认 960×540 和更小的输出继续由 ISP 从全幅输入缩放。后续验证需要适配 27 MHz、两通道 MIPI、RAW10 线性模式的 GC2093 寄存器序列。先核对全幅边界、相位、坏帧与帧时间戳，再在等照度、等曝光和等增益下比较 RAW 信号与噪声、细节和颜色。`scripts/bench_gc2093_linear.py` 测试现有基线，处理过的 Y 亮度不能单独证明感光提升。

### HDR 和翻转

`hdr=True` 始终沿用全幅 HDR 双曝光及原 IQ，强制线性小窗会报参数错误。保留原脚本的 `cam.set_flip(flip, mirror)`。第一项上下翻转，第二项左右镜像，两个 1 即旋转 180°。支持的 GC2093 路径由 ISP 完成，`flip_backend` 为 `isp`，其余保留 AIQ。90° 和 270° 仍用 `img.rotate(90)` 或 `img.rotate(270)`，需要 RGA。示例见 [hdr_flip.py](../examples/hdr_flip.py)。

原驱动上从 (0,0) 直接切到 (1,1) 有时只有上下翻转生效，两个传感器控制的回读均为 1。部分配套驱动在锁内合并写入 0x0017 的两个方向位。以下比对仅覆盖 ISP 路径。该路径已在原内核上做图像比对，传感器方向保持不变。偏心窗口实测左右镜像先于 ISP 裁切，上下翻转晚于裁切。相对未翻转传感器取景时，镜像后的横坐标用 `输入宽 - x - 窗宽`，纵坐标保持不变。居中窗口不受此影响。

原内核上，320、480、640 三种正方形主路配 16∶9、4∶3、1∶1 副路，以及宽屏或 4∶3 主路配方形副路，线性 → HDR → 线性共 15 组、480 对帧同步，RGA 中断增量为 0。GC2093 HDR 配置回读分别得到 0、5、0，HDR2 单独稳定取帧约 27.37 fps。动态范围、暗部噪声和高光细节需在可控光照复测。

### 高速档的验证边界

```python
with vg.Camera(640, 480, "nv21", sensor_mode="window") as cam:
    cam.skip(24)
    print(cam.capture_info())
    frame = cam.snapshot()
    blobs = frame.find_blobs([(60, 105, 120, 255, 50, 255)], erode_size=3, dilate_size=3)
```

**实板验证** 在 128 MiB RAM、CMA 66 MiB 的 VGAB002 样板上，四档实测约 104.97、125.96、119.97、89.97 fps。默认 640×360 与 1920×1080 双路同步采样，画面边缘与同帧全幅参考图对应。原驱动和缺少配套 IQ 时，`window` 自动回退，指定不支持的具体档名会失败。VGAB002 的 A/B 槽包含独立的应用内核。

- 保留 27 MHz 外部时钟、原始 PLL、行长、MIPI 和 Bayer 相位。按 1218 × 60 / VTS 计算标称帧率。方窗、480p、540p、720p 的 VTS 分别为 696、580、609、812，保留 8 行读出余量和 16 行曝光余量。更短曝光可能带来增益上升和噪点，视场损失无法由缩放恢复。
- 先在传感器源 pad 用 TRY 与 ACTIVE 协商并回读，再准备 AIQ。检查 SRGGB10、帧间隔、ISP 输入边界，在预热 8 帧后测 12 个连续间隔，仅接受 标称值 ±2% 且无坏帧或序号缺口。最后一个流释放时恢复全幅。详见 [Linux 传感器驱动说明](https://docs.kernel.org/userspace-api/media/drivers/camera-sensor.html)、[GC2093 寄存器说明](https://raw.githubusercontent.com/libc0607/gc2093_modes/main/hardware/GC2093_CSP_Datasheet_V1.1_20201012.pdf) 和 [其它平台的开窗参考](https://github.com/libc0607/gc2093_modes/blob/main/sensor_gc2093_mipi_24M.c)。其它平台使用 24 MHz，寄存器表不能直接套用。
- 全幅 `gc2093_SIDA209300461_60IRC_F20.bin` 的 SHA-256 为 `11c52e848ac0ee4ef41f883a1210cd1bbd9b80104106ae81d0a18121e6b3c681`。常规输出裁切不改变这份 IQ。四档在 `/etc/iqfiles/<档名>/` 各有独立同名 bin，程序按档核对 SHA-256。从全幅校准的中央区域双线性重采样 29 张、各 4 通道的 17×17 镜头阴影校正表，调整传感器尺寸及线性曝光余量。独立目录只放生成的 bin，避免同名 JSON 影响选择。几何重采样仍需用均匀光源和色卡做实测标定。

## DMA 与并行处理

采集优先用 [DMABUF 导入](https://docs.kernel.org/userspace-api/media/v4l/dmabuf.html)，从 Rockit 分配 MMZ 缓冲槽供 RKISP 直接写入。RVE 仅接受可验证的连续物理内存和匹配行跨度。导入失败时回退到 MMAP 和 [EXPBUF](https://docs.kernel.org/userspace-api/media/v4l/vidioc-expbuf.html)，需要时再复制。MPP 导入 DMA 文件描述符的副本，直接发送环形 JPEG 的一段或两段数据。参见 [Rockchip MPP 缓冲区接口](https://raw.githubusercontent.com/rockchip-linux/mpp/develop/inc/mpp_buffer.h)。

- `img.luma()` 给出共享 Y 数据的 Gray8 ImageBuffer，适合 `ive.threshold(img.luma(), 96)`。`luma_view()` 和 `yuv_planes()` 给出有真实行跨度的只读 NumPy 视图。后者的第二个数组形状为 `(高/2, 宽/2, 2)`，NV12 为 UV，NV21 为 VU。`img.data` 返回紧凑独立字节。需要改写图像时用 `copy()`。
- `img.to_dma()` 适合反复使用的静态输入。已是 DMA 的对象共享原存储，CPU 数据上传一次。`img.transform(320, 240, "bgr", roi=(80,60,480,360))` 尽量合并变换。YUV 缩放同时转 RGB/BGR 时默认保留色度边缘处理顺序，`fast=True` 才允许更激进的融合。
- IVE 灰度临时空间按算子申请，最多复用 3 个灰度结果槽。HSV 每工作线程复用 1 个输出槽。有视图、图传或模型继续持有时不会覆盖，池满会转换成独立结果。`ive.stats()` 查看灰度和色彩转换的直接传输、复制及池满计数。灰度和 HSV 的 `find_blobs` 支持奇数 ROI，按原图坐标返回结果。设置 `mode=0` 使用 HSV，色相允许跨 255/0。颜色 ROI 经硬件裁切时遵循偶数对齐。
- 默认 4 个相机槽。保存过多图像或视图会触发 `pressure_copies` 以保留可归还的采集缓冲区。要长期存档应主动复制所需部分。`cam.skip()` 预热不做颜色转换。`cam.sub(...)` 加 `cam.snapshots_sync(latest=True)` 会先核对序号和时间戳，再做颜色转换。超出 `max_drop` 预算就报错，避免错配。

```python
with vg.Camera(1280, 720, "yuv", isp_path="main") as cam:
    cam.sub(640, 360, "nv21", isp_path="self")
    cam.skip(20)
    preview, analysis = cam.snapshots_sync(latest=True)
    print(cam.capture_info(), cam.sub_capture_info())
```

**异步提交后保持源图像只读。** 图传和推理各有一个执行中任务、至多一个等待帧。队列忙时会用新帧替换等待帧，`superseded` 记录替换次数。释放 Python 变量是安全的，底层会继续持有需要的数据。要立刻在原图上画框时，两个消费者都使用 `copy=True`，或只在单独副本上绘制。

- `display.submit(frame)` 返回提交状态，`display.flush(timeout_ms=2000)` 等待发送完成，`display.stats()` 区分导入、暂存、替换与失败。`sent` 计到板端本地服务，主机轮询较慢时只得到最新帧。
- `pipe = model.pipeline()` 创建后台推理器。`pipe.submit(img, frame_id)` 传入递增帧号，`pipe.poll(timeout_ms=0)` 返回 `None` 或 `NPUResult`。读 `frame_id`、`detections`、`inference_us`、`latency_us` 区分原图、耗时和排队。只保留最新未读结果，`uncollected` 记录被覆盖的结果。`close()` 收完最后一项，仍可再 `poll()` 一次。C++ 的模型需比推理器活得久。
- `model.preprocess_info()` 报告 ROI、目标区域、上传、补边和 RGA 次数。常规裁切、缩放和颜色转换可以一次写进 RKNN 输入，奇数色度 ROI 先转 RGB 保护位置。形状变化时重新补边。需要逐帧精确叠框时使用同步推理，或保存独立副本按帧号配对。
- `LowLevelNPU.set_input_image` 在尺寸相同或只需补边时，直接将 NV12、NV21 或 BGR 写入目标张量。需要缩放的 YUV 仍按原顺序处理。可用 `fast=True` 合并缩放和转色，彩色边缘可能发生改变。外部可以映射输入张量，每次有边框都会重新填充。
- USB 端示例见 `examples/usb_inference_pipeline.py`，C++ 示例见 `examples/isp_ive_npu.cpp`。分别位于 Python 和 C++ SDK。示例文件与模型不放进固件的用户目录。模型和标签可从 [项目模型目录](https://github.com/yiex/visiong/tree/e57b9478f7b0eba24bc54ec0ebefc8627c948383/model/yolo11/coco80) 取得。

## 实时预览与模型示例

以下接口适用于 VisionG 1.3.1。可通过 `hasattr(vg, "Display")` 和 `hasattr(vg.IVE, "ncc_many")` 检查板上的能力。旧版 `DisplayUSB`、`DisplayUDP` 和 `IVE.ncc` 继续可用。

```python
import visiong as vg

with vg.Camera(640, 360, "yuv") as cam, vg.Display(latest=True) as display:
    cam.skip()
    while True:
        image = cam.snapshot_latest()
        if image.is_valid():
            image.draw_string(12, 18, "VisionG", color=(50, 255, 0))
            display.display(image)
```

`DisplayUSB.available()` 检查启动器交给进程的已连接套接字。普通命令行中的同号文件描述符不会触发 USB 图传。`Display()` 默认同步，USB 会话使用 JPEG，其他环境沿用 UDP 的 SSH 地址发现。`latest=True` 在 USB 路径上允许编码一帧、等待一帧，新图会替换等待中的旧图。采集端的 `snapshot_latest()` 也允许跳过积压的帧。逐帧分析或录像请使用 `snapshot()` 并单独保存结果。

提交后不要再改写那一帧 DMA 图像。需要复用同一画布时使用 `display.flush()` 等待，或创建 `Display(latest=True, copy=True)`。普通内存的图像在入队时自动复制。独占的 RGA 画布可以直接贴图、绘制 GUI 并交给编码器。BGR 外部缓冲区和带固定视图的共享画布继续隔离写入。NV12 文本会按内容、字号、线宽缓存最近 8 个短标签的游程，颜色和位置可变，缓存不持有帧。

### 模板与识别

- `ive.ncc_many(gray, templates)` 对同尺寸灰度模板逐个做 IVE NCC，按模板顺序返回分数列表。空列表返回空结果。模板可预先缩放并调用一次 `to_dma()`。只准备一遍输入帧，模板变动立即生效。不会因缓存而持有上一帧。
- 对 NV12/NV21 输入，`gray = frame.luma()` 共享亮度平面。完成匹配后调用 `frame.clear_chroma()` 原地把可见 UV 设为 128。亮度、行尾填充以及虚拟高度不受影响。再绘制彩色标注并发送即可。如果还需要原始颜色，请跳过此步或先复制。
- NanoTrack 在加载时检查三份模型的顺序、形状、特征图和类型，错误抛给调用者。模板仅在 `init` 更新，三组 RKNN 输入输出在跟踪器生命周期内复用。测试模型常驻 CMA 增加约 312 KiB，释放后恢复。大搜索窗口只采样需要的像素。使用样例 `model_head.rknn` 时，相同输入可能受上一次运行影响，因此单独管理并清零跟踪头工作内存。大小取自运行时查询，样例为 216960 字节。未改变通用 LowLevelNPU 和其他网络的工作内存策略。外部分配标志见 [Rockchip RKNN API](https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)。
- PPOCR 的检测预处理对 YUV 和等价的 RGB 输入优先使用 RGA。量化检测图使用查表和候选区域局部计分。面积较大的非竖排文字区域可仅生成识别网络采样所需的透视像素。极端形状保留 OpenCV 路径。硬件缩放会影响临界框、文字和置信度。要对 YUV 输入使用 CPU 缩放，可在调用推理前设置 `VISIONG_PPOCR_DET=cpu`。

### 在空闲板复测

在包含 `model` 子目录的目录运行。SDK 内附脚本，模型、字库、照片和测试程序不写入固件。也可设置 `VISIONG_MODEL_DIR` 指向原示例的模型根目录。跑完整套需要同时具备 MLSD large 和 tiny，单项可按需选择。

```sh
python3 -B scripts/bench_examples.py nano motion ocr misc
python3 -B scripts/bench_examples.py mlsd lpr yolo
python3 -B scripts/check_tracker_models.py
python3 -B scripts/check_ncc_many.py
python3 -B scripts/check_overlays.py
python3 -B scripts/check_preview_queue.py
```

`bench_examples.py` 除 motion 报告平均值外记录预热后单次调用的中位数、P95、样本数和结果摘要，计时不含图传。motion 使用中心已知的合成目标，输出静止、往返各 48 帧的中心误差。相同摘要仅表示这些测试输入的输出一致。空检测结果不能用于判断模型精度。对比其他版本时应使用同一组模型、时钟和测试脚本。`scripts/check_sampling.cpp` 在源码树内配合目标 OpenCV 编译，逐字节对照 192 组窗口与 80 组透视采样。

## 单板对照

以下数据来自同一块测试板。基线使用优化前的 USB 预览与图像处理流程。颜色测试的基线已启用灰度 DMA。

`CPU` 为 `time.process_time()` 的增量除以循环次数，包含进程的后台线程，不能直接当作端到端延迟。测量 RGA 和 RVE 中断增量时应停止其他占用设备的程序。

| 任务 | 基线 | 优化后 |
| --- | ---: | ---: |
| 640×480 NV12 采集，每帧 RGA 中断，CPU ms | 1，2.80 | 0，1.91 |
| 640×480 Gray8 采集，每帧 RGA 中断，CPU ms | 2，3.61 | 0，1.91 |
| 640×640 NV12 采集，每帧 RGA 中断，CPU ms | 1，3.14 | 0，1.89 |
| 640×480 BGR 采集，每帧 RGA 中断，CPU ms | 2，3.19 | 1，2.66 |
| 640×480 阈值、膨胀、腐蚀、直方图，总耗时 ms | 10.33 | 4.80 |
| 同上，临时 CMA KiB | 8,132 | 1,204 |
| 1280×720 同链路，总耗时 ms | 26.32 | 11.89 |
| 同上，临时 CMA KiB | 24,332 | 3,604 |
| 640×480 视频范围 NV21 → HSV，总耗时 ms | 4.90 | 1.05 |
| 640×480 视频范围 NV21 两组颜色阈值找色块，总耗时 ms | 13.72 | 5.93 |
| 1280×720 视频范围 NV21 找色块并分别做 3×3 开运算，总耗时 ms | 56.55 | 25.49 |
| 640×480 NV12 编码，CPU ms | 1.39 | 0.78 |
| 1280×720 NV12 编码，CPU ms | 3.11 | 1.35 |
| 640×640 NV12 写入 640×640 RGB 张量，总耗时 ms | 3.97 | 1.19 |
| 640×480 NV12 补边写入同一张量，总耗时 ms | 3.41 | 1.72 |

最后两行以相同的全范围颜色转换、分步写入张量为对照，低层接口每组重复 45 次。RGA 中断分别从 3 降为 1 和 2。用 `check_tensor_image.py` 比较 6 种尺寸、两种 YUV 色度顺序、RGB/BGR 和两种补边策略，默认路径 48 个组合的整块输入张量逐字节一致。

全范围输入单独对照，每种尺寸和操作各跑 24 次。640×480 时，NV12 软件交换 UV 并归一化再送入 RVE，HSV 总耗时 2.75 ms，CPU 1.89 ms。NV21 用两次硬件 LUT 后再转 HSV，总耗时 1.90 ms，CPU 0.42 ms。1280×720 的对应 CPU 时间从 4.60 ms 降到 0.46 ms。两种输入的 HSV 输出和色块结果一致。

灰度合成图的 640 和 1280 宽结果 CRC32 分别为 `bb4a543d` 和 `6f79c829`。同曝光的 NV12/NV21 交换色度顺序后逐字节比对，主、副路互换后也一致。用合成色块复测 RGA 的 BGR、MPP 的 JPEG、IVE 的 HSV 和固定模型的检测结果，避免黑暗画面掩盖颜色错序。

| 同时运行的工作 | 板端处理 fps | PC 实际解码帧数 | PC fps | 检测次数/秒 |
| --- | ---: | ---: | ---: | ---: |
| 640×480 同步 YOLO11n + 预览 | 10.31 | 90 / 90 | 10.33 | 10.31 |
| 640×480 异步 YOLO11n + 预览 + 每帧阈值与直方图 | 59.96 | 1,756 / 1,800 | 58.51 | 9.99 |
| 1280×720 预览 + 640×360 同步副路分析 | 59.95 | 1,170 / 1,200 | 58.48 | 9.69 |
| 1280×720 全幅预览 + 右下角 640×640 独立 ISP 输出、RVE 和 YOLO11n | 59.95 | 894 / 900 | 59.66 | 9.53 |
| 640×480 全范围 NV21 预览 + 两组颜色阈值与开运算 + YOLO11n | 59.92 | 1,170 / 1,200 | 58.53 | 9.29 |

USB 测试经 VGP1 取帧，PC 对每张收到的 JPEG 解码并核对尺寸。板端和主机计数不同，主机允许跳过旧帧。异步 1,800 帧中完成了 302 次推理，替换了 1,498 个等待任务，统计检测率时排除结束排空时间。相机、编码器输入和推理排队没有整帧复制。板端预热后每 120 帧采样，CMA 16,436 KiB、RSS 22,204 KiB、文件描述符 78 个保持不变。暗场的 JPEG 大小、轮廓数量和检测候选数与白天有差别，以上数据不能推断高细节场景的传输上限。

### NPU 时钟与正确性

样机在原 700 MHz 下，固定非空输入逐字节核对不变，YOLO11n 和 YOLOv5n 的原始张量重复 24 次均出现了 24 种校验值。420 MHz 与 297 MHz 的结果相同且可重复。测试板设备树选择 420 MHz，未改电压。单板时钟和时钟源一起变化，尚无法区分板级供电、布线、芯片及其它因素。原内核的可选稳压器指针为空，读取电压诊断节点曾引发一次内核异常，配套内核已加入空指针检查。不要在未修补的系统上读取该电压节点。驱动、内核和 IQ 文件由板级固件单独提供。

## 复测

将 Python SDK 的 `scripts` 目录复制到测试板。使用独立目录安装时，将该目录加入 `PYTHONPATH`。未启用传感器小窗的固件应省略 `--window`。图传测试通过 VigIDE 运行，普通板端终端没有预览套接字。

```sh
cd /root
export LD_PRELOAD=/usr/lib/vg_aiq_sched.so
python3 -B scripts/check_camera_ae.py
python3 -B scripts/check_camera_range.py
python3 -B scripts/check_sensor_modes.py --window
python3 -B scripts/bench_gc2093_linear.py
python3 -B scripts/check_gc2093_hdr.py
python3 -B scripts/check_isp_pair.py
python3 -B scripts/check_isp_roi.py
python3 -B scripts/check_camera_sync.py
python3 -B scripts/check_camera_queue.py
python3 -B scripts/check_frame_views.py
python3 -B scripts/check_dma_upload.py
python3 -B scripts/check_camera_mpp.py
python3 -B scripts/check_ive_chain.py 640x480 1280x720
python3 -B scripts/check_camera_ive.py 1280x720:yuv:main
python3 -B scripts/check_ive_threads.py
python3 -B scripts/check_ive_color.py
python3 -B scripts/check_blob_masks.py
VG_COLOR_FULL=1 python3 -B scripts/bench_ive_color.py 640x480 1280x720
VISIONG_ISP_CROP=required VG_BENCH_N=180 python3 -B scripts/bench_camera_isp.py 640x480 640x640:gray 640x480:nv21
python3 -B scripts/check_tensor_image.py yolo11n_coco80_640.rknn
VG_REPEAT_N=32 python3 -B scripts/check_rknn_repeat.py yolo11n_coco80_640.rknn --pattern --require-stable
```

`--pattern` 只需模型，不需图片。固定输入 CRC32 为 `a50aa5f0`。本板 420 MHz 下 YOLO11n 输出 `5f64964c`、YOLOv5n 输出 `f6e79cac`，各 32 轮相同。改变模型文件、运行库或量化参数后应重新建立参考。相机和传输脚本只记录统计，不保存实拍画面。

| 环境变量 | 默认及对照用途 |
| --- | --- |
| `VISIONG_ISP_CROP` | 默认先尝试 ISP。`required` 禁止退回后裁切，`0` 强制旧的后处理几何 |
| `VISIONG_CAMERA_DMA` | `auto` 依次尝试导入、导出和 CPU 回退。`import` 要求导入，`export` 跳过导入，`0` 强制 CPU 复制 |
| `VISIONG_CAMERA_BUFFERS` | 默认请求 4 个，接受 3～8，实际个数看 `capture_info()` |
| `VISIONG_CAMERA_RANGE` | 默认按驱动，未标记时沿用视频范围。`full` 或 `limited` 强制指定 NV12/NV21 的转换范围 |
| `VISIONG_IVE_DMA=0` | 在创建该线程的 IVE 实例前设置，回到暂存方式 |
| `VISIONG_MPP_DMA=0` | 在创建编码通道前设置，回到输入复制 |
| `VISIONG_GC2093_IQ_720P`、`VISIONG_GC2093_IQ_540P`、`VISIONG_GC2093_IQ_480P`、`VISIONG_GC2093_IQ_640X640` | 可覆盖独立的开窗 IQ 目录，仍校验文件名、匹配哈希及无同名 JSON |

### 内核兼容性验证

- 用备用卡启动，检查 `/usr/share/visiong/visiong-build.txt`、`/proc/rknpu/freq` 和五份 IQ 的 SHA-256。先核对原视野 1080p60，再测 `--window`。既要看到四档实际选中，也要有连续时间戳和真实帧率。
- 明亮场景固定机位，用分辨率卡、色卡、均匀白墙和移动目标对照全幅与开窗。只比较相同视角区域。记录曝光、增益、中心和四角亮度、细节与运动拖影。换室内灯光后再看条纹和帧率。
- 如果出现丢帧、视野变窄、色偏或细节损失，请用 `sensor_mode="full"` 复核。
