<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# 用图片和视频复现测试

在支持素材输入的 VisionG USB 固件上，连接原版 VigIDE 的 USB 会话，打开图传，在工具条选择 **素材**。也可在命令面板搜索 **VigIDE** 和 **素材**。选择本机图片或视频，设定画面范围、输出尺寸和时间范围，在素材面板启动脚本。常规运行按钮和 F5 仍然打开真实摄像头。这个功能需要支持 `media=1` 的正常 USB 会话。SSH、恢复模式和较早的固件没有这条输入通道。

## 现有相机项目

从素材面板运行当前 Python 文件时，脚本中的 `vg.Camera(w, h, format=...)` 从电脑接收画面，通常不用改循环。尺寸选“跟随脚本”，避免控件坐标和预设 ROI 错位。指定尺寸会覆盖脚本请求，应用可从 `frame.width` 和 `frame.height` 读取实际值。

```python
import visiong as vg

with vg.Camera(320, 240) as cam, vg.Display() as screen:
    while True:
        frame = cam.snapshot()
        screen.display(frame)
```

- `snapshot()` 和 `snapshot_latest()` 都逐帧读取，`skip()` 不消耗素材。片尾相机循环通过 `SystemExit(0)` 正常退出，`with` 和 `finally` 会清理资源。需要在片尾继续处理时使用下方的 `vg.Media()`。
- 只模拟一路图像输入，不提供 ISP 调参、HDR、主辅路同步或硬件传感器状态。相机预热和自动曝光不参与此测试。原生相机程序仍用 F5 运行。
- 使用 `GUI.screen()` 的项目仍可在图传画面中模拟触摸。控件在脚本收到帧时更新，暂停后可单步验证按下和松开。参见 [带触摸的姿态测试](../examples/media_touch.py)。

## 严格逐帧测试

```python
import visiong as vg

model = vg.NPU("yolo11_pose", "model/yolo11/pose/yolo11n-pose_320.rknn", box=0.35)
with vg.Media() as source, vg.Display() as screen:
    for frame in source:
        people = model.infer(frame, draw=True)
        screen.display(frame)
        print(source.index, source.timestamp_ms, len(people))
```

`vg.Media.available()` 判断是否从素材面板启动。`vg.Media(width, height, format)` 支持 yuv（NV12）、nv21、bgr、rgb、gray、rgb565。默认使用 NV12。宽高均省略且插件也选择自动时，保留原比例，最长边最大 640。每张图最多 2,073,600 像素，单边 2 至 4096，YUV 两边必须为偶数。竖屏 9∶16 可直接选择 180×320 或 360×640。姿态模型输入是正方形，库会按比例留边。

- 图像源按请求发送。每读一帧，电脑才发送一张图。播放时钟采用原始视频的显示时间戳。处理过慢时会延长播放时间，输入端不跳帧。实际显示还受到图传端刷新和最新帧策略影响。要核对处理完整性，请使用脚本中的计数。
- `source.index` 是本次运行中从零起算的发送序号。`timestamp_us`、`timestamp_ms` 表示素材时间。循环和跳转会改变时间位置。图片默认只发一次，可开启循环保持画面。时间选区包含起点，不含终点。
- 裁切在电脑端先执行，之后按比例留边、居中铺满或拉伸到目标尺寸。只发送像素与时间戳，板端无需安装解码器、读取音频或保存视频。输入与图传、虚拟触摸、命令通道互相独立，共享 USB 带宽。较大分辨率和 RGB 输入会增加传输时间。
- 电脑端使用随插件提供的 Windows x64 解码器，支持常用 MP4、AVI、FLV、MOV、MKV、WebM 和带初始化段的 M4S。实际可用性取决于容器和编码。加密、缺少初始化段或损坏的分片不能独立播放。
