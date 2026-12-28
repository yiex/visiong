<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# USB 逐帧预览

在 VigIDE 里直接使用 `vg.GUI.screen()` 即可同时接收虚拟触摸和发送预览。运行[视觉调试](../examples/gui_vision.py)可在预览中框选和点选，读取原图坐标与亮度直方图。详见[触屏接口](GUI_TOUCH.md)。

在 VigIDE 中按原来的方式运行和停止脚本。USB 版本只需将显示对象换为 `vg.DisplayUSB()`，保留原来的 `display.display(img)` 和处理循环。不需要处理退出命令。旧版 RNDIS + SSH 仍使用 `DisplayUDP`，保留原有的 IP 和端口参数。

```python
import visiong as vg

camera = vg.Camera(640, 480, "yuv")
display = vg.DisplayUSB(jpeg_quality=75)

while True:
    img = camera.snapshot()
    display.display(img)
```

构造和 `init(jpeg_quality=75, mpp_channel=-1)` 使用相同的参数。`release()` 释放资源，`is_initialized()` 查询连接，`get_mpp_channel()` 返回编码通道。首版的 `quality`、`show()`、`close()` 和 `send_jpeg()` 仍可用。仅在应用需要接收自定义指令时调用 `vg.read_command()`。普通终端没有图像通道，USB 显示对象应在 VigIDE 运行脚本或板端自启动脚本中创建。

## 异步预览

在对延迟敏感的程序里可以用 `cam.snapshot_latest()` 配合 `display.submit(img)`。后台最多等待一帧，较新的图像会替换等待帧。提交后不要修改正在使用的 DMA 图像。如果脚本需要继续绘制，使用 `display.submit(img, copy=True)` 或等待 `display.flush()` 返回成功。同步调用 `display.display(img)` 仍可用。

`display.stats()` 提供已发送帧数、被替换帧数、排队复制、DMA 导入和编码暂存次数。主机读取最新图像，解码帧数可能小于板端发送数。参阅 [带采集和曝光统计的示例](../examples/isp_preview.py) 和 [并行推理](HW_ACCEL_RV1106.md)。

## C++

使用 `visiong/modules/DisplayUSB.h` 和 `libvisiong`，通过 `DisplayUSB display(75);` 创建对象，并使用 `display.display(img);`。代码示例见 [usb_preview.py](../examples/usb_preview.py)。


## 板内接口

服务给脚本传入已连接的 Unix 流套接字，描述符由环境变量 `VGP_FD` 指定。每帧依次发送小端 32 位的 JPEG 长度、宽度、高度和 JPEG 数据。服务添加帧号与时戳，按 VGP1 协议向主机提供最新一帧。命令通过标准输入传递，日志走标准输出和错误输出。原有 UDP API 和网络传输方式保持兼容。
