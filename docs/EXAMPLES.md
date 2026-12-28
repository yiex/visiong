<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# VisionG 示例索引

将 `visiong.py` 和 `_visiong.so` 一起安装到开发板。示例位于发行包的 `examples` 目录，也可在[源码仓库](https://github.com/yiex/visiong/tree/main/examples)浏览。没有摄像头时，先运行下面的程序。

```sh
python3 examples/blobs_offline.py
```

结果中的矩形应为 `(50, 30, 24, 40)`。四个数依次表示左上角横坐标、纵坐标、宽和高。这个例子使用单像素步长，`pixels` 按轮廓面积计算，实心矩形的返回值为 `23 × 39 = 897`。

## 采集、图传与传统视觉

带预览的示例可从 VigIDE 启动和停止。`vg.Display()` 自动选择可用的 USB 或 UDP 通道。使用 `vg.Media()` 的程序需从 VigIDE 的[素材输入](MEDIA_INPUT.md)启动，图片和视频由电脑解码。桌面端可提前完成裁切和缩放。

| Python 示例 | 用法 |
| --- | --- |
| [blobs_offline.py](../examples/blobs_offline.py) | 固定灰度图，无需相机、显示器和模型 |
| [find_blobs.py](../examples/find_blobs.py) | 跟踪最大的蓝色色块。颜色不匹配时调整代码开头的 HSV 阈值 |
| [media_blobs.py](../examples/media_blobs.py) | 用相同素材反复测亮区位置，输出帧号、毫秒时间和矩形 |
| [qrcodes.py](../examples/qrcodes.py) | 标出二维码边界，输出新出现的内容 |
| [apriltags.py](../examples/apriltags.py) | 标出 tag36h11 的编号与中心 |
| [usb_preview.py](../examples/usb_preview.py) · [isp_preview.py](../examples/isp_preview.py) | USB 预览、帧率和曝光统计 |
| [hdr_flip.py](../examples/hdr_flip.py) | 支持 HDR 的相机上验证翻转及同步主副流 |
| [ive_ncc.py](../examples/ive_ncc.py) | 固定机位比较相似度。默认以启动后的一帧为参考，也可在 `templates` 放置最多 8 张图片 |
| [ive_lk_tracker.py](../examples/ive_lk_tracker.py) | 将有序图片文件名作为命令行参数，跟踪特征点 |

## 推理与跟踪

模型单独部署。默认从当前工作目录的 `model` 读取。保留[模型目录](https://github.com/yiex/visiong/tree/main/model)中的子目录结构。下表中的路径相对于 `model`。姿态和分割模型的获取方式见 [YOLO11 转换指南](YOLO11_RV1106.md)。

| Python 示例 | 输入与资源 |
| --- | --- |
| [yolo_detect.py](../examples/yolo_detect.py) | COCO 检测。默认使用 `yolo11/coco80` 下的 640 模型和标签，切换到 `yolov5` 时使用 `yolov5/coco80` 下的 YOLOv5n |
| [yolo11_pose.py](../examples/yolo11_pose.py) · [yolo11_seg.py](../examples/yolo11_seg.py) | 人体关键点和实例掩膜。默认使用 320 输入，可切换到配套的 640 模型 |
| [media_pose.py](../examples/media_pose.py) · [media_touch.py](../examples/media_touch.py) | 用素材做姿态推理和触摸交互 |
| [mlsd.py](../examples/mlsd.py) | `mlsd/mlsd_320_tiny.rknn`，按置信度和长度筛选线段 |
| [lprnet.py](../examples/lprnet.py) | `lprnet/lprnet.rknn`，使用已裁到车牌区域的图片或视频，结果在终端显示 |
| [ppocr.py](../examples/ppocr.py) | `ppocr` 下的 v3 检测、v4 识别模型、v1 字典及 `heiti_ppocr.ttf` |
| [nanotrack.py](../examples/nanotrack.py) | `nanotrack` 下的三个模型，拖框初始化单目标跟踪，点“重选”换目标 |
| [usb_inference_pipeline.py](../examples/usb_inference_pipeline.py) | USB 预览、IVE 和异步推理并行。把 YOLO11n 检测模型和标签放在运行目录 |
| [npu_clock.py](../examples/npu_clock.py) | 运行前先阅读[频率测试条件](NPU_CLOCK.md)，需要配套服务 |

## 触屏

[触屏指南](GUI_TOUCH.md)介绍了实体触屏和 VigIDE 虚拟触摸。可从 [gui_simple.py](../examples/gui_simple.py) 开始，再试 [gui_input.py](../examples/gui_input.py) 的键盘和表单、[gui_widgets.py](../examples/gui_widgets.py) 的控件布局，以及 [gui_vision.py](../examples/gui_vision.py) 的选点与框选。使用模型的页面见 [gui_inference.py](../examples/gui_inference.py) 和 [gui_npu.py](../examples/gui_npu.py)。

## C++

C++ 包提供 [blobs_offline.cpp](../examples/blobs_offline.cpp) 和 [isp_ive_npu.cpp](../examples/isp_ive_npu.cpp)。第一个程序生成与 Python 示例相同的灰度图。第二个程序接收两个参数，依次为 YOLO11 检测模型和标签文件。

裁剪构建只包含启用组件对应的示例。可查看发行包根目录的 `VISIONG_COMPONENTS.txt` 确认 IVE、NPU 和 GUI 是否可用。
