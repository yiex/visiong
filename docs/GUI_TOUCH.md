<!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
# VisionG 触屏界面

在 VigIDE 的编辑器里运行 [最小例子](../examples/gui_simple.py)，直接点图传画面即可。在板上独立运行时，同一个脚本可以使用液晶屏和触控芯片。下面是 RV1106 实际绘制的 320×240 画面。

![深色相机设置](images/touch-demo-dark.png) ![浅色相机设置](images/touch-demo-light.png)

## 从一页开始

```python
import visiong as vg

with vg.GUI.screen() as ui:
    while True:
        with ui.frame(title="图像设置", action="退出"):
            if ui.action:
                break
            mirror = ui.switch("水平镜像", default=True)
            gain = ui.slider("增益", min=1, max=16, default=4)
            if ui.button("应用", primary=True):
                print(mirror, gain)
                ui.toast("已应用")
```

- `screen()` 打开显示设备和输入设备，离开代码块时释放自己创建的资源。默认画布 320×240，每秒最多更新 60 次，`fps=0` 取消限速。
- `frame()` 读取一次输入。块内每个控件占一行，离开块时统一绘制并显示。按下后移出按钮不会触发，短按在抬起时触发一次。脚本可以直接用 `break` 退出。
- `default=` 只提供初值。框架记住之后的选择。要交给程序管理时，传入当前值并接收返回值，例如 `gain = ui.slider("增益", gain, 1, 16)`。
- 需要立即写入硬件时使用 `on_change=cam.set_brightness`。只有数值变化才调用一次。恢复默认设置时，用 `ui.reset()` 清掉本页的控件记忆，同时由应用恢复硬件设置。
- 默认按页面和标签区分状态。标题含帧率、计数等变化的文字时指定固定的 `page="camera"`。同页重复的输入控件要用不同的 `key`。默认状态上限为 256，优先保留改过的值。可用 `vg.GUI.screen(state_limit=512)` 调整容量，允许 1 到 16384 项。超出容量后先淘汰未编辑项，全部已改过时按最近修改顺序淘汰最早一项。重要配置请保存在应用中。

## 仪表、手势和样式

运行 [gui_widgets.py](../examples/gui_widgets.py) 可以体验仪表盘、摇杆和外观页。示例用模拟数据，切换页面不会写硬件。要测试本机时钟，请用 [NPU 调频页](../examples/gui_npu.py)，操作见 [逐板测试说明](NPU_CLOCK.md)。

![带曲线和仪表盘的概览](images/touch-overview.png)
![虚拟摇杆和步进器](images/touch-pad.png)
![浅色主题选择](images/touch-style.png)
![320×240 暖色界面](images/touch-home-sand.png)

```python
with vg.GUI.screen(theme="ocean", gap=4, font_size=18) as ui:
    while True:
        with ui.frame(title="测试台", action="退出"):
            if ui.action:
                break
            page = ui.nav(["数据", "调节"], icons=["chart", "settings"])
            if page == 0:
                ui.row((2, 1), height=115)
                ui.chart("采样", [12, 14, 13, 18, 16, 15], unit=" ms")
                ui.gauge("进度", 65, unit="%")
            else:
                gain = ui.stepper("增益", min=1, max=16, default=4)
                mode = ui.select("模式", ["照片", "录像", "延时"])
```

| 写法 | 交互与返回值 |
| --- | --- |
| `ui.nav(["实时", "设置"], icons=["home", "settings"])` | 每帧第一个控件，固定在底部，支持 2 到 6 项，可省略图标。点选抬起时返回从 0 开始的索引 |
| `ui.row((2, 1), height=100)` | 接下来两个控件按 2 比 1 分配宽度，高度为像素。省略高度时同一行沿用首个控件的高度 |
| `ui.section("相机", "3 项")` | 分区标题和右侧补充信息。无参数时画分隔线 |
| `ui.badge("已连接", "success", icon="check")` | 带语义颜色的小标签 |
| `ui.tile("拍照", "全幅", icon="camera", selected=True)` | 大面积触摸入口。点选抬起时返回 True，选中效果由 selected 指定 |
| `ui.item("模型", "Pose", icon="chip")` | 右侧带箭头的可点行。用 if 处理点击 |
| `ui.metric("速度", 52, "fps", icon="pulse")` | 大数字和单位的卡片 |
| `ui.gauge("占用", 37, max=100, unit="%")` | 数值仪表，弧长限制在最小和最大值之间 |
| `ui.chart("延迟", ms, history=48, unit=" ms")` | 每帧把数字追加到历史。也可直接传一组数。设 `bars=True` 显示柱状图。可选 min、max 固定坐标范围 |
| `ui.stepper("阈值", min=0, max=1, step=0.05)` | 点减号或加号调一格，长按重复，达到边界自动禁用。支持 default、unit 和 on_change |
| `ui.select("分辨率", ["320", "640"])` | 打开可滚动选项页，**返回选中文字**。选项转字符串后必须互不重复 |
| `ui.color(on_change=lambda c: ui.configure(accent=c))` | 返回 RGB 三元组。可传 1 到 12 个不重复的 colors，支持 `"#1f87ff"`、`0x1f87ff`、`(31,135,255)` |
| `x, y = ui.joystick(deadzone=0.08)` | 右和上为正，向量长度不超过 1。按住才有输出，释放、取消或多指时回零，拖动不带动页面滚动 |
| `ui.button("移除", style="danger", confirm="确认移除当前记录？")` | 确认后下一帧只返回一次 True。取消、切页、删除或禁用按钮都会放弃确认 |

![列表](images/touch-theme.png)
![确认对话框](images/touch-confirm.png)

用 `ui.configure(theme="plum", accent="#f2ac68", margin=8, gap=4, radius=12)` 调整整页。主题、间距、外边距和圆角支持在创建时设置，帧内更改从下一帧生效。主题有 dark、light、ocean、plum、sand。自选强调色保留在主按钮上，在过亮或过暗背景上会自动调整小字对比度。传 `accent=None` 恢复主题色。组件 `tone` 可用 accent、info、success、warning、danger、violet、text、muted。

- margin 范围 0 到 48，gap 范围 0 到 24，radius 范围 0 到 32，均为整数，随布局比例缩放。`scale=0` 自动根据尺寸布局，也可设 0.65 到 2.5。创建时 `font_size=0` 自动选字号，可指定 12 到 40 像素。要在 480×320 放更多控件可用 `scale=1, font_size=19`。小屏使用较大的字号时建议减少列数。
- 各页面的状态按 page 和 key 区分。导航只返回索引，不会替程序切换 page。页面上两个相同名称的控件可用不同 key。把摇杆用于执行器时，程序退出、失联等情况还需在应用端停止执行器。
- 对话框和选择页会隔离下层点击。确认消息建议简短，支持一个换行。过长的文本按完整 UTF-8 字符截断。
- 图标还支持 chip、cpu、pulse、thermometer、power、sun、moon、palette、chart、timer、target、home、bolt、wifi、folder、eye、lock、trash、pause、refresh、person 和 warning，无需另装图标字库。

## 画面选区与调参

![取景框](images/touch-vision.png) ![选区的亮度分布](images/touch-histogram.png)

上面两张是 RV1106 直接绘制的界面。这里用可重复生成的图案演示坐标，运行示例会打开相机。

[视觉调试示例](../examples/gui_vision.py) 把 640×360 相机帧放进 320×240 触屏界面。拖出矩形后切到“亮度”看选区直方图，点“恢复整图”可清除选区。使用 VigIDE 时，鼠标和虚拟触摸复用同一套逻辑。

```python
import visiong as vg

box = None
with vg.Camera(640, 360, format="bgr") as cam, vg.GUI.screen(fps=30) as ui:
    while True:
        image = cam.snapshot_latest()
        with ui.frame(title="区域亮度", action="退出"):
            if ui.action:
                break
            hit = ui.image(image, select="roi", rect=(0, 44, 320, 108))
            if hit:
                box = hit
            counts = ui.histogram(image, roi=box, stride=4,
                                  rect=(8, 156, 304, 80))
```

| 任务 | 调用与返回值 |
| --- | --- |
| 原尺寸画布框选 | `box = ui.roi(min_size=4)`，松手时返回一次 `(x, y, w, h)`，其余帧为 `None`。拖动方向不限，含首尾像素 |
| 画布取点 | `xy = ui.point()`，轻触后返回一次 `(x, y)`。左上角为原点，向右、向下为正 |
| 显示并选点 | `xy = ui.image(image, select="point")` 返回**原图坐标**。只显示时省略 `select`。框选用 `select="roi"` |
| 两个阈值 | `lo, hi = ui.range_slider("亮度", 0, 255, default=(40, 180))`。支持 `step`，端点不会交叉，重合时向两边拖开 |
| 分布与均值 | `counts = ui.histogram(image, bins=32, channel="luma")`。返回各区间的像素数，图表右上显示均值 |

- `ui.point()` 和 `ui.roi()` 可叠加到 `ui.frame(image, overlay=True)` 上，默认覆盖标题和底栏之间的画布，不占排版行。指定 `rect` 只限制命中区域，返回值仍以画布左上角为原点。优先响应的按钮应先绘制。单次手势只交给一个控件。可以给不同区域分配不同的 `key`。
- `ui.image()` 支持 BGR、RGB、RGBA8888 和灰度图。`fit="contain"` 等比例完整显示，黑边不参与选点。`"cover"` 居中裁切，`"stretch"` 拉伸。坐标映射与实际显示使用相同的像素中心，框选边界向外取整。`min_size` 的单位是画布像素。在拖动中途改变显示区域或原图映射会取消这次选择。选中时也可以用 `on_select` 接收结果。
- 缩略图使用最近邻采样。原图存储保留到本帧提交或取消，期间不要修改源像素。即使图像对象相同，可见图像区域也会重绘。需要直接叠字时仍可使用 `ui.frame(image, overlay=True)`。
- 直方图的 `channel` 可取 `luma`、`r`、`g`、`b`，分为 2 到 192 个等宽区间。亮度按 `(77*R + 150*G + 29*B + 128) >> 8` 计算，忽略透明度。`stride=1` 全量统计，`stride=4` 在横纵方向都按 4 个像素采一次。`roi` 使用原图坐标，不能超出图像。需要精确计数时保留默认步长。

## 常用触屏控件

![调整上下限](images/touch-ranges.png) ![缩略图浏览](images/touch-gallery.png)

```python
if ui.collapse("高级设置"):
    show = ui.checkbox("显示检测框", default=True)
    mode = ui.radio(["自动", "室内", "室外"])
    lo, hi = ui.range_slider("置信度", 0, 1, step=0.05, default=(0.35, 0.85))
```

| 调用 | 约定 |
| --- | --- |
| `ui.checkbox("保存原图")` | 返回 `bool`，整行都可以点击 |
| `ui.radio(["自动", "手动"])` | 1 到 16 项，返回从 0 开始的选中索引 |
| `ui.collapse("更多")` | 展开时返回 `True`。直接用 `if` 控制子项是否绘制 |
| `ui.wheel(["320", "640", "960"])` | 1 到 256 项。上下拖动或点相邻行，返回从 0 开始的索引 |
| `dx, dy = ui.dpad()` | 右和上为正，每轴只取 -1、0、1。松手、取消或多指时回中。驱动硬件时，程序退出与离开页面的停机逻辑仍由应用负责 |
| `ui.text("等待识别", max_lines=3)` | 中英文自动换行，超过行数显示省略号。每次最多 16 KiB、64 行 |
| `ui.log(lines, rows=4, offset=0)` | 从末尾取最近几条，最多 32 行，每条取前 1024 个字符。可传 `deque(maxlen=64)` 限制应用端历史 |
| `ui.spinner("正在加载")` | 按单调时间刷新，依赖帧循环持续运行，不创建线程 |
| `path = ui.file_picker("模型", "/root", suffixes=".rknn")` | 仅点开时读取单个目录，忽略隐藏文件、目录和符号链接。每次最多检查 4096 项，显示 256 个匹配文件。选择后返回一次路径，未选择为 `None`。不打开文件，使用前由应用处理文件变化 |

## 长列表和缩略图

```python
class Records:
    def __len__(self):
        return 100000

    def __getitem__(self, i):
        return f"样本 {i:05d}", f"{11 + i % 17} ms", "gallery"


records = Records()
# 放到 ui.frame() 里面
index = ui.list(records)
if index is not None:  # 第一项的索引为 0
    ui.toast(f"选中第 {index + 1} 行")
```

`ui.list(items)` 和 `ui.gallery(images, columns=3, height=80)` 共享页面滚动，只按索引读取可见行。两者都返回点击索引或 `None`，也都可以传 `on_select`。副作用应放进回调，数据源的 `__getitem__` 只负责取数据。

- 列表项可以是文字、`(标题, 详情)` 或 `(标题, 详情, 图标)`。图库接收 `ImageBuffer` 序列，建议提前生成小图或使用有上限的缩略图缓存。每帧可见图像合计最多 128 张，含其他 `ui.image()`。替换相册时换用不同的 `key`。
- 控件会占用整行，直接用 `height` 指定行高。图库可设 1 到 12 列，列宽至少 12 像素。虚拟内容累计高度上限为 16,777,215 像素。列表不要求将全部记录复制到内存，耗时的数据读取和解码建议放到帧循环外。
- 默认保留最近 16 个有滚动位置的页面，页面标识最长 256 个 UTF-8 字节。返回上一页时复用偏移。切换数据集且需要回到顶部时调用 `ui.reset(page)`，这也会清空该页的控件记忆。

## 刷新和内存

`ui.frame()` 默认复用 GUI 私有画布。内容不变时跳过像素写入。内容改变时对比新旧绘制指令，只在变化范围重绘。指令结构变化或超过缓存预算时回到整帧重绘。相机图像、调用方传入的图像和 `overlay=True` 每帧都会绘制，以免把上一张图当成当前背景。需要固定每帧输出时可传 `cache=False`。

- 按键轮询与画面刷新分开，静止不影响输入。VigIDE 预览静止时约每半秒补发一帧，方便后加入的预览窗口。物理屏静止时不重复提交。更新同一块画布前等待前一帧 USB 编码任务用完它。
- 不为前后帧比较分配第二张整屏图。旧指令缓存上限 24 KiB。默认动态字形共享一份只读字体映射，三种字号合计最多 512 个字形，像素遮罩合计至多 128 KiB。自定义预烘焙字库另计。最多保存 8 组曲线，每组 2 到 192 个点。点列由调用方提供时不会再建历史。
- `ui.stats()` 的 `states` 是已记录的控件总数，`edits` 是其中改过的项数，`state_evictions` 是已编辑项被淘汰的累计次数。
- `ui.stats()` 可读累计帧数 frames、重绘 rendered、跳过 skipped、局部重绘 partial、提交 sent，以及最后一帧的 pixels、render_us、command_bytes。render_us 只计原生提交绘制，不含 Python 排版、USB 传输或屏幕耗时。cache_bytes 和 glyph_bytes 分别统计已保留的指令空间和字形像素字节数，不代表整个进程的内存。

## 输入文字和数值

![识别设置](images/touch-entry.png) ![字母键盘](images/touch-azkeys.png) ![数字键盘](images/touch-numbers.png)

```python
with ui.frame(title="识别设置"):
    name = ui.input("相册名称", default="Photo", max_length=16)
    score = ui.number("阈值", min=0, max=1, default=0.35, decimals=2)
    save = ui.switch("保存图片", default=True)
    if ui.button("应用", primary=True):
        print(name, score, save)
```

点输入框时会选中现有内容。首个新字符替换原值，确认后在下一帧返回新值。点叉号或切换页面会放弃草稿。按住退格可以清空。编辑期间下方的按钮、页面返回和滑动事件都不会触发。

- `input` 可显示 UTF-8 字符。屏上键盘提供英文字母、数字、空格与常用符号，当前没有中文输入法。默认最多 32 个字符，可设 1 到 128。
- `number` 默认返回整数。设置 `decimals=1` 到 `6` 时返回指定精度的浮点数。超出范围、空值或单独一个负号都无法确认。适合少于 13 位整数部分的控件值。
- 键盘要求画布宽、高均至少 160 像素。推荐 320×240 或 240×320 起。完整示例见 [gui_input.py](../examples/gui_input.py)。

## 排版和手势

| 写法 | 作用 |
| --- | --- |
| `ui.row(2)` | 接下来的两个控件左右排列，之后自动回到一列。可选 `height=` 指定像素高度 |
| `ui.tabs(["原图", "姿态", "分割"])` | 返回从 0 开始的选中项，适合同级切换 |
| `ui.label("等待相机", "center")` | 支持 left、center、right 和 `muted=True` |
| `ui.button("保存", icon="save", primary=True)` | 支持 `enabled=False`。样式有 normal、primary、quiet、danger、glass、shutter |
| `ui.switch("镜像")` | 点击整行切换。返回布尔值，省略初始值时自动记住选择 |
| `ui.slider("亮度", min=0, max=255, default=128)` | 横拖相对调节，点轨道定位。上下滑动用于滚动页面 |
| `ui.progress(35)` | 高层面板中显示只读进度条，默认最大值 100 |
| `ui.toast("完成", 0.8)` | 短暂提示，不阻塞主循环 |
| `ui.set_theme("light")` | 可切换五套主题。在帧内切换于下一帧生效 |
| `ui.back`、`ui.action` | 配合 `ui.frame(back=True, action="还原")`，在块内读取 |
| `ui.long_pressed` | 紧跟可点击控件读取。按住时仅触发一次，随后松开不会再触发短按 |
| `ui.swipe` | 横扫结束得到 `"left"`、`"right"` 或空字符串。滑块横拖不会翻页 |

图标可用 back、next、close、check、settings、gallery、camera、play、stop、plus、minus、dot、grid、save、menu、space、erase。使用 `rect=(x, y, w, h)` 可以固定控件位置，固定控件不参与自动排版。页面超出屏幕时可上下滑动，滑行中按下先停住列表。多指、驱动读取出错或移出屏幕后会取消本次操作。

## 在摄像头上叠加

```python
with vg.Camera(320, 240, format="bgr") as cam, vg.GUI.screen() as ui:
    while True:
        image = cam.snapshot_latest()
        with ui.frame(image, overlay=True, page="live"):
            if ui.button(icon="close", rect=(268, 6, 44, 44)):
                break
            ui.slider("亮度", default=128, max=255, on_change=cam.set_brightness,
                      rect=(10, 188, 300, 44))
```

图像尺寸要和画布一致。需要保存干净的照片时，在 `with ui.frame(...)` 块内、离开块之前保存。建议直接传 BGR 或 RGB 相机帧。独占的相机和 RGA 图像可以原地绘制。底层像素仍被 NumPy 或显示队列持有时，框架先分离缓冲区。其他不支持直接绘制的格式会转换为 BGR。退出画布块后请勿手动改写刚提交给后台线程的图像。

[触屏推理示例](../examples/gui_inference.py) 使用 [两份 320 输入模型](YOLO11_RV1106.md)，可以在原图、人体姿态和实例分割之间切换。

## 显示连接和字体

- VigIDE USB 运行脚本时，`screen()` 使用图传和回环地址上的模拟触控。SSH 或指定 UDP 预览地址的环境使用 UDP，远程触控监听 8765 端口。仅在可信网络开启远程触控。单独在 USB 终端运行 Python 不会获得 VigIDE 的图传会话。
- `preview=False` 强制使用 `DisplayFB`。自动探测顺序是 I²C3 上的 FT6336U 和 GT911，找不到时只显示。可用 `touch=False` 主动关闭触控。环境变量 `VISIONG_GUI_PREVIEW=1` 或 `0` 仅在没传 `preview` 时生效。
- 若自己创建 `vg.Touch("GT911", "/dev/i2c-3", 320, 240, 0)`，用 `screen(touch=device)` 交给界面读取。自建设备由应用释放。物理触控先按控制器设置的角度旋转，再根据帧缓冲尺寸和画布黑边映射。黑边上的触摸不会选中控件。
- 配套固件包含常用中文字形和 OFL 授权。其他系统可设置 `VISIONG_UI_FONT` 为可信的 TrueType 字体路径，或沿用 `GUI(..., font=..., predefine_chars=...)`。没有可用中文字库时默认英文字体不能显示完整汉字。
- 应用自行管理显示时，可以创建 `ui = vg.GUI()`，使用 `with ui.frame(image, touch=(x, y))` 绘制，空列表表示松开。每帧只生成一个页面。旧窗口和画布接口已删除，参见[旧 GUI 迁移](CHANGES_1_3_1.md)。
- 手工使用 `DisplayFB` 时，`flush()` 等待最近一帧写到帧缓冲。面板的实际刷新还取决于 SPI 和驱动。

## 检查

- `python3 -B scripts/check_gui_vision.py` 回放取点、框选、双端滑杆、图像缩放和长列表，对比同一画面下逐行调用与虚拟列表的耗时。
- `python3 -B scripts/check_gui_controls.py` 验证表单、方向控制、直方图、临时目录中的文件选择、日志与缩略图，并比较四种画布尺寸的局部与整帧渲染。
- `python3 -B scripts/check_gui_camera.py` 单独使用真实摄像头进行连续取帧、异常退出和缓冲复用测试。请在没有其他程序使用摄像头时执行。脚本不保存照片。

`python3 -B scripts/check_gui_widgets.py` 可回放新控件，逐像素对比自动刷新和整帧重绘，检查缓存上限和循环内存。另在板上运行 `python3 -B scripts/check_gui.py` 和 `python3 -B scripts/check_overlays.py`。前者回放手势、编辑、滚动、像素混合和异常恢复，后者检查共享视图和像素。两者均不依赖物理触控器。

仅在空闲的 320×240 RGB565 屏幕上运行 `python3 -B scripts/check_gui_fb.py`。它会临时改变显示内容，验证原色、留边、触控映射和后台线程收尾，然后写回原画面。触控器的寄存器回放测试在源码的 `scripts/check_touch.cpp`，仍需用实际面板核对排线、方向和操作手感。
