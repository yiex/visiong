# SPDX-License-Identifier: LGPL-3.0-or-later
"""触屏组件例子。曲线和仪表使用演示数据，不修改硬件参数。"""
import math
import time

import visiong as vg


def draw(ui, t):
    page = ui.nav(["概览", "控制", "外观"], icons=["home", "target", "palette"])
    if page == 0:
        # 传列表可以立即画出一段曲线。直接传单个数值则每帧追加一个点。
        data = [round(17 + 2.4*math.sin(t+i*.44) + .85*math.sin(i*1.63-t), 1)
                for i in range(42)]
        ui.row(3, height=75)
        ui.metric("推理", data[-1], "ms", icon="bolt")
        ui.metric("帧率", round(1000/data[-1]), "fps", icon="pulse", tone="info")
        ui.metric("温度", "39.5", "°C", icon="thermometer", tone="warning")
        ui.row((2, 1), height=123)
        ui.chart("推理耗时", data, min=12, max=22, unit=" ms")
        ui.gauge("处理负载", round(68+8*math.sin(t)), unit="%", tone="violet")
    elif page == 1:
        ui.row((1, 1), height=151)
        x, y = ui.joystick()
        ui.tile("方向控制", f"X {x:+.2f}   Y {y:+.2f}", icon="target",
                selected=bool(x or y), tone="info")
        ui.stepper("灵敏度", min=1, max=10, default=5)
    else:
        themes = {"深色": "dark", "浅色": "light", "海洋": "ocean", "紫罗兰": "plum", "暖砂": "sand"}
        ui.select("主题", themes, on_change=lambda name: ui.set_theme(themes[name]))
        ui.color(on_change=lambda rgb: ui.configure(accent=rgb))
        ui.slider("圆角", min=0, max=24, default=11, on_change=lambda n: ui.configure(radius=n))
        if ui.button("还原外观", icon="refresh", confirm="恢复初始主题、颜色和圆角？"):
            ui.configure(theme="dark", accent=None, radius=11)
            ui.reset()
            ui.toast("已还原")


if __name__ == "__main__":
    with vg.GUI.screen(480, 320, font_size=20, scale=1, gap=5, fps=30) as ui:
        while True:
            with ui.frame(title="VisionG  触屏演示", action="退出"):
                if ui.action:
                    break
                draw(ui, time.monotonic())
