# SPDX-License-Identifier: LGPL-3.0-or-later
"""在 VigIDE 或触屏上对这块板逐档测试。初始为只测，写入和复位都要确认。"""
import threading

import visiong as vg

# 需要项目负载时换成自己的单输入 INT8 RKNN 路径。不要提前创建 NPU 实例。
MODEL = None
# MODEL = "model/yolo11/pose/yolo11n-pose_320.rknn"


ERRORS = {"output_mismatch": "输出不一致", "frequency_drift": "频率偏离",
          "reference_mismatch": "基准不一致", "inference_failed": "推理失败",
          "inference_timeout": "推理超时"}


def timing(s):
    return round(s["median_us"] / 1000, 2)


class Test:
    def __init__(self, rates, seconds, save):
        self.rates = rates
        self.save = save
        self.seconds = seconds
        self.stop = threading.Event()
        self.last = {}
        self.rows = {}
        self.error = ""
        self.result = None
        self.thread = threading.Thread(target=self.run)

    def progress(self, s):
        if self.stop.is_set():
            raise InterruptedError()
        self.last = s
        if s["event"] == "sample":
            print(s["phase"], s["mhz"], s["workload"], s["runs"], s["error"] or "OK", flush=True)
            if s["phase"] in ("reference", "scan") and s["mhz"] in self.rates:
                if not MODEL or s["error"] or s["workload"] == "project":
                    self.rows = {**self.rows, s["mhz"]: s}

    def run(self):
        try:
            self.result = vg.tune_npu(MODEL, min_mhz=self.rates[0], max_mhz=self.rates[-1],
                                      seconds=self.seconds, save=self.save, on_progress=self.progress)
        except InterruptedError:
            self.error = "已停止"
        except Exception as exc:
            print("NPU", str(exc), flush=True)
            self.error = "未通过，请查看终端"

    def draw(self, ui):
        s, rows = self.last, self.rows
        stage = {"scan":"逐档测试", "verify":"最终复测", "reference":"建立基准", "recheck":"复核基准"}
        title = "正在停止" if self.stop.is_set() else stage.get(s.get("phase"), "准备测试")
        with ui.frame(title=title, page="testing", action="停止"):
            if ui.action:
                self.stop.set()
            ui.row(3, height=69)
            ui.metric("测试档", s.get("mhz", "–"), "MHz", icon="chip")
            ui.metric("已校验", s.get("runs", 0), "次", tone="info", icon="check")
            ui.metric("本档峰值", s.get("peak_c", "–"), "°C", tone="warning", icon="thermometer")
            ui.chart("通过档位的中位耗时", [timing(v) for v in rows.values() if not v["error"]],
                     unit=" ms", history=64)
            ui.progress(len(rows), len(self.rates))
            failed = sum(bool(v["error"]) for v in rows.values())
            which = "项目模型" if s.get("workload") == "project" else "内置校验"
            ui.section(f"{which}   {s.get('seconds', self.seconds)} 秒", f"{len(rows)}/{len(self.rates)} 档   淘汰 {failed}")


def home(ui, state):
    with ui.frame(title="NPU  频率测试", page="home", action="退出"):
        if ui.action:
            return "quit"
        rates = state["rates_mhz"]
        labels = [str(r) for r in rates]
        ui.row(3, height=67)
        ui.metric("当前档", state["current_mhz"], "MHz", icon="chip")
        ui.metric("片内实测", state.get("measured_mhz") or "–", "MHz", icon="pulse", tone="info")
        ui.metric("已保存", state["saved_mhz"] or "–", "MHz", icon="save", tone="violet")
        ui.row(2, height=44)
        lo = int(ui.select("起点", labels))
        hi = int(ui.select("上限", labels, default=labels[-1]))
        ui.row((5, 4), height=50)
        seconds = ui.stepper("每档", min=1, max=180, default=8, unit=" s")
        save = ui.switch("测试后固定")
        selected = [r for r in rates if lo <= r <= hi]
        problem = ""
        if not selected:
            problem = "起点须小于或等于上限"
        elif save and seconds < 8:
            problem = "固定需要每档至少 8 秒"
        total = (len(selected) + (297 not in selected))*seconds + max(2*seconds, 60 if save else 4)
        total *= 2 if MODEL else 1
        detail = problem or f"{len(selected)} 个候选档    约 {total//60} 分 {total%60} 秒"
        ui.section(detail, "项目 + 内置" if MODEL else "内置校验")
        ui.row((5, 3), height=48)
        if ui.button("检测并固定" if save else "开始检测", icon="play", primary=True,
                     enabled=not problem, confirm="通过复测后立即生效，下次开机自动复核。" if save else None):
            return Test(selected, seconds, save)
        if ui.button("恢复默认", icon="refresh", confirm="删除本芯片的记录，恢复默认档位？"):
            return "reset"


def report(ui, job):
    r = job.result
    with ui.frame(title="检测结果", page="report", back=True, action="退出"):
        if ui.back:
            return "home"
        if ui.action:
            return "quit"
        ui.row(3, height=69)
        ui.metric("已验证", r["mhz"], "MHz", icon="check")
        ui.metric("当前档", r["current_mhz"], "MHz", icon="chip", tone="info")
        ui.metric("已保存", r["saved_mhz"] or "–", "MHz", icon="save", tone="violet")
        ui.row(height=91)
        ui.chart("各档耗时 · 按频率升序", [timing(v) for k, v in job.rows.items()
                                   if k in r["ranked_mhz"]], unit=" ms", history=64)
        ui.section("点击档位查看详情", f"通过 {len(r['ranked_mhz'])}    淘汰 {len(r['rejected'])}")
        for rate, error in r["rejected"].items():
            if ui.item(f"{rate} MHz", ERRORS.get(error, error), tone="danger", icon="warning"):
                return rate
        for rate in r["ranked_mhz"]:
            detail = f"{timing(job.rows[rate])} ms"
            if ui.item(f"{rate} MHz", detail, icon="check" if rate == r["mhz"] else "timer"):
                return rate


def details(ui, job, rate):
    with ui.frame(title=f"{rate} MHz", page="detail", back=True):
        if ui.back:
            return "report"
        for s in job.result["samples"]:
            if s["mhz"] != rate or s["phase"] == "recheck":
                continue
            phase = "复测" if s["phase"] == "verify" else "初测"
            work = "项目模型" if s["workload"] == "project" else "内置校验"
            lo, hi = s["min_measured_mhz"], s["max_measured_mhz"]
            ui.section(f"{work} · {phase}   {s['runs']} 次", f"{lo} ~ {hi} MHz" if lo else "无独立读数")
            if s["error"]:
                ui.badge(ERRORS.get(s["error"], s["error"]), "danger", icon="warning")
                continue
            ui.row(3, height=68)
            ui.metric("中位耗时", timing(s), "ms")
            ui.metric("P95", round(s["p95_us"]/1000, 2), "ms", tone="info")
            ui.metric("峰值温度", s["peak_c"], "°C", tone="warning")
        if rate not in job.result["rejected"]:
            if ui.button("复测此档并固定", icon="save", primary=True,
                         confirm=f"重新校验 {rate} MHz，成功后写入本机。"):
                return Test([rate], max(8, job.seconds), True)


def main():
    state = vg.npu_clock(scan=True)
    if not state["rates_mhz"]:
        raise RuntimeError("请安装配套固件")
    job, page = None, "home"
    try:
        with vg.GUI.screen(480, 320, font_size=19, scale=1, gap=5, theme="ocean", fps=25) as ui:
            while True:
                if page == "testing":
                    job.draw(ui)
                    if not job.thread.is_alive():
                        job.thread.join()
                        state = vg.npu_clock()
                        if job.error:
                            ui.toast(job.error, 2)
                            page = "home"
                        else:
                            page = "report"
                    continue
                if page == "home":
                    action = home(ui, state)
                elif page == "report":
                    action = report(ui, job)
                else:
                    action = details(ui, job, page)
                if action == "quit":
                    break
                if isinstance(action, Test):
                    job, page = action, "testing"
                    job.thread.start()
                elif action == "reset":
                    state = vg.reset_npu()
                    ui.toast("已恢复默认档位")
                elif action is not None:
                    page = action
    finally:
        if job is not None and job.thread.is_alive():
            job.stop.set()
            job.thread.join()


if __name__ == "__main__":
    main()
