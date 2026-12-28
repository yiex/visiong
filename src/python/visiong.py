# SPDX-License-Identifier: LGPL-3.0-or-later
import ctypes
import importlib
import math as _math
import os
import re
import struct
import sys
import threading
import time

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_RTLD_NOW = getattr(os, "RTLD_NOW", 2)
_RTLD_LAZY = getattr(os, "RTLD_LAZY", 1)
_RTLD_GLOBAL = getattr(os, "RTLD_GLOBAL", 0x100)
_RTLD_MODE = _RTLD_NOW | _RTLD_GLOBAL
_PRELOAD_MODE = _RTLD_LAZY | _RTLD_GLOBAL
_LD_MARKER = "_VISIONG_LD_PATH_READY"


def _python_restart_argv():
    original = getattr(sys, "orig_argv", None)
    if original and len(original) > 1:
        return [sys.executable] + list(original[1:])
    return [sys.executable] + (sys.argv if sys.argv else [])


def _ensure_loader_library_path():
    required_paths = [_MODULE_DIR, "/oem/usr/lib"]
    current = os.environ.get("LD_LIBRARY_PATH", "")
    entries = [p for p in current.split(":") if p]
    missing = [p for p in required_paths if p not in entries]

    if not missing:
        os.environ[_LD_MARKER] = "1"
        return

    if os.environ.get(_LD_MARKER) == "1":
        return

    os.environ[_LD_MARKER] = "1"
    os.environ["LD_LIBRARY_PATH"] = ":".join(required_paths + entries)

    exe = sys.executable
    if not sys.argv:
        return
    if sys.argv[0] == "":
        if sys.stdin is not None and sys.stdin.isatty() and exe:
            os.execv(exe, [exe, "-i", "-c", "import visiong"])
        return
    if sys.argv[0] == "-c":
        if exe:
            os.execv(exe, _python_restart_argv())
        return
    if sys.argv[0] == "-":
        return

    if exe:
        os.execv(exe, _python_restart_argv())


def _preload_vendor_libraries_global():
    search_dirs = (_MODULE_DIR, "/oem/usr/lib")
    libraries = (
        "librga.so",
        "librockchip_mpp.so.1",
        "librockit.so",
        "librockit_full.so",
        "librkaiq.so",
        "librockiva.so",
        "librknnmrt.so",
        "librve.so",
        "libivs.so",
    )
    for name in libraries:
        for directory in search_dirs:
            try:
                ctypes.CDLL(os.path.join(directory, name), mode=_PRELOAD_MODE)
                break
            except OSError:
                continue


_ensure_loader_library_path()

_old_flags = sys.getdlopenflags()
try:
    while _MODULE_DIR in sys.path:
        sys.path.remove(_MODULE_DIR)
    sys.path.insert(0, _MODULE_DIR)
    sys.setdlopenflags(_RTLD_MODE)
    _preload_vendor_libraries_global()
    _mod = importlib.import_module("_visiong")
finally:
    try:
        sys.setdlopenflags(_old_flags)
    except Exception:
        pass

for _name in dir(_mod):
    if _name.startswith("__") and _name not in ("__doc__", "__version__"):
        continue
    globals()[_name] = getattr(_mod, _name)


_CLOCK_PROGRAM = "/usr/sbin/vg-npu"


def _clock_run(command, *args, on_progress=None, min_mhz=297):
    """Only the matching firmware can open an exclusive clock session."""
    import json
    import subprocess
    if on_progress is not None and not callable(on_progress):
        raise TypeError("on_progress must be a callable")
    if not os.access(_CLOCK_PROGRAM, os.X_OK):
        raise RuntimeError("NPU testing needs the VisionG clock-enabled RV1106 firmware")
    cmd = [_CLOCK_PROGRAM, command, "--parent", str(os.getpid()), *args]
    samples, report, error = [], None, ""
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, close_fds=True) as child:
        try:
            for line in child.stdout:
                if not line.startswith(b"@VG "):
                    continue
                data = json.loads(line[4:])
                event = data["event"]
                if event == "error":
                    error = data["error"]
                elif event == "result":
                    report = data
                else:
                    if event == "sample":
                        samples.append(data)
                    if on_progress is not None:
                        on_progress(dict(data))
            rc = child.wait()
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
    if rc or not report:
        hints = {
            "npu_busy": "close NPU models and stop other inference scripts first",
            "thermal_limit": "allow the board to cool and check its cooling and supply",
            "unsupported_kernel": "install the matching VisionG firmware including the kernel",
            "temperature_unavailable": "cannot read the SoC temperature",
            "permission_denied": "clock changes require administrator privileges",
            "model_file": "check the optional .rknn path and size (up to 32 MiB)",
            "reference_mismatch": "the low-rate reference did not match the known test vectors",
            "reference_failed": "the low-rate reference is unstable",
            "profile_unavailable": "no unique chip serial or writable system partition",
            "no_stable_rate": "no measured point in this range passed. Inspect npu_clock(scan=True)",
            "frequency_drift": "allow the board to cool and recheck the measured frequency",
            "model_layout": "use a deterministic single-input RKNN model",
            "tensor_layout": "expected 8-bit input and up to 3 MiB per tensor",
            "cma_allocation": "close other accelerator workloads to release CMA",
        }
        reason = error or ("interrupted or timed out" if rc < 0 else "missing result")
        raise RuntimeError("NPU clock " + reason + (". " + hints[error] if error in hints else ""))
    report.pop("event")
    if command == "test":
        report["samples"] = samples
        passed, rejected = {}, {}
        for s in samples:
            rate = s["mhz"]
            if s["error"]:
                rejected[rate] = s["error"]
            elif s["phase"] in ("reference", "scan") and rate >= min_mhz:
                # The project workload follows, and takes precedence over, the probe.
                passed[rate] = (s["median_us"], s["p95_us"], rate)
        report["ranked_mhz"] = sorted((r for r in passed if r not in rejected), key=passed.get)
        report["rejected"] = rejected
    return report


def npu_clock(*, scan=False):
    """Return current_mhz, saved_mhz, supported rates_mhz and temp_c on this device.

    Older kernels are read-only. An empty rates_mhz means tuning is unavailable.
    """
    if not isinstance(scan, bool):
        raise TypeError("scan must be a boolean")
    if os.access(_CLOCK_PROGRAM, os.X_OK):
        return _clock_run("scan" if scan else "status")
    if scan:
        raise RuntimeError("NPU clock scan requires matching firmware")
    hz = 0
    try:
        with open("/proc/rknpu/freq", "r") as f:
            hz = int(f.read())
    except (OSError, ValueError):
        pass
    return dict(current_mhz=hz / 1000000, saved_mhz=0, default_mhz=None, rates_mhz=[],
                pending=False, temp_c=None)


def tune_npu(model=None, *, save=False, apply=False, seconds=8, max_temp=70,
             min_mhz=297, max_mhz=700, step_mhz=0, on_progress=None):
    """Find the fastest verified clock while the NPU is idle. Return a report dict.

    By default restore the starting frequency. apply=True keeps the result until
    reboot. save=True also records it for this chip. Optional model adds an INT8
    .rknn workload to the built-in test. seconds sets each scan duration. The
    final check runs at least twice as long, at least 60 s when saving.
    step_mhz=0 checks every distinct oscillator point in [min_mhz, max_mhz].
    ranked_mhz lists the passing scan by latency. Only mhz passed the final test.
    """
    if not isinstance(save, bool) or not isinstance(apply, bool):
        raise TypeError("save and apply must be booleans")
    args = []
    for flag, value, low, high in (("seconds", seconds, 8 if save else 1, 1800),
                                    ("min_mhz", min_mhz, 297, 700),
                                    ("max_mhz", max_mhz, 297, 700),
                                    ("step_mhz", step_mhz, 0, 200),
                                    ("max_temp", max_temp, 30, 70)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{flag} must be an integer from {low} to {high}")
        args.extend(("--" + flag.replace("_", "-"), str(value)))
    if min_mhz > max_mhz:
        raise ValueError("min_mhz must not exceed max_mhz")
    if model is not None:
        args.extend(("--model", os.path.abspath(os.fspath(model))))
    if save:
        args.append("--save")
    elif apply:
        args.append("--apply")
    return _clock_run("test", *args, on_progress=on_progress, min_mhz=min_mhz)


def reset_npu():
    """Clear this chip's saved profile and return to the firmware default while idle."""
    return _clock_run("reset")


if hasattr(_mod, "NpuClock"):
    class NpuClock(_mod.NpuClock):
        """Clock readback and repeatability testing for the VisionG RV1106."""
        test = staticmethod(tune_npu)
        reset = staticmethod(reset_npu)
        info = staticmethod(npu_clock)


if hasattr(_mod, "_media_receive"):
    class Media:
        """Read a finite image or a timestamped video from VigIDE.

        with vg.Media() as source, vg.Display() as display:
            for frame in source:
                display.display(frame)

        Omit dimensions to use the host's output size. Each iteration receives
        the next requested frame, even when inference is slower than playback.
        """
        _owner = threading.Lock()
        _formats = {
            "yuv": 1, "nv12": 1, "yuv420": 1, "yuv420sp": 1,
            "nv21": 2, "yuv420sp_vu": 2, "bgr": 3, "bgr888": 3,
            "rgb": 4, "rgb888": 4, "gray": 5, "gray8": 5, "rgb565": 6,
        }

        @staticmethod
        def available():
            return sys._xoptions.get("visiong_input") == "4"

        def __init__(self, width=0, height=0, format="yuv"):
            self._fd = -1
            self._busy = threading.Lock()
            self._open(width, height, format)

        def _open(self, w, h, fmt):
            if not self.available():
                raise RuntimeError("Select an image or video and run with VigIDE media input")
            if self._fd >= 0:
                raise RuntimeError("Media source is already open")
            code = self._formats.get(str(fmt).lower())
            if not code:
                raise ValueError("Choose yuv, nv21, bgr, rgb, gray or rgb565")
            if not isinstance(w, int) or not isinstance(h, int) or ((w or h) and (
                    w < 2 or h < 2 or w > 4096 or h > 4096 or w*h > 2073600 or
                    (code <= 2 and (w | h) & 1))):
                raise ValueError("Invalid dimensions. NV12/NV21 require even sizes, up to 2073600 pixels")
            if not self._owner.acquire(False):
                raise RuntimeError("Only one VigIDE input stream can be open at a time")
            try:
                os.set_inheritable(4, False)
                self._fd = os.dup(4)
            except BaseException:
                self._owner.release()
                raise
            self._fmt = code
            self.format = ("yuv", "nv21", "bgr", "rgb", "gray", "rgb565")[code-1]
            self._request = w, h
            self.target_width = self.actual_width = w
            self.target_height = self.actual_height = h
            self.index = -1
            self.timestamp_us = self._received = 0
            self._eof = False

        @property
        def timestamp_ms(self):
            return self.timestamp_us / 1000

        def __iter__(self):
            return self

        def __next__(self):
            if not self._busy.acquire(False):
                raise RuntimeError("A frame read is already in progress")
            try:
                if self._fd < 0 or self._eof:
                    raise StopIteration
                result = _mod._media_receive(self._fd, *self._request, self._fmt)
                if result is None:
                    self._eof = True
                    raise StopIteration
                image, self.index, self.timestamp_us = result
                self.target_width = self.actual_width = image.width
                self.target_height = self.actual_height = image.height
                self._received += 1
                return image
            finally:
                self._busy.release()

        def snapshot(self):
            """Return one frame or raise StopIteration at the end of the clip."""
            return next(self)

        snapshot_latest = snapshot

        def capture_info(self):
            return dict(source="vigide", sequence=self.index, timestamp_us=self.timestamp_us,
                        dequeued=self._received, capture_format=self.format,
                        sensor_width=self.actual_width, sensor_height=self.actual_height,
                        crop_backend="host", yuv_range="limited" if self._fmt <= 2 else None)

        def is_initialized(self):
            return self._fd >= 0 and not self._eof

        def get_capture_width(self):
            return self.actual_width

        def get_capture_height(self):
            return self.actual_height

        def release(self):
            if getattr(self, "_fd", -1) >= 0:
                with self._busy:
                    if self._fd >= 0:
                        os.close(self._fd)
                        self._fd = -1
                        self._owner.release()

        close = release
        __del__ = release

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.release()

    if Media.available():
        class Camera(Media):
            """Camera-compatible input for a VigIDE media run only.

            This stream has one output. Camera warm-up has no effect. A normal
            camera loop exits cleanly when the host sends end of input.
            """
            def __init__(self, target_width=None, target_height=None, format="yuv", *args, **kw):
                self._fd = -1
                self._busy = threading.Lock()
                self._eof = True
                if target_width is not None or target_height is not None:
                    self.init(target_width, target_height, format, *args, **kw)

            def init(self, target_width, target_height, format="yuv", hdr=False, crop_mode="auto",
                     isp_path="auto", sensor_mode="auto", isp_roi=None, sub_size=None, sensor_origin=None):
                if sub_size is not None:
                    raise ValueError("VigIDE media input supports one stream")
                self._open(target_width, target_height, format)
                self.isp_path, self.sensor_mode = "host", "media"
                self.hdr_enabled, self.crop_mode = False, "host"
                self.device_path = "vigide"
                return True

            def snapshot(self):
                try:
                    return next(self)
                except StopIteration:
                    raise SystemExit(0) from None

            snapshot_latest = snapshot

            def skip(self, num_frames=10):
                """Host frames need no exposure warmup. Keep the first frame."""

            def has_sub(self):
                return False


if hasattr(_mod, "_TouchGUI"):
    from contextlib import contextmanager as _contextmanager

    import builtins as _builtins
    from collections import deque as _deque
    from itertools import islice as _islice

    def _gui_rgb(color):
        if isinstance(color, str) and re.fullmatch(r"#[\da-fA-F]{6}", color):
            return int(color[1:], 16)
        if type(color) is int and 0 <= color <= 0xffffff:
            return color
        if (isinstance(color, (list, tuple)) and len(color) == 3 and
                all(type(c) is int and 0 <= c <= 255 for c in color)):
            return (color[0] << 16) | (color[1] << 8) | color[2]
        raise ValueError("Expected #RRGGBB, (r, g, b) or 0xRRGGBB")

    def _gui_choices(items, low, high):
        if isinstance(items, (str, bytes)):
            raise TypeError("Pass a sequence of choices")
        names = tuple(map(str, _islice(items, high + 1)))
        if not low <= len(names) <= high:
            raise ValueError(f"Expected {low}..{high} choices")
        return names

    class _TouchPopup:
        """Deliver a selection or confirmation once, to the same control on the same page."""
        def __init__(self, name, page, title, options=None, current=0, message="", danger=False):
            self.name, self.page, self.title = name, page, title
            self.options, self.current, self.offset = options, current, -1
            self.message, self.danger = message, danger
            self.choice = None

        def render(self, panel):
            if self.options is not None:
                result, self.offset = panel.picker(self.title, self.options, self.current, self.offset)
                if result == -2:
                    return False
                if result >= 0:
                    self.choice = result
            else:
                result = panel.confirm(self.title, self.message, "确认", "取消", self.danger)
                if result < 0:
                    return False
                if result > 0:
                    self.choice = True
            return True

    class _TouchEditor:
        """One pending edit. Nothing changes in the calling script until OK."""
        def __init__(self, name, text):
            self.name = name
            self.text = text
            self.selected = bool(text)
            self.layout = 1    # letters, caps, symbols
            self.done = False

        def result(self):
            if self.decimals is None:
                return self.text if len(self.text) <= self.limit else None
            try:
                value = float(self.text) if self.decimals else int(self.text)
            except ValueError:
                return None
            if not _math.isfinite(value) or abs(value) >= 1e12:
                return None
            if self.low is not None and value < self.low or self.high is not None and value > self.high:
                return None
            if len(self.text.partition(".")[2]) > self.decimals:
                return None
            return value

        def render(self, panel):
            numeric = self.decimals is not None
            negative = self.low is None or self.low < 0
            event = panel.keyboard(self.hint, self.text, 0 if numeric else self.layout,
                                   self.selected, self.result() is not None,
                                   negative, bool(self.decimals))
            if not event:
                return True
            if event == "@drop":
                return False
            if event == "@ok":
                self.done = True
            elif event == "@shift":
                self.layout = 1 if self.layout == 2 else 2
            elif event == "@sym":
                self.layout = 1 if self.layout == 3 else 3
            elif event in ("@del", "@clear"):
                self.text = "" if self.selected or event == "@clear" else self.text[:-1]
                self.selected = False
            else:
                text = "" if self.selected else self.text
                self.selected = False
                if numeric:
                    if event == "-":
                        self.text = text[1:] if text.startswith("-") else "-" + text
                        return True
                    if "." in text:
                        if event == "." or len(text.partition(".")[2]) >= self.decimals:
                            return True
                    if event == "." and text in ("", "-"):
                        text += "0"
                if len(text) < self.limit:
                    self.text = text + event
            return True

    class GUI:
        """Touch controls with automatic layout and state scoped to each page.

        ui = GUI(touch=Touch())
        with ui.frame(image, title="Camera"):
            ui.slider("Brightness", max=255, default=128, on_change=cam.set_brightness)
            if ui.button("Photo", icon="camera", primary=True):
                ui.toast("Ready")
        """

        def __init__(self, width=320, height=240, font=None, predefine_chars=None, *,
                     touch=None, theme="dark", accent=None, radius=11, margin=10, gap=4,
                     scale=0, font_size=0, cache=True, state_limit=256):
            if type(state_limit) is not int or not 1 <= state_limit <= 16384:
                raise ValueError("state_limit must be an integer in 1..16384")
            self._native = _mod._TouchGUI(width, height, font or "", predefine_chars or "", font_size)
            self.width, self.height = width, height
            self.touch = touch
            self._output = self._blank = self._screen_size = None
            self._period = self._last_frame = 0
            self._panel = None
            self._page = ""
            # Seed values and explicit changes share one bounded budget. Scanning a
            # long page must never evict edits just to record untouched defaults.
            self._values = {}
            self._edits = {}
            self._state_limit = state_limit
            self._evictions = 0
            self._seen = set()
            self._fetching = False
            self._editor = None
            self._toast_until = 0
            self._cache = bool(cache)
            self._sent = self._last_send = 0
            self._queued_blank = False
            self._series = {}
            self._style = dict(theme="dark", accent=-1, radius=11, margin=10, gap=4, scale=0)
            self.configure(theme=theme, accent=accent, radius=radius, margin=margin, gap=gap, scale=scale)

        @classmethod
        @_contextmanager
        def screen(cls, width=320, height=240, *, preview=None, touch=None, fps=60, **options):
            """Open a touch screen and present each frame automatically.

            VigIDE USB or SSH uses preview and simulated touch. Standalone
            uses DisplayFB and tries FT6336U, then GT911. Pass a Touch for a
            custom controller, or touch=False for a display-only application.
            Only devices opened by this helper are released on exit.
            """
            from contextlib import ExitStack
            if preview is None:
                override = os.getenv("VISIONG_GUI_PREVIEW")
                preview = override == "1" if override is not None else (
                    ("DisplayUSB" in globals() and DisplayUSB.available()) or
                    any(os.getenv(k) for k in ("VIGIDE_DISPLAYUDP_IP", "VISIONG_DISPLAYUDP_IP",
                                               "SSH_CLIENT", "SSH_CONNECTION"))
                )
            if not _math.isfinite(fps) or fps < 0:
                raise ValueError("fps must be nonnegative")
            with ExitStack() as stack:
                output = Display(latest=True) if preview else DisplayFB()
                stack.callback(output.release)
                if touch is False:
                    touch = ()
                elif touch is None:
                    if preview:
                        # USB touch events arrive on the board's loopback address.
                        local = "DisplayUSB" in globals() and DisplayUSB.available()
                        endpoint = "bind=127.0.0.1" if local else "bind=0.0.0.0"
                        touch = Touch("fake", endpoint)
                    else:
                        w, h = output.screen_width, output.screen_height
                        try:
                            touch = Touch("FT6336U", "/dev/i2c-3", h, w, 270)
                        except RuntimeError:
                            try:
                                touch = Touch("GT911", "/dev/i2c-3", w, h, 0)
                            except RuntimeError:
                                print("[GUI] No touch panel on /dev/i2c-3, running display only.")
                                touch = ()
                    if isinstance(touch, Touch):
                        stack.callback(touch.release)
                ui = cls(width, height, touch=touch, **options)
                if not preview:
                    ui._screen_size = (output.screen_width, output.screen_height)
                ui._output, ui._period = output, 1 / fps if fps else 0
                try:
                    yield ui
                finally:
                    ui._output = ui._blank = ui._screen_size = None
                    ui._period = 0

        def configure(self, **options):
            """Change theme, accent, radius, margin, gap or scale. During a frame, apply next frame."""
            config = dict(self._style)
            for name, value in options.items():
                if name not in config:
                    raise TypeError("Unknown GUI setting " + name)
                if name == "accent":
                    value = -1 if value is None else _gui_rgb(value)
                elif name == "theme":
                    if value not in ("dark", "light", "ocean", "plum", "sand"):
                        raise ValueError("Choose dark, light, ocean, plum or sand")
                elif name == "scale":
                    if value != 0 and not .65 <= value <= 2.5:
                        raise ValueError("Expected scale 0 (auto) or 0.65..2.5")
                elif type(value) is not int or not 0 <= value <= {"radius":32, "margin":48, "gap":24}[name]:
                    raise ValueError("Invalid GUI setting " + name)
                config[name] = value
            if self._panel is None:
                self._apply_style(config)
            self._style = config
            self._pending_style = self._panel is not None

        def set_theme(self, theme):
            """Set dark, light, ocean, plum or sand, keeping the custom accent."""
            self.configure(theme=theme)

        def stats(self):
            """Frame totals, last damage area and render duration, glyph and command cache sizes."""
            return dict(self._native.stats(), sent=self._sent, histories=len(self._series),
                        states=len(self._values) + len(self._edits),
                        edits=len(self._edits), state_evictions=self._evictions)

        def _apply_style(self, config):
            self._native.configure(config["theme"], config["accent"], config["radius"],
                                   config["margin"], config["gap"], config["scale"])

        @_contextmanager
        def frame(self, image=None, touch=None, *, title="", back=False, action="", overlay=False,
                  page=None, dt=0):
            """Draw one page. Pass a Touch, a point (x,y), a list of contacts, or [] to lift.

            Read back, action and swipe inside the block. The page name namespaces
            remembered values and restores its previous scroll offset. Optional dt
            (seconds) is for replayed contacts. A title is used as the default page.
            """
            if self._panel is not None:
                raise RuntimeError("Cannot nest GUI frames")
            if self._period:
                delay = self._period - (time.monotonic() - self._last_frame)
                if delay > 0:
                    time.sleep(delay)
                self._last_frame = time.monotonic()
            owned = image is None and not overlay
            if image is None:
                if self._blank is None or overlay:
                    self._blank = ImageBuffer.create(self.width, self.height, "bgr")
                image = self._blank
            if not image.is_valid() or image.width != self.width or image.height != self.height:
                raise ValueError("Frame image must match the GUI size")
            if self._pending_style:
                self._apply_style(self._style)
                self._pending_style = False
            if touch is None:
                touch = self.touch
            if touch is None or touch is False:
                touch = ()
            if isinstance(touch, (tuple, list)) and len(touch) == 2 and not isinstance(touch[0], (tuple, list)):
                touch = (touch,)
            self._page = str(title if page is None else page)
            self._seen.clear()
            if self._editor is not None and self._editor.page != self._page:
                self._editor = None
            self._native.begin(touch, dt, *(self._screen_size or (0, 0)), self._page, str(title),
                               str(action), back, overlay, self._editor is not None)
            self._panel = self._native
            try:
                yield self
                if self._editor is not None:
                    if self._editor.name not in self._seen or not self._editor.render(self._panel):
                        self._editor = None
                elif self._toast_until > time.monotonic():
                    self._panel.toast(self._toast_message)
                # We own a single recycled canvas. Let the previous USB encoder
                # finish reading that DMA buffer before touching any pixels.
                if self._queued_blank:
                    if self._output is not None and not self._output.flush():
                        raise RuntimeError("Timed out waiting for GUI preview")
                    self._queued_blank = False
                if owned and self._cache:
                    changed = self._native.present_cached(image)
                else:
                    self._native.present(image)
                    changed = True
                if self._output is not None:
                    preview = self._screen_size is None
                    if changed or (preview and time.monotonic() - self._last_send >= .5):
                        if self._output.display(image) is False:
                            raise RuntimeError("Failed to present GUI frame")
                        self._queued_blank = preview and owned and getattr(self._output, "_queue", False)
                        self._sent += 1
                        self._last_send = time.monotonic()
            except BaseException:
                self._editor = None
                self._native.cancel()
                raise
            finally:
                self._panel = None

        def _control(self, rect=None):
            if self._fetching:
                raise RuntimeError("Cannot draw from a list/gallery provider")
            p = self._panel
            if p is None:
                raise RuntimeError("Use this control inside 'with ui.frame(image):'")
            if rect is not None:
                p.at(*rect)
            return p

        def _state(self, kind, label, key, value, default):
            self._control()
            name = kind + "/" + str(label if key is None else key)
            if name in self._seen:
                raise ValueError("Duplicate control " + name + ". Supply a distinct key")
            self._seen.add(name)
            if value is None:
                token = self._page, name
                value = self._edits[token] if token in self._edits else self._values.get(token, default)
            return name, value

        def _commit(self, name, before, after, on_change):
            if before != after and on_change is not None:
                on_change(after)
            key = self._page, name
            if before != after:
                self._values.pop(key, None)
                self._edits.pop(key, None)
                if len(self._edits) + len(self._values) >= self._state_limit:
                    if self._values:
                        del self._values[next(iter(self._values))]
                    else:
                        del self._edits[next(iter(self._edits))]
                        self._evictions += 1
                self._edits[key] = after
            elif key in self._edits:
                self._edits[key] = after
            elif key in self._values or len(self._values) + len(self._edits) < self._state_limit:
                self._values[key] = after
            elif self._values:
                oldest = next(iter(self._values))
                if oldest[0] != self._page:
                    del self._values[oldest]
                    self._values[key] = after
            return after

        @property
        def back(self):
            """True on release of the optional top-left back button."""
            return self._control().back

        @property
        def action(self):
            """True on release of the optional top-right action button."""
            return self._control().action

        @property
        def swipe(self):
            """'left' or 'right' on a completed swipe. Empty for a tap, scroll or slider drag."""
            return self._control().swipe

        @property
        def long_pressed(self):
            """One-shot hold event for the last control."""
            return self._control().held

        @property
        def scroll_y(self):
            return self._control().scroll

        def row(self, columns=1, height=0):
            """Place the next N controls side by side. Return to one column automatically."""
            if isinstance(columns, int):
                self._control().row(columns, height)
            else:
                self._control().columns(tuple(_islice(columns, 65)), height)

        def reset(self, page=None):
            """Reset remembered controls on one page to their defaults."""
            target = self._page if page is None else str(page)
            if self._editor is not None and self._editor.page == target:
                self._editor = None
            self._native.reset_scroll(target)
            for mapping in (self._values, self._edits, self._series):
                for key in tuple(mapping):
                    if key[0] == target:
                        del mapping[key]

        def label(self, text, align="left", *, muted=False, rect=None):
            self._control(rect).label(str(text), align, muted)

        def button(self, label="", *, icon="", primary=False, enabled=True, style="normal",
                   rect=None, key=None, confirm=None):
            """Fire once on lift. Set confirm to a short message to require explicit approval."""
            label = str(label)
            token = str(key) if key is not None else label + "/" + icon
            name = "button/" + token
            if confirm is not None:
                self._state("button", token, None, None, None)
                if not isinstance(confirm, str) or not confirm.strip():
                    raise ValueError("Pass a non-empty confirmation message")
            clicked = self._control(rect).button(label, icon, "primary" if primary else style,
                                                  enabled, name)
            if confirm is None:
                return clicked
            popup = self._editor
            if popup is not None and popup.name == name:
                if not enabled or popup.title != label or popup.message != confirm:
                    self._editor = None
                elif popup.choice is True:
                    self._editor = None
                    return True
            elif clicked:
                self._editor = _TouchPopup(name, self._page, label, message=confirm,
                                           danger=style == "danger")
            return False

        def section(self, title="", detail="", *, rect=None):
            """Small heading with optional trailing text. No arguments draws a divider."""
            self._control(rect).section(str(title), str(detail))

        def badge(self, label, tone="accent", *, icon="", rect=None):
            self._control(rect).badge(str(label), tone, icon)

        def metric(self, label, value, unit="", *, icon="", tone="accent", rect=None):
            """Draw a card with a large value and a smaller unit."""
            self._control(rect).metric(str(label), str(value), str(unit), icon, tone)
            return value

        def gauge(self, label, value, max=100, *, min=0, unit="", tone="accent", rect=None):
            """Draw a radial gauge. Its arc saturates but the readout keeps the input value."""
            if not all(map(_math.isfinite, (min, max, value))) or min >= max:
                raise ValueError("Expected finite gauge values with min < max")
            self._control(rect).gauge(str(label), f"{value:g}{unit}", (value-min)/(max-min), tone)
            return value

        def chart(self, label, values, *, min=None, max=None, unit="", tone="accent", bars=False,
                  history=48, key=None, rect=None):
            """Append a scalar to a rolling chart, or draw a sequence directly. Return its last value."""
            if type(history) is not int or not 2 <= history <= 192:
                raise ValueError("history must be in 2..192")
            if isinstance(values, (float, int)):
                if not _math.isfinite(values):
                    raise ValueError("Expected finite chart values")
                name, _ = self._state("chart", label, key, None, None)
                code = self._page, name
                data = self._series.get(code)
                if data is None or data.maxlen != history:
                    if data is None and len(self._series) >= 8:
                        del self._series[next(iter(self._series))]
                    data = self._series[code] = _deque(data or (), maxlen=history)
                data.append(float(values))
                points = list(data)
            else:
                if isinstance(values, (str, bytes)):
                    raise TypeError("Pass a number or a numeric sequence")
                points = list(values[-history:]) if isinstance(values, (tuple, list)) else list(
                    _deque(values, maxlen=history))
            lo = (_builtins.min(points) if points else 0) if min is None else min
            hi = (_builtins.max(points) if points else 1) if max is None else max
            if lo >= hi:
                if min is None:
                    lo = hi - 1
                if max is None:
                    hi = lo + (2 if min is None else 1)
            last = points[-1] if points else None
            label_value = "" if last is None else f"{last:g}{unit}"
            self._control(rect).chart(str(label), label_value, points, lo, hi, tone, bars)
            return last

        def item(self, label, detail="", *, icon="", tone="accent", enabled=True, key=None, rect=None):
            """A tappable settings row with a right arrow."""
            name, _ = self._state("item", label, key, None, None)
            return self._control(rect).item(str(label), str(detail), icon, tone, enabled, name)

        def tile(self, label, detail="", *, icon="", tone="accent", selected=False, enabled=True,
                 key=None, rect=None):
            """A large tappable shortcut, optionally highlighted by the caller."""
            name, _ = self._state("tile", label, key, None, None)
            return self._control(rect).tile(str(label), str(detail), icon, tone, selected, enabled, name)

        def stepper(self, label, value=None, min=0, max=100, step=1, *, unit="", default=None,
                    on_change=None, key=None, rect=None):
            """Tap minus/plus once or hold to repeat. Integral bounds and step return an int."""
            name, before = self._state("stepper", label, key, value, min if default is None else default)
            if (not all(map(_math.isfinite, (min, max, step, before))) or not min <= before <= max
                    or step <= 0 or step < 1e-9):
                raise ValueError("Expected min <= value <= max and step >= 1e-9")
            direction = self._control(rect).stepper(str(label), f"{before:g}{unit}",
                                                    before > min, before < max, name)
            after = before
            if direction:
                after = _builtins.min(max, _builtins.max(min, round(before + direction * step, 9)))
            if all(type(n) is int for n in (min, max, step, before)):
                after = int(after)
            return self._commit(name, before, after, on_change)

        def color(self, colors=("#5be7c4", "#65b7ff", "#bc9aff", "#ff8792", "#ffc45b", "#89d889"),
                  value=None, *, default=None, on_change=None, key="palette", rect=None):
            """Tap a swatch. Accept #RRGGBB, 0xRRGGBB or RGB triplets and return an RGB triplet."""
            shades = tuple(_gui_rgb(c) for c in _islice(colors, 13))
            if not 1 <= len(shades) <= 12 or len(set(shades)) != len(shades):
                raise ValueError("Expected 1..12 different palette colors")
            name, before = self._state("color", "", key, value, shades[0] if default is None else default)
            rgb = _gui_rgb(before)
            if rgb not in shades:
                raise ValueError("Selected color is not in the palette")
            index = self._control(rect).swatches(shades, shades.index(rgb), name)
            def triplet(x):
                return x >> 16, x >> 8 & 255, x & 255
            return self._commit(name, triplet(rgb), triplet(shades[index]), on_change)

        def nav(self, items, value=None, *, icons=(), default=0, on_change=None, key="nav"):
            """Put this first. Return a zero-based index, keeping the bar fixed at the bottom."""
            names = _gui_choices(items, 2, 6)
            name, before = self._state("nav", "", key, value, default)
            if icons:
                icons = _gui_choices(icons, len(names), len(names))
            after = self._control().nav(names, icons, before, name)
            return self._commit(name, before, after, on_change)

        def joystick(self, *, deadzone=.08, on_change=None, key="pad", rect=None):
            """Return (x,y) inside the unit disk, positive up/right, zero on release or cancellation."""
            name, before = self._state("joystick", "", key, None, (0., 0.))
            after = self._control(rect).joystick(deadzone, name)
            return self._commit(name, before, after, on_change)

        def select(self, label, items, value=None, *, default=None, on_change=None, key=None, rect=None):
            """Tap to open a scrollable list. Return the selected text."""
            options = _gui_choices(items, 1, 256)
            if len(set(options)) != len(options):
                raise ValueError("Use distinct choices")
            name, before = self._state("select", label, key, value, options[0] if default is None else default)
            before = str(before)
            if before not in options:
                raise ValueError("Selected value is not an option")
            popup, after = self._editor, before
            if popup is not None and popup.name == name:
                if popup.options != options or popup.title != str(label) or options[popup.current] != before:
                    self._editor = None
                elif popup.choice is not None:
                    after = options[popup.choice]
                    self._editor = None
            if self._control(rect).field(str(label), after, name):
                self._editor = _TouchPopup(name, self._page, str(label), options, options.index(after))
            return self._commit(name, before, after, on_change)

        def _field(self, name, label, value, display, limit, on_change, rect, low=None,
                   high=None, decimals=None):
            page = self._page
            active = self._editor
            if active is not None and active.name == name:
                active.limit = limit
                active.low, active.high, active.decimals = low, high, decimals
                if active.done:
                    new = active.result()
                    self._editor = None
                    if new is not None:
                        value = self._commit(name, value, new, on_change)
                        display = str(value) if decimals is None else f"{value:.{decimals}f}"
            if self._control(rect).field(str(label), display, name):
                active = self._editor = _TouchEditor(name, display)
                active.page = page
                active.limit = limit
                active.low, active.high, active.decimals = low, high, decimals
            if active is not None and active.name == name:
                hint = str(label)
                if decimals is not None and (low is not None or high is not None):
                    hint += "  " + ("" if low is None else str(low)) + " ~ " + (
                        "" if high is None else str(high))
                active.hint = hint
            return self._commit(name, value, value, None)

        def input(self, label, value=None, *, default="", max_length=32,
                  on_change=None, key=None, rect=None):
            """Edit short names with a touch keyboard. OK commits, X discards."""
            name, value = self._state("input", label, key, value, default)
            if not isinstance(max_length, int) or not 1 <= max_length <= 128:
                raise ValueError("max_length must be in 1..128")
            if not isinstance(value, str) or len(value) > max_length or "\0" in value:
                raise ValueError("Expected text within max_length")
            return self._field(name, label, value, value, max_length, on_change, rect)

        def number(self, label, value=None, min=None, max=None, *, default=None, decimals=0,
                   on_change=None, key=None, rect=None):
            """Open a numeric keypad. Invalid values cannot be confirmed."""
            if not isinstance(decimals, int) or not 0 <= decimals <= 6:
                raise ValueError("decimals must be in 0..6")
            if (min is not None and not _math.isfinite(min) or
                    max is not None and not _math.isfinite(max) or
                    min is not None and max is not None and max < min):
                raise ValueError("Expected finite bounds with min <= max")
            if default is None:
                default = min if min is not None and min > 0 else max if max is not None and max < 0 else 0
            name, value = self._state("number", label, key, value, default)
            if not _math.isfinite(value) or abs(value) >= 1e12:
                raise ValueError("Expected a finite value with fewer than 13 integer digits")
            value = round(float(value), decimals) if decimals else int(round(value))
            if min is not None and value < min or max is not None and value > max:
                raise ValueError("Number is outside the allowed range")
            text = f"{value:.{decimals}f}"
            return self._field(name, label, value, text, 20, on_change, rect, min, max, decimals)

        def switch(self, label, value=None, *, default=False, on_change=None, key=None, rect=None):
            """The whole row toggles. Omit value to remember the state across frames."""
            name, value = self._state("switch", label, key, value, default)
            new = self._control(rect).toggle(str(label), bool(value), name)
            return self._commit(name, bool(value), new, on_change)

        def slider(self, label, value=None, min=0, max=100, step=1, *,
                   default=None, on_change=None, key=None, rect=None):
            """Slide horizontally or tap the track. Integral bounds/step give an int."""
            name, value = self._state("slider", label, key, value, min if default is None else default)
            new = self._control(rect).slider(str(label), value, min, max, step, name)
            if isinstance(step, int) and isinstance(min, int) and isinstance(max, int):
                new = round(new)
            elif isinstance(value, float) and _math.isclose(new, value, rel_tol=1e-7):
                new = value
            return self._commit(name, value, new, on_change)

        def checkbox(self, label, value=None, *, default=False, on_change=None, key=None, rect=None):
            """Tap anywhere on the row to check or uncheck it."""
            name, old = self._state("checkbox", label, key, value, default)
            new = self._control(rect).checkbox(str(label), bool(old), name)
            return self._commit(name, bool(old), new, on_change)

        def collapse(self, label, value=None, *, default=False, on_change=None, key=None, rect=None):
            """Use 'if ui.collapse("Advanced"):' to show nested controls when expanded."""
            name, old = self._state("collapse", label, key, value, default)
            new = self._control(rect).collapse(str(label), bool(old), name)
            return self._commit(name, bool(old), new, on_change)

        def radio(self, items, value=None, *, default=0, on_change=None, key=None, rect=None):
            """Return the checked index of a vertical group of 1..16 options."""
            items = _gui_choices(items, 1, 16)
            name, old = self._state("radio", items, key, value, default)
            new = self._control(rect).radio(items, old, name)
            return self._commit(name, old, new, on_change)

        def wheel(self, items, value=None, *, default=0, on_change=None, key=None, rect=None):
            """Scroll one column vertically or tap a neighbor. Return its zero-based index."""
            items = _gui_choices(items, 1, 256)
            name, old = self._state("wheel", items, key, value, default)
            new = self._control(rect).wheel(items, old, name)
            return self._commit(name, old, new, on_change)

        def dpad(self, *, on_change=None, key="pad", rect=None):
            """Four directions, positive right/up. The center, lift and cancellation return (0,0)."""
            name, old = self._state("dpad", "", key, None, (0, 0))
            new = self._control(rect).dpad(name)
            return self._commit(name, old, new, on_change)

        def text(self, text, *, max_lines=8, align="left", muted=False, rect=None):
            """Wrap UTF-8 text at the available width. Use label() for a single short line."""
            self._control(rect).text(str(text), max_lines, align, muted)

        def log(self, lines, *, rows=4, offset=0, rect=None):
            """Show a bounded tail of an indexable log without copying or retaining its history."""
            if (type(rows) is not int or not 1 <= rows <= 32 or type(offset) is not int or offset < 0):
                raise ValueError("Expected 1..32 rows and a nonnegative offset")
            if isinstance(lines, (str, bytes, dict)) or not hasattr(lines, "__getitem__"):
                raise TypeError("Use an indexable sequence of log lines")
            stop = max(0, len(lines) - offset)
            tail = [str(lines[i])[:1024] for i in range(max(0, stop - rows), stop)]
            self._control(rect).log(tail, rows)

        def spinner(self, label="", *, tone="accent", rect=None):
            """Nonblocking activity indicator, updated from the frame loop at 12 steps/s."""
            self._control(rect).spinner(str(label), int(time.monotonic() * 12) % 12, tone)

        def histogram(self, source, *, label="亮度", bins=32, stride=1, channel="luma",
                      roi=None, tone="accent", rect=None):
            """Plot and return histogram counts for luma, r, g or b. Sample every stride pixels in x/y."""
            if roi is None:
                roi = (0, 0, 0, 0)
            elif not isinstance(roi, (tuple, list)) or len(roi) != 4 or roi[2] <= 0 or roi[3] <= 0:
                raise ValueError("Expected a nonempty (x,y,w,h) region")
            return self._control(rect).histogram(source, str(label), bins, stride, channel, roi, tone)

        def gallery(self, images, *, columns=3, height=0, fit="cover", key="gallery", on_select=None):
            """Show an indexable collection of ImageBuffers and return the tapped index or None."""
            if isinstance(images, (str, bytes, dict)) or not hasattr(images, "__getitem__"):
                raise TypeError("Use an indexable sequence of thumbnails")
            name, _ = self._state("gallery", "", key, None, None)
            p = self._control()
            self._fetching = True
            try:
                index = p.gallery(images, len(images), columns, height, fit, name)
            finally:
                self._fetching = False
            if index >= 0:
                if on_select is not None:
                    on_select(index)
                return index

        def file_picker(self, label="选择文件", directory=".", *, suffixes=(), on_select=None,
                        key=None, rect=None):
            """Scan one directory on tap only. Return a selected path once, never open or overwrite it."""
            name, _ = self._state("file", label, key, None, None)
            root = os.fspath(directory)
            if not isinstance(root, str) or not root or "\0" in root:
                raise ValueError("Expected a directory name")
            if isinstance(suffixes, str):
                suffixes = (suffixes,)
            filters = tuple(_islice(suffixes, 17))
            if len(filters) > 16 or any(not isinstance(f, str) or not f for f in filters):
                raise ValueError("Pass at most 16 nonempty filename suffixes")
            if filters:
                filters = tuple(f.lower() for f in filters)
            result = None
            popup = self._editor
            if popup is not None and popup.name == name:
                if popup.source != (root, filters, str(label)):
                    self._editor = None
                elif popup.choice is not None:
                    result = os.path.join(root, popup.options[popup.choice])
                    self._editor = None
            if self._control(rect).item(str(label), "", "gallery", "accent", True, name):
                options = []
                title = str(label)
                try:
                    with os.scandir(root) as entries:
                        for i, entry in enumerate(entries):
                            if i >= 4096:
                                title += " · 部分文件"
                                break
                            if (entry.name.startswith(".") or
                                    (filters and not entry.name.lower().endswith(filters)) or
                                    not entry.is_file(follow_symlinks=False)):
                                continue
                            # Filesystem surrogate escapes cannot be drawn as UTF-8 labels.
                            if any(0xd800 <= ord(c) <= 0xdfff for c in entry.name):
                                continue
                            if len(options) >= 256:
                                title += " · 前 256 项"
                                break
                            options.append(entry.name)
                except OSError:
                    self.toast("无法读取目录")
                else:
                    if options:
                        options.sort(key=str.casefold)
                        self._editor = _TouchPopup(name, self._page, title, tuple(options))
                        self._editor.source = root, filters, str(label)
                    else:
                        self.toast("没有匹配的文件")
            if result is not None:
                if on_select is not None:
                    on_select(result)
                return result

        def range_slider(self, label, min=0, max=100, *, step=1, value=None, default=None,
                         on_change=None, key=None, rect=None):
            """Drag either end of an interval. Return (lower, upper), always in order."""
            name, pair = self._state("range", label, key, value,
                                     (min, max) if default is None else default)
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Expected two endpoints")
            a, b = pair
            if any(type(n) is int and abs(n) > 2**53 for n in (min, max, step, a, b)):
                raise ValueError("Integer range endpoints and step must fit exactly in a double")
            if not (min <= a <= b <= max and min < max and step > 0):
                raise ValueError("Expected min <= lower <= upper <= max and step > 0")
            x, y = self._control(rect).range_slider(str(label), a, b, min, max, step, name)
            if all(type(n) is int for n in (min, max, step, a, b)):
                new = (round(x), round(y))
            else:
                # Preserve untouched endpoints and non-grid bounds exactly.
                def clean(old, raw):
                    if raw == old or raw == min or raw == max or step < 1e-9:
                        return raw
                    rounded = round(raw, 9)
                    return rounded if abs(raw-rounded) < step*1e-6 else raw
                new = (clean(a, x), clean(b, y))
            return self._commit(name, (a, b), new, on_change)

        def point(self, *, rect=None, key="point", on_select=None):
            """Return canvas (x, y) once on a tap, otherwise None. rect restricts the hit area."""
            name, _ = self._state("point", "", key, None, None)
            x, y = self._control(rect).point(name)
            if x >= 0:
                if on_select is not None:
                    on_select((x, y))
                return x, y

        def roi(self, *, rect=None, min_size=4, key="roi", on_select=None):
            """Drag in any direction. Return canvas (x,y,w,h) on lift, including both endpoints."""
            name, _ = self._state("roi", "", key, None, None)
            result = self._control(rect).roi(min_size, name)
            if result[2]:
                region = tuple(result)
                if on_select is not None:
                    on_select(region)
                return region

        def image(self, source, *, fit="contain", select=None, min_size=4, key=None,
                  on_select=None, rect=None):
            """Draw a packed ImageBuffer. Optional point or roi selection uses source pixels."""
            if select not in (None, "point", "roi"):
                raise ValueError("select must be 'point', 'roi' or None")
            if on_select is not None and select is None:
                raise ValueError("Provide select when using on_select")
            name = ""
            if select is not None:
                name, _ = self._state("image/" + select, "", key, None, None)
            area = self._control(rect).image(source, fit, select or "", min_size, name)
            if area[2]:
                result = tuple(area[:2]) if select == "point" else tuple(area)
                if on_select is not None:
                    on_select(result)
                return result

        def list(self, items, *, icon="", height=0, key="list", on_select=None):
            """Draw only the visible rows of an indexable sequence. Return tapped index or None."""
            if isinstance(items, (str, bytes, dict)) or not hasattr(items, "__getitem__"):
                raise TypeError("Use an indexable sequence of labels or (label, detail, icon) rows")
            name, _ = self._state("list", "", key, None, None)
            p = self._control()
            self._fetching = True
            try:
                index = p.list(items, len(items), icon, height, name)
            finally:
                self._fetching = False
            if index >= 0:
                if on_select is not None:
                    on_select(index)
                return index

        def tabs(self, items, value=None, *, default=0, on_change=None, key=None, rect=None):
            """Return a zero-based selected index."""
            if isinstance(items, str):
                raise TypeError("Pass a list of tab names")
            items = tuple(map(str, items))
            name, value = self._state("tabs", items, key, value, default)
            new = self._control(rect).tabs(items, value, name)
            return self._commit(name, value, new, on_change)

        def progress(self, current, max=100, *, rect=None):
            if not _math.isfinite(max) or max <= 0:
                raise ValueError("max must be positive and finite")
            self._control(rect).progress(current / max)
            return current

        def toast(self, text, duration=1.2):
            """Show a temporary message on top of this page. Does not block touch input."""
            self._toast_message = str(text)
            self._toast_until = time.monotonic() + duration


class Display:
    """Preview over the active VigIDE session. Existing transports remain available.

    The USB launcher supplies VGP_FD. Otherwise this uses DisplayUDP with its
    usual SSH discovery. With latest=True, USB queues at most one waiting image.
    Do not modify a queued DMA image until flush(), or request copy=True.
    """

    def __init__(self, jpeg_quality=75, *, latest=False, copy=False, mpp_channel=-1):
        if "DisplayUSB" in globals() and DisplayUSB.available():
            self._output = DisplayUSB(jpeg_quality, mpp_channel)
            self.backend = "usb"
        else:
            self._output = DisplayUDP(jpeg_quality=jpeg_quality, mpp_channel=mpp_channel)
            self.backend = "udp"
        self._queue = self.backend == "usb" and bool(latest)
        self._copy = bool(copy)

    def display(self, image):
        if self._queue:
            return self._output.submit(image, copy=self._copy)
        return self._output.display(image)

    def flush(self, timeout_ms=2000):
        return self._output.flush(timeout_ms) if self._queue else True

    def is_initialized(self):
        return self._output.is_initialized()

    def release(self):
        self._output.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


_NativeDisplaySPI = globals().get("DisplaySPI")
_NativeMppRecorder = globals().get("MppRecorder")
_SHORT_GPIO_PIN_PATTERN = re.compile(r"^(?:GPIO)?(?P<bank>\d+)_?(?P<group>[A-Da-d])(?P<index>[0-7])(?:_d)?$")
_GPIO_OFFSET_PIN_PATTERN = re.compile(r"^(?:GPIO)?(?P<bank>\d+)[-:](?P<pin>\d+)$", re.IGNORECASE)
_DEFAULT_DISPLAY_SPI_PINS = ("4A0", "4A1", "4A5", "4A7")
_DEFAULT_DISPLAY_SPI_DC_PIN = "GPIO1_C3"
_DEFAULT_DISPLAY_SPI_RESET_PIN = "GPIO1_C2"


def _video_codec_from_path(filepath, codec="auto"):
    codec_text = str(codec or "auto").strip().lower()
    if codec_text in ("h264", "avc"):
        return "h264"
    if codec_text in ("h265", "hevc"):
        return "h265"
    if codec_text != "auto":
        raise ValueError("codec must be 'auto', 'h264', or 'h265'")

    ext = os.path.splitext(str(filepath))[1].lower()
    return "h265" if ext in (".h265", ".hevc") else "h264"


def _video_container_from_path(filepath):
    ext = os.path.splitext(str(filepath))[1].lower()
    return "mp4" if ext == ".mp4" else "annexb"


def _friendly_video_error(exc):
    text = str(exc)
    for old, new in (
        ("MppRecorder", "video recorder"),
        ("MPP", "video encoder"),
        ("mpp", "video encoder"),
    ):
        text = text.replace(old, new)
    return text


def load_text_chars_from_dict(dict_path):
    dict_path = os.fspath(dict_path)
    chars = []
    seen = set()
    try:
        with open(dict_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                token = line.rstrip("\r\n")
                if line_no == 0:
                    token = token.lstrip("\ufeff")
                if not token:
                    continue
                for ch in token:
                    if ch not in seen:
                        seen.add(ch)
                        chars.append(ch)
    except OSError as exc:
        raise RuntimeError(f"Failed to load PPOCR dictionary chars from '{dict_path}': {exc}") from None

    if not chars:
        raise RuntimeError(f"PPOCR dictionary is empty: '{dict_path}'")
    return "".join(chars)


def set_text_font_for_dict(font_path="", dict_path="", glyph_budget=0):
    if not hasattr(ImageBuffer, "set_text_font"):
        raise RuntimeError("ImageBuffer.set_text_font is not available in this build")

    dict_chars = ""
    if dict_path:
        dict_chars = load_text_chars_from_dict(dict_path)

    ImageBuffer.set_text_font(font_path, dict_chars, int(max(0, glyph_budget)))
    return dict_chars


class VideoRecorder:
    """Simple video writer. Construct once, call write(frame), then close()."""

    def __init__(self, filepath, quality=75, fps=30, codec="auto"):
        if _NativeMppRecorder is None:
            raise RuntimeError("Video recording is not available in this build")
        self.filepath = str(filepath)
        self.codec = _video_codec_from_path(self.filepath, codec)
        self.container = _video_container_from_path(self.filepath)
        try:
            self._recorder = _NativeMppRecorder(
                self.filepath,
                codec=self.codec,
                container=self.container,
                quality=int(quality),
                fps=int(fps),
            )
        except Exception as exc:
            raise RuntimeError(f"VideoRecorder: failed to create recorder. {_friendly_video_error(exc)}") from None

    def write(self, img):
        recorder = getattr(self, "_recorder", None)
        if recorder is None:
            raise RuntimeError("VideoRecorder: recorder is closed")
        try:
            recorder.write(img)
        except Exception as exc:
            raise RuntimeError(f"VideoRecorder: failed to write frame. {_friendly_video_error(exc)}") from None

    def close(self):
        recorder = getattr(self, "_recorder", None)
        if recorder is not None:
            try:
                recorder.close()
            except Exception as exc:
                raise RuntimeError(f"VideoRecorder: failed to close video. {_friendly_video_error(exc)}") from None
            finally:
                self._recorder = None

    def is_open(self):
        return getattr(self, "_recorder", None) is not None

    def is_started(self):
        recorder = getattr(self, "_recorder", None)
        return bool(recorder is not None and recorder.is_open())

    def path(self):
        return self.filepath

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _gpio_offset_to_name(bank, pin):
    bank = int(bank)
    pin = int(pin)
    if pin < 0 or pin > 31:
        raise ValueError(f"invalid GPIO pin offset: {pin}")
    return f"GPIO{bank}_{chr(ord('A') + pin // 8)}{pin % 8}"


def _normalize_pin_name(pin):
    text = str(getattr(pin, "id", pin)).strip()
    match = _SHORT_GPIO_PIN_PATTERN.match(text)
    if match:
        return f"GPIO{int(match.group('bank'))}_{match.group('group').upper()}{int(match.group('index'))}"
    match = _GPIO_OFFSET_PIN_PATTERN.match(text)
    if match:
        return _gpio_offset_to_name(match.group("bank"), match.group("pin"))
    return text


def _pin_name(pin):
    return _normalize_pin_name(pin)


def _looks_like_pin(value):
    if value is None:
        return False
    text = str(getattr(value, "id", value)).strip()
    return bool(_SHORT_GPIO_PIN_PATTERN.match(text) or _GPIO_OFFSET_PIN_PATTERN.match(text))


def _is_int_like(value):
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    text = str(value).strip().replace("_", "")
    return bool(re.match(r"^[+-]?\d+$", text))


def _int_like_value(value):
    return int(str(value).strip().replace("_", ""))


def _split_trailing_int(values):
    values = list(values or [])
    if values and not _looks_like_pin(values[-1]) and _is_int_like(values[-1]):
        return values[:-1], _int_like_value(values[-1])
    return values, None


def _collect_positional_values(id_value, args):
    if _looks_like_pin(id_value):
        return None, [id_value] + list(args)
    return id_value, list(args)


def _looks_like_spi_bus(value):
    if value is None:
        return False
    text = str(value).strip().lower()
    return bool(
        text.startswith("/dev/spidev")
        or re.match(r"^(?:/dev/)?spidev\d+\.\d+$", text)
        or re.match(r"^spi\d+\.\d+$", text)
    )


def _normalize_spi_bus(value):
    if value is None:
        return None
    text = str(value).strip()
    lower = text.lower()
    if lower.startswith("/dev/"):
        return text
    if lower.startswith("spidev"):
        return "/dev/" + text
    if lower.startswith("spi") and "." in lower:
        return "/dev/spidev" + text[3:]
    return text


def _append_pin_names(out, value):
    if value is None:
        return
    if isinstance(value, dict):
        iterable = value.keys()
    elif isinstance(value, (list, tuple, set)):
        iterable = value
    else:
        iterable = (value,)
    for item in iterable:
        if item is not None:
            out.append(_pin_name(item))


def _append_pin_with_role(out, roles, value, role=None):
    before = len(out)
    _append_pin_names(out, value)
    for _ in range(len(out) - before):
        roles.append(role)


def _backend_name(value):
    text = str(value or "auto").strip().lower()
    return text or "auto"


def _displayfb_is_any_active():
    displayfb = globals().get("DisplayFB")
    check = getattr(displayfb, "is_any_active", None)
    if check is None:
        return False
    try:
        return bool(check())
    except Exception:
        return False


def _rect_tuple(value, name="rectangle"):
    try:
        items = tuple(value)
    except TypeError:
        raise ValueError(f"{name} must be a 4-tuple") from None
    if len(items) != 4:
        raise ValueError(f"{name} must be a 4-tuple")
    return tuple(int(item) for item in items)


def _rgb_component(value):
    if isinstance(value, float) and 0.0 <= value <= 1.0:
        value = value * 255.0
    return max(0, min(255, int(round(value))))


def _color_rgb565(color):
    if isinstance(color, bool):
        raise ValueError("color must be RGB565 int or an RGB tuple")
    if isinstance(color, int):
        if color < 0 or color > 0xFFFF:
            raise ValueError("RGB565 color integer must be in 0..0xffff")
        return int(color)
    try:
        values = tuple(color)
    except TypeError:
        raise ValueError("color must be RGB565 int or an RGB tuple") from None
    if len(values) < 3:
        raise ValueError("RGB color tuple must contain at least r, g, b")
    r, g, b = (_rgb_component(values[0]), _rgb_component(values[1]), _rgb_component(values[2]))
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)


_HW_LOAD_WARNED = set()


def _try_load_hw_accel(context):
    try:
        if "HW" not in globals():
            return False
        if HW.is_available():
            return True
        loaded = bool(HW.load())
        if loaded or HW.is_available():
            return True
        message = "visiong_hw.ko is unavailable; falling back to native PIO register transfer."
    except Exception as exc:
        message = f"visiong_hw.ko load failed ({exc}); falling back to native PIO register transfer."

    if context not in _HW_LOAD_WARNED:
        print(f"[{context}] Warning: {message}", file=sys.stderr)
        _HW_LOAD_WARNED.add(context)
    return False


_PERIPHERAL_LOCKS_GUARD = threading.Lock()
_PERIPHERAL_LOCKS = {}


def _peripheral_lock(name):
    with _PERIPHERAL_LOCKS_GUARD:
        lock = _PERIPHERAL_LOCKS.get(name)
        if lock is None:
            lock = threading.RLock()
            _PERIPHERAL_LOCKS[name] = lock
        return lock


def _parse_bus_id(value, prefix):
    if value is None or value == "auto":
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text.isdigit():
        return int(text)
    if prefix == "uart" and text.startswith("serial"):
        prefix_pattern = r"(?:uart|serial)"
    else:
        prefix_pattern = re.escape(prefix)
    match = re.match(rf"^{prefix_pattern}(\d+)(?:\.\d+)?$", text)
    if match:
        return int(match.group(1))
    raise ValueError(f"invalid {prefix.upper()} id: {value!r}")


def _make_status(**kwargs):
    return type("PeripheralStatus", (), kwargs)()


def _cru_hiword_update(cru, offset, shift, width, value):
    mask = ((1 << width) - 1) << shift
    cru.write32(offset, (mask << 16) | ((int(value) << shift) & mask))


def _cru_ungate(cru, offset, bits):
    cru.write32(offset, int(bits) << 16)


def _native_role_hints(role_hints, count, peripheral):
    hints = list(role_hints or [None] * count)
    if len(hints) != count:
        raise ValueError(f"{peripheral} role_hints length must match pins length")
    return ["" if role is None else str(role) for role in hints]


def _infer_spi_from_pins(pinmux, pins, requested_bus=None, requested_cs=None, role_hints=None):
    if len(pins) < 3:
        raise ValueError("SPI pins must include clk/sck, cs, and at least one of mosi/miso")
    native = getattr(pinmux, "_infer_spi_from_pins_native", None)
    if native is None:
        raise RuntimeError("native PinMux SPI inference is unavailable; update _visiong.so")
    bus, chip_select = native(
        pins,
        -1 if requested_bus is None else int(requested_bus),
        -1 if requested_cs is None else int(requested_cs),
        _native_role_hints(role_hints, len(pins), "SPI"),
    )
    return int(bus), int(chip_select)


def _infer_i2c_from_pins(pinmux, pins, requested_bus=None, role_hints=None):
    if len(pins) < 2:
        raise ValueError("I2C pins must include scl and sda")
    native = getattr(pinmux, "_infer_i2c_from_pins_native", None)
    if native is None:
        raise RuntimeError("native PinMux I2C inference is unavailable; update _visiong.so")
    (bus,) = native(
        pins,
        -1 if requested_bus is None else int(requested_bus),
        _native_role_hints(role_hints, len(pins), "I2C"),
    )
    return int(bus)


def _infer_uart_from_pins(pinmux, pins, requested_bus=None, role_hints=None):
    if not pins:
        raise ValueError("UART pins must include at least tx or rx")
    native = getattr(pinmux, "_infer_uart_from_pins_native", None)
    if native is None:
        raise RuntimeError("native PinMux UART inference is unavailable; update _visiong.so")
    (bus,) = native(
        pins,
        -1 if requested_bus is None else int(requested_bus),
        _native_role_hints(role_hints, len(pins), "UART"),
    )
    return int(bus)


def _infer_pwm_from_pin(pinmux, pin, requested_channel=None):
    native = getattr(pinmux, "_infer_pwm_from_pin_native", None)
    if native is None:
        raise RuntimeError("native PinMux PWM inference is unavailable; update _visiong.so")
    (channel,) = native(_pin_name(pin), -1 if requested_channel is None else int(requested_channel))
    return int(channel)


_GPIO_PIN_PATTERN = re.compile(r"^GPIO(?P<bank>\d+)_?(?P<group>[A-Da-d])(?P<index>[0-7])$")


def _parse_gpio_pin(pin):
    text = _pin_name(pin).strip()
    match = _GPIO_PIN_PATTERN.match(text)
    if not match:
        raise ValueError(f"invalid GPIO pin name: {pin!r}; expected GPIO1_C3")
    bank = int(match.group("bank"))
    pin_index = (ord(match.group("group").upper()) - ord("A")) * 8 + int(match.group("index"))
    if bank < 0 or bank > 4:
        raise ValueError(f"GPIO bank out of range for RV1103/RV1106: {bank}")
    return bank, pin_index


def _gpio_half_offset(low_offset, pin):
    return low_offset if pin < 16 else low_offset + 4, pin & 0x0F


class Pin:
    IN = "input"
    OUT = "output"
    ALT = "alt"
    IRQ_RISING = 0x01
    IRQ_FALLING = 0x02
    IRQ_BOTH = IRQ_RISING | IRQ_FALLING
    PULL_UP = "pull_up"
    PULL_DOWN = "pull_down"
    PULL_NONE = "disable"
    OPEN_DRAIN = "open_drain"
    OPEN_SOURCE = "open_source"
    PUSH_PULL = "push_pull"

    def __init__(
        self,
        pin,
        mode=None,
        pull=None,
        value=0,
        function=None,
        drive=None,
        *,
        backend="auto",
        fast=None,
    ):
        self.id = pin
        self.backend = "reg" if fast is True else _backend_name(backend)
        self._pinmux = PinMux()
        self._requested = False
        self._reg = None
        self._bank = None
        self._pin = None
        self._fast_gpio = False
        self._direction = None
        self._irq_thread = None
        self._irq_stop = threading.Event()
        self._irq_pipe_r = None
        self._irq_pipe_w = None
        self._irq_handler = None
        self._last_irq_event = None
        self._irq_error = None
        if function is not None:
            self.init(mode=self.ALT, function=function)
        elif mode is not None:
            self.init(mode=mode, pull=pull, value=value, drive=drive)

    @staticmethod
    def _edge_from_trigger(trigger):
        if trigger is None:
            return "both"
        if isinstance(trigger, str):
            text = trigger.strip().lower()
            if text in ("rise", "rising"):
                return "rising"
            if text in ("fall", "falling"):
                return "falling"
            if text in ("both", "any"):
                return "both"
            if text in ("none", "off", "disable", "disabled"):
                return "none"
            raise ValueError("Pin IRQ trigger must be rising, falling, both, or none")
        value = int(trigger)
        rising = bool(value & Pin.IRQ_RISING)
        falling = bool(value & Pin.IRQ_FALLING)
        if rising and falling:
            return "both"
        if rising:
            return "rising"
        if falling:
            return "falling"
        return "none"

    def _close_reg_gpio(self):
        if self._reg is not None:
            self._reg.close()
            self._reg = None
        self._fast_gpio = False

    def _open_reg_gpio(self):
        if self._reg is None:
            self._bank, self._pin = _parse_gpio_pin(self.id)
            self._reg = Reg(f"gpio{self._bank}")
        return self._reg

    def _write_reg_gpio_bit(self, low_offset, value):
        if self._pin is None:
            self._open_reg_gpio()
        offset, bit = _gpio_half_offset(low_offset, self._pin)
        self._reg.write32(offset, (1 << (bit + 16)) | ((1 if value else 0) << bit))

    def _read_reg_gpio_bit(self):
        if self._pin is None:
            self._open_reg_gpio()
        if self._direction == self.OUT:
            offset, bit = _gpio_half_offset(0x00, self._pin)
            return 1 if (self._reg.read32(offset) & (1 << bit)) else 0
        return 1 if (self._reg.read32(0x70) & (1 << self._pin)) else 0

    def level(self):
        if self._fast_gpio:
            if self._pin is None:
                self._open_reg_gpio()
            return 1 if (self._reg.read32(0x70) & (1 << self._pin)) else 0
        return self.value()

    def _init_reg_gpio(self, mode=None, pull=None, value=0, drive=None):
        if self._requested:
            self._pinmux.gpio_release_line(self.id)
            self._requested = False
        self._pinmux.set_function(self.id, "gpio")
        if pull is not None:
            self._pinmux.set_pull(self.id, pull)
        if drive is not None:
            if isinstance(drive, int):
                self._pinmux.set_drive_strength(self.id, drive)
        self._open_reg_gpio()
        direction = self.OUT if mode == self.OUT else self.IN
        if direction == self.OUT:
            self._write_reg_gpio_bit(0x00, value)
            self._write_reg_gpio_bit(0x08, 1)
        else:
            self._write_reg_gpio_bit(0x08, 0)
        self._direction = direction
        self._fast_gpio = True
        return self

    def init(self, mode=None, pull=None, value=0, function=None, drive=None, edge=None, backend=None, fast=None):
        self._stop_irq_thread()
        if backend is not None:
            self.backend = _backend_name(backend)
        if fast is True:
            self.backend = "reg"
        if function is not None or mode == self.ALT:
            if function is None:
                raise ValueError("Pin ALT mode requires function='...'")
            if self._requested:
                self._pinmux.gpio_release_line(self.id)
                self._requested = False
            self._close_reg_gpio()
            self._pinmux.set_function(self.id, function)
            return self

        edge = self._edge_from_trigger(edge) if edge is not None else "none"
        if self.backend in ("reg", "register", "direct", "mmio") and edge == "none":
            return self._init_reg_gpio(mode=mode, pull=pull, value=value, drive=drive)

        self._close_reg_gpio()

        cfg = GpioLineConfig()
        cfg.direction = self.OUT if mode == self.OUT else self.IN
        cfg.bias = pull or "default"
        cfg.default_value = 1 if value else 0
        cfg.edge = edge
        if drive is not None:
            cfg.drive = drive
        cfg.consumer = "visiong-pin"
        self._pinmux.gpio_request_line(self.id, cfg)
        self._requested = True
        self._direction = cfg.direction
        return self

    def value(self, value=None):
        if self._fast_gpio:
            if value is None:
                return self._read_reg_gpio_bit()
            self._write_reg_gpio_bit(0x00, value)
            return None
        if value is None:
            return self._pinmux.gpio_get_value(self.id)
        self._pinmux.gpio_set_value(self.id, 1 if value else 0)
        return None

    def on(self):
        self.value(1)

    def off(self):
        self.value(0)

    high = on
    low = off

    def toggle(self):
        value = 0 if self.value() else 1
        self.value(value)
        return value

    def irq(self, handler=None, trigger=None, *, pull=None, hard=False):
        del hard
        edge = self._edge_from_trigger(trigger)
        self._stop_irq_thread()
        if self._requested:
            self._pinmux.gpio_release_line(self.id)
            self._requested = False
        self._close_reg_gpio()
        if edge == "none":
            self._irq_handler = None
            return self

        cfg = GpioLineConfig()
        cfg.direction = self.IN
        cfg.bias = pull or "default"
        cfg.edge = edge
        cfg.consumer = "visiong-pin-irq"
        if not self._pinmux.gpio_request_line(self.id, cfg):
            raise RuntimeError(f"failed to request GPIO IRQ line {self.id}")
        self._requested = True
        self._irq_handler = handler
        self._irq_error = None
        if handler is not None:
            self._irq_stop.clear()
            self._ensure_irq_pipe()
            self._irq_thread = threading.Thread(target=self._irq_loop, name=f"visiong-irq-{self.id}", daemon=True)
            self._irq_thread.start()
        return self

    def _irq_loop(self):
        try:
            while not self._irq_stop.is_set():
                if self._irq_pipe_r is not None and hasattr(self._pinmux, "gpio_wait_event_cancelable"):
                    event = self._pinmux.gpio_wait_event_cancelable(self.id, self._irq_pipe_r, -1)
                    if getattr(event, "cancelled", False) or self._irq_stop.is_set():
                        break
                    if not event or event.timed_out:
                        continue
                    self._last_irq_event = event
                else:
                    event = self.wait_irq(-1)
                    if self._irq_stop.is_set():
                        break
                    if not event:
                        continue
                handler = self._irq_handler
                if handler is not None:
                    handler(self)
        except Exception as exc:
            if not self._irq_stop.is_set():
                self._irq_error = exc

    def _stop_irq_thread(self):
        thread = self._irq_thread
        if thread is not None:
            self._irq_stop.set()
            self._signal_irq_stop()
            if threading.current_thread() is not thread:
                thread.join(timeout=2.0)
                if thread.is_alive():
                    raise RuntimeError(f"IRQ thread for {self.id} did not stop")
                self._close_irq_pipe()
            self._irq_thread = None
        else:
            self._signal_irq_stop()

    def _ensure_irq_pipe(self):
        if self._irq_pipe_r is not None and self._irq_pipe_w is not None:
            return
        flags = getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
        if hasattr(os, "pipe2"):
            read_fd, write_fd = os.pipe2(flags)
        else:
            read_fd, write_fd = os.pipe()
            try:
                os.set_inheritable(read_fd, False)
                os.set_inheritable(write_fd, False)
            except Exception:
                pass
            try:
                os.set_blocking(read_fd, False)
                os.set_blocking(write_fd, False)
            except Exception:
                pass
        self._irq_pipe_r = read_fd
        self._irq_pipe_w = write_fd

    def _signal_irq_stop(self):
        if self._irq_pipe_w is None:
            return
        try:
            os.write(self._irq_pipe_w, b"\0")
        except BlockingIOError:
            pass
        except OSError:
            pass

    def _close_irq_pipe(self):
        for attr in ("_irq_pipe_r", "_irq_pipe_w"):
            fd = getattr(self, attr)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)

    def irq_error(self):
        return self._irq_error

    def wait_irq(self, timeout_ms=-1):
        event = self._pinmux.gpio_wait_event(self.id, int(timeout_ms))
        if not event or event.timed_out:
            return None
        self._last_irq_event = event
        return event

    def irq_event(self):
        return self._last_irq_event

    def deinit(self):
        self._stop_irq_thread()
        if self._requested:
            self._pinmux.gpio_release_line(self.id)
            self._requested = False
        self._close_irq_pipe()
        self._close_reg_gpio()
        self._pinmux.close()

    close = deinit

    def __repr__(self):
        backend = "reg" if self._fast_gpio else "gpiochip"
        return f"Pin('{self.id}', backend='{backend}')"


def _write_sysfs(path, value):
    try:
        with open(path, "w", encoding="ascii") as f:
            f.write(str(value))
        return True
    except OSError:
        return False


def _driver_name(link_path):
    try:
        if not os.path.islink(link_path):
            return ""
        return os.path.basename(os.path.realpath(link_path))
    except OSError:
        return ""


def _wait_path(path, attempts=20, delay=0.01):
    for _ in range(int(attempts)):
        if os.path.exists(path):
            return True
        time.sleep(float(delay))
    return os.path.exists(path)


def _spi_child_name(bus, chip_select):
    return f"spi{int(bus)}.{int(chip_select)}"


def _spi_platform_device(bus):
    return {0: "ff500000.spi", 1: "ff510000.spi"}.get(int(bus), "")


class SPI:
    MSB = 0
    LSB = 1

    def __init__(
        self,
        id=None,
        *args,
        baudrate=50_000_000,
        polarity=0,
        phase=0,
        bits=8,
        clk=None,
        sck=None,
        mosi=None,
        miso=None,
        cs=None,
        pins=None,
        chip_select=None,
        bind=False,
        backend="auto",
        source_clock_hz=200_000_000,
        dummy=0xFF,
    ):
        self.id = id
        self.baudrate = baudrate
        self.polarity = polarity
        self.phase = phase
        self.bits = bits
        self.backend = _backend_name(backend)
        self.source_clock_hz = source_clock_hz
        self.dummy = int(dummy) & 0xFF
        self._pinmux = PinMux()
        self._fd = None
        self._hw_reg = None
        self._hw_reg_unavailable = False
        self._reg_backend = False
        self._released_spi_child = ""
        self._released_spi_driver = ""
        self._released_spi_driver_path = ""
        self._released_platform_device = ""
        self._released_platform_driver = ""
        self._released_platform_driver_path = ""

        id, positional_pins = _collect_positional_values(id, args)
        positional_pins, positional_baudrate = _split_trailing_int(positional_pins)
        if positional_baudrate is not None:
            baudrate = positional_baudrate
        if positional_pins:
            if len(positional_pins) not in (3, 4):
                raise ValueError("SPI positional pins must contain clk/sck, cs, and mosi or miso")
        self.baudrate = int(baudrate)

        pin_list = []
        role_hints = []
        _append_pin_with_role(pin_list, role_hints, pins, None)
        _append_pin_with_role(pin_list, role_hints, positional_pins, None)
        for pin, role in (
            (clk if clk is not None else sck, "clk"),
            (mosi, "mosi"),
            (miso, "miso"),
            (cs, "cs"),
        ):
            _append_pin_with_role(pin_list, role_hints, pin, role)

        requested_bus = _parse_bus_id(id, "spi")
        if pin_list:
            bus, inferred_cs = _infer_spi_from_pins(self._pinmux, pin_list, requested_bus, chip_select, role_hints)
            chip_select = inferred_cs
            self.id = bus
            self.status = self._pinmux.spi(bus, pin_list, chip_select=chip_select, bind_spidev=bind)
        elif requested_bus is not None:
            chip_select = 0 if chip_select is None else int(chip_select)
            self.id = requested_bus
            self.status = _make_status(
                ok=False,
                bus=requested_bus,
                chip_select=chip_select,
                device=f"spi{requested_bus}.{chip_select}",
                dev_path=f"/dev/spidev{requested_bus}.{chip_select}",
                group="",
                pins=[],
            )
        else:
            raise ValueError("SPI requires pins when id is omitted; use SPI(clk=..., mosi=..., cs=...)")
        self.path = self.status.dev_path
        self._lock = _peripheral_lock(f"spi{self.status.bus}")
        if self.backend in ("spidev", "linux", "dev") or (
            bind and self.backend == "auto" and os.path.exists(self.path)
        ):
            self._open_spidev()
        elif self.backend in ("auto", "reg", "register", "direct"):
            self._reg_backend = True
        else:
            raise ValueError("SPI backend must be auto, reg, register, direct, spidev, or linux")

    def _release_reg_drivers(self):
        child = _spi_child_name(self.status.bus, self.status.chip_select)
        child_link = f"/sys/bus/spi/devices/{child}/driver"
        child_driver = _driver_name(child_link)
        if child_driver and not self._released_spi_child:
            if _write_sysfs(f"/sys/bus/spi/drivers/{child_driver}/unbind", child):
                self._released_spi_child = child
                self._released_spi_driver = child_driver
                self._released_spi_driver_path = f"/sys/bus/spi/drivers/{child_driver}"
                print(
                    f"[SPI] Warning: released {child} from SPI driver {child_driver} for register SPI.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[SPI] Warning: failed to release {child} from SPI driver {child_driver}; continuing.",
                    file=sys.stderr,
                )

        platform = _spi_platform_device(self.status.bus)
        platform_driver = _driver_name(f"/sys/bus/platform/devices/{platform}/driver") if platform else ""
        if platform_driver and not self._released_platform_device:
            if _write_sysfs(f"/sys/bus/platform/drivers/{platform_driver}/unbind", platform):
                self._released_platform_device = platform
                self._released_platform_driver = platform_driver
                self._released_platform_driver_path = f"/sys/bus/platform/drivers/{platform_driver}"
                print(
                    f"[SPI] Warning: released platform SPI device {platform} from driver {platform_driver} "
                    "for register SPI DMA.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[SPI] Warning: failed to release platform SPI device {platform} from driver "
                    f"{platform_driver}; continuing.",
                    file=sys.stderr,
                )

    def _restore_reg_drivers(self):
        if self._hw_reg is not None and self._hw_reg.available():
            try:
                self._hw_reg._spi_reg_release(self.status.bus)
            except OSError:
                pass

        if self._released_platform_device:
            current = _driver_name(f"/sys/bus/platform/devices/{self._released_platform_device}/driver")
            if current != self._released_platform_driver:
                if current:
                    _write_sysfs(f"/sys/bus/platform/drivers/{current}/unbind", self._released_platform_device)
                if not _write_sysfs(
                    os.path.join(self._released_platform_driver_path, "bind"),
                    self._released_platform_device,
                ):
                    print(
                        f"[SPI] Warning: failed to restore platform SPI device "
                        f"{self._released_platform_device} to driver {self._released_platform_driver}.",
                        file=sys.stderr,
                    )
                else:
                    _wait_path(f"/sys/bus/spi/devices/{_spi_child_name(self.status.bus, self.status.chip_select)}")
            self._released_platform_device = ""
            self._released_platform_driver = ""
            self._released_platform_driver_path = ""

        if self._released_spi_child:
            current = _driver_name(f"/sys/bus/spi/devices/{self._released_spi_child}/driver")
            if current != self._released_spi_driver:
                if current:
                    _write_sysfs(f"/sys/bus/spi/drivers/{current}/unbind", self._released_spi_child)
                override_path = f"/sys/bus/spi/devices/{self._released_spi_child}/driver_override"
                _write_sysfs(override_path, self._released_spi_driver + "\n")
                if not _write_sysfs(os.path.join(self._released_spi_driver_path, "bind"), self._released_spi_child):
                    print(
                        f"[SPI] Warning: failed to restore {self._released_spi_child} to SPI driver "
                        f"{self._released_spi_driver}.",
                        file=sys.stderr,
                    )
                else:
                    _write_sysfs(override_path, "\n")
            self._released_spi_child = ""
            self._released_spi_driver = ""
            self._released_spi_driver_path = ""

    def _open_spidev(self):
        import fcntl
        import struct

        self._fd = os.open(self.path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
        mode = (1 if self.phase else 0) | (2 if self.polarity else 0)
        fcntl.ioctl(self._fd, 0x40016B01, struct.pack("B", mode))
        fcntl.ioctl(self._fd, 0x40016B03, struct.pack("B", self.bits))
        fcntl.ioctl(self._fd, 0x40046B04, struct.pack("I", self.baudrate))

    def init(self, *, baudrate=None, polarity=None, phase=None, bits=None):
        if baudrate is not None:
            self.baudrate = baudrate
        if polarity is not None:
            self.polarity = polarity
        if phase is not None:
            self.phase = phase
        if bits is not None:
            self.bits = bits
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if not self._reg_backend and os.path.exists(self.path):
            self._open_spidev()
        return self

    def write(self, data):
        if self._fd is None and self._reg_backend:
            with self._lock:
                return self._transfer_reg(bytes(data), 0, tx_only=True)
        if self._fd is None:
            raise RuntimeError(f"{self.path} is not open; use backend='reg' or bind=True for SPI.write()")
        return os.write(self._fd, bytes(data))

    def _transfer_reg_fast(self, tx_data, rx_len=0, *, tx_only=False):
        if self._hw_reg_unavailable:
            return None
        try:
            if self._hw_reg is None:
                _try_load_hw_accel("SPI")
                self._hw_reg = HW(required=False, autoload=False)
            if not self._hw_reg.available():
                self._hw_reg_unavailable = True
                return None
            mode = (1 if self.phase else 0) | (2 if self.polarity else 0)
            return self._hw_reg._spi_reg_transfer(
                int(self.status.bus),
                int(self.status.chip_select),
                tx_data,
                rx_len,
                tx_only=tx_only,
                speed_hz=int(self.baudrate),
                source_clock_hz=int(self.source_clock_hz),
                mode=mode,
                bits_per_word=int(self.bits),
                dummy=self.dummy,
            )
        except OSError as exc:
            if getattr(exc, "errno", None) in (19, 25, 38, 45, 95):
                self._hw_reg_unavailable = True
                return None
            raise

    def _transfer_reg(self, tx_data, rx_len=0, *, tx_only=False):
        if self.bits != 8:
            raise ValueError("register SPI currently supports bits=8 only")
        tx_data = bytes(tx_data)
        rx_len = int(rx_len)
        if rx_len < 0:
            raise ValueError("rx_len must be >= 0")
        if not tx_data and not rx_len:
            return b"" if not tx_only else 0
        self._release_reg_drivers()
        fast = self._transfer_reg_fast(tx_data, rx_len, tx_only=tx_only)
        if fast is not None:
            return fast
        mode = (1 if self.phase else 0) | (2 if self.polarity else 0)
        return _spi_reg_pio_transfer_native(
            int(self.status.bus),
            int(self.status.chip_select),
            tx_data,
            rx_len,
            tx_only=tx_only,
            speed_hz=int(self.baudrate),
            source_clock_hz=int(self.source_clock_hz),
            mode=mode,
            bits_per_word=int(self.bits),
            dummy=self.dummy,
        )

    def read(self, nbytes, write=0xFF):
        if self._fd is None and self._reg_backend:
            with self._lock:
                return self._transfer_reg(bytes([int(write) & 0xFF]) * int(nbytes), int(nbytes))
        if self._fd is None:
            raise RuntimeError(f"{self.path} is not open")
        return os.read(self._fd, nbytes)

    def readinto(self, buf, write=0xFF):
        data = self.read(len(buf), write=write)
        buf[: len(data)] = data
        return len(data)

    def write_readinto(self, write_buf, read_buf):
        if self._fd is None and self._reg_backend:
            with self._lock:
                data = self._transfer_reg(bytes(write_buf), len(read_buf))
            read_buf[: len(data)] = data
            return None
        if self._fd is None:
            raise RuntimeError(f"{self.path} is not open")
        import fcntl
        import struct

        tx = bytes(write_buf)
        count = max(len(tx), len(read_buf))
        if len(tx) < count:
            tx += bytes([self.dummy]) * (count - len(tx))
        rx = ctypes.create_string_buffer(count)
        tx_buf = ctypes.create_string_buffer(tx)
        transfer = struct.pack(
            "QQIIHBBI",
            ctypes.addressof(tx_buf),
            ctypes.addressof(rx),
            count,
            self.baudrate,
            0,
            self.bits,
            0,
            0,
        )
        fcntl.ioctl(self._fd, 0x40206B00, transfer)
        read_buf[:] = rx.raw[: len(read_buf)]
        return None

    def transfer(self, data, read=None):
        rx_len = len(data) if read is None else int(read)
        out = bytearray(rx_len)
        self.write_readinto(data, out)
        return bytes(out)

    xfer = transfer

    def send(self, data):
        return self.write(data)

    def recv(self, nbytes, write=0xFF):
        return self.read(nbytes, write=write)

    def display(self, **kwargs):
        kwargs.setdefault("spi", self)
        kwargs.setdefault("backend", "reg" if self._reg_backend else "auto")
        kwargs.setdefault("speed_hz", self.baudrate)
        return DisplaySPI(**kwargs)

    def mmio(self):
        return Reg(f"spi{self.status.bus}")

    def deinit(self):
        self._restore_reg_drivers()
        if self._hw_reg is not None:
            self._hw_reg.close()
            self._hw_reg = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self._pinmux.close()

    close = deinit

    def __repr__(self):
        return f"SPI({self.id}, path='{self.path}', group='{self.status.group}')"


class DisplaySPI:
    __doc__ = """SPI display output for ST7789-compatible panels.

    Accepts either an existing SPI object, SPI pins, or the legacy spi_bus
    argument. Pin based construction is preferred for RV1103/RV1106 because
    the bus and chip-select can be inferred from the pinmux table.
    """

    def __init__(
        self,
        *args,
        chip_model="ST7789",
        spi=None,
        spi_bus=None,
        width=240,
        height=320,
        rotation_degrees=90,
        dc_pin=_DEFAULT_DISPLAY_SPI_DC_PIN,
        reset_pin=_DEFAULT_DISPLAY_SPI_RESET_PIN,
        backlight_pin="",
        speed_hz=50_000_000,
        baudrate=None,
        x_offset=0,
        y_offset=0,
        bgr=False,
        invert=False,
        spi_mode=0,
        bits_per_word=8,
        transfer_chunk_size=4096,
        multi_buffering=True,
        buffer_count=3,
        backend="auto",
        source_clock_hz=200_000_000,
        clk=None,
        sck=None,
        mosi=None,
        miso=None,
        cs=None,
        pins=None,
        chip_select=None,
        bind=False,
        polarity=0,
        phase=0,
        dummy=0xFF,
    ):
        if _NativeDisplaySPI is None:
            raise RuntimeError("native DisplaySPI backend is unavailable")
        if _displayfb_is_any_active() and _backend_name(backend) in ("reg", "register", "direct"):
            raise RuntimeError("DisplaySPI requires DisplayFB.release() first when using the register/direct SPI backend")
        if baudrate is not None:
            speed_hz = baudrate

        values = list(args)
        if values and not _looks_like_pin(values[0]) and not _looks_like_spi_bus(values[0]):
            chip_model = values.pop(0)
        if values and _looks_like_spi_bus(values[0]):
            spi_bus = values.pop(0)
        values, positional_speed = _split_trailing_int(values)
        if positional_speed is not None:
            speed_hz = positional_speed
        if values and len(values) not in (3, 4):
            raise ValueError("DisplaySPI positional SPI pins must contain clk/sck, cs, and mosi or miso")

        self._spi = None
        self._owns_spi = False
        self._impl = None

        if spi is not None and values:
            raise ValueError("DisplaySPI accepts either spi= or positional SPI pins, not both")
        if spi is not None and any(value is not None for value in (clk, sck, mosi, miso, cs, pins)):
            raise ValueError("DisplaySPI accepts either spi= or SPI pin arguments, not both")

        pin_args_supplied = values or pins is not None or any(value is not None for value in (clk, sck, mosi, miso, cs))
        if spi is None and spi_bus is None and not pin_args_supplied:
            values = list(_DEFAULT_DISPLAY_SPI_PINS)
            pin_args_supplied = True

        if spi is None and pin_args_supplied:
            spi_args = values
            self._spi = SPI(
                *spi_args,
                baudrate=speed_hz,
                polarity=polarity,
                phase=phase,
                bits=bits_per_word,
                clk=clk,
                sck=sck,
                mosi=mosi,
                miso=miso,
                cs=cs,
                pins=pins,
                chip_select=chip_select,
                bind=False,
                backend="reg",
                source_clock_hz=source_clock_hz,
                dummy=dummy,
            )
            self._owns_spi = True
        elif spi is not None:
            self._spi = spi

        if self._spi is not None:
            spi_bus = getattr(self._spi, "path", spi_bus)
            speed_hz = int(getattr(self._spi, "baudrate", speed_hz))
            source_clock_hz = int(getattr(self._spi, "source_clock_hz", source_clock_hz))
            if backend == "auto" and getattr(self._spi, "_reg_backend", False):
                backend = "reg"

        spi_bus = _normalize_spi_bus(spi_bus)
        if spi_bus is None:
            raise ValueError("DisplaySPI requires spi=, SPI pins, or spi_bus")
        dc_pin = _pin_name(dc_pin) if dc_pin else ""
        reset_pin = _pin_name(reset_pin) if reset_pin else ""
        backlight_pin = _pin_name(backlight_pin) if backlight_pin else ""

        try:
            if _backend_name(backend) in ("auto", "reg", "register", "direct"):
                _try_load_hw_accel("DisplaySPI")
            self._impl = _NativeDisplaySPI(
                chip_model=chip_model,
                spi_bus=spi_bus,
                width=width,
                height=height,
                rotation_degrees=rotation_degrees,
                dc_pin=dc_pin,
                reset_pin=reset_pin,
                backlight_pin=backlight_pin,
                speed_hz=speed_hz,
                x_offset=x_offset,
                y_offset=y_offset,
                bgr=bgr,
                invert=invert,
                spi_mode=spi_mode,
                bits_per_word=bits_per_word,
                transfer_chunk_size=transfer_chunk_size,
                multi_buffering=multi_buffering,
                buffer_count=buffer_count,
                backend=backend,
                source_clock_hz=source_clock_hz,
            )
        except Exception:
            if self._owns_spi and self._spi is not None:
                self._spi.deinit()
                self._spi = None
                self._owns_spi = False
            raise

    def __getattr__(self, name):
        impl = self.__dict__.get("_impl")
        if impl is None:
            raise AttributeError(name)
        return getattr(impl, name)

    def display(self, frame, roi=None):
        if roi is None:
            return self._impl.display(frame)
        return self._impl.display(frame, _rect_tuple(roi, "roi"))

    def display_area(self, frame, x=0, y=0, roi=None):
        if roi is None:
            return self._impl.display_area(frame, int(x), int(y))
        return self._impl.display_area(frame, int(x), int(y), _rect_tuple(roi, "roi"))

    def draw_rgb565(self, x, y, w, h, data, stride_bytes=0, source_is_native_endian=True):
        return self._impl.draw_rgb565(
            int(x),
            int(y),
            int(w),
            int(h),
            data,
            0 if stride_bytes is None else int(stride_bytes),
            bool(source_is_native_endian),
        )

    def draw_pixel(self, x, y, color=0xFFFF):
        return self._impl.draw_pixel(int(x), int(y), _color_rgb565(color))

    def draw_line(self, x0, y0, x1, y1, color=0xFFFF, thickness=1):
        return self._impl.draw_line(int(x0), int(y0), int(x1), int(y1), _color_rgb565(color), int(thickness))

    def draw_rectangle(self, x, y=None, w=None, h=None, color=0xFFFF, thickness=1, fill=False):
        if isinstance(x, (list, tuple)):
            rect = _rect_tuple(x, "rectangle")
            if y is not None:
                color = y
            if w is not None:
                thickness = w
            if h is not None:
                fill = h
            x, y, w, h = rect
        elif y is None or w is None or h is None:
            raise TypeError("draw_rectangle() requires x, y, w, h or a rectangle tuple")
        thickness = int(thickness)
        if thickness < 0:
            fill = True
            thickness = 1
        return self._impl.draw_rectangle(int(x), int(y), int(w), int(h), _color_rgb565(color), thickness, bool(fill))

    def draw_circle(self, cx, cy, radius, color=0xFFFF, thickness=1, fill=False):
        thickness = int(thickness)
        if thickness < 0:
            fill = True
            thickness = 1
        return self._impl.draw_circle(int(cx), int(cy), int(radius), _color_rgb565(color), thickness, bool(fill))

    def draw_cross(self, cx, cy, color=0xFFFF, size=5, thickness=1):
        return self._impl.draw_cross(int(cx), int(cy), _color_rgb565(color), int(size), int(thickness))

    def clear(self, color=0):
        return self._impl.clear(_color_rgb565(color))

    def draw(self, *args, **kwargs):
        if not args:
            raise TypeError("draw() requires an ImageBuffer or a primitive name")
        primitive = args[0]
        if not isinstance(primitive, str):
            return self.display_area(*args, **kwargs)
        name = primitive.strip().lower().replace("-", "_")
        rest = args[1:]
        if name in ("image", "frame", "buffer", "area", "display_area"):
            return self.display_area(*rest, **kwargs)
        if name in ("rgb565", "bitmap", "raw"):
            return self.draw_rgb565(*rest, **kwargs)
        if name in ("pixel", "point"):
            return self.draw_pixel(*rest, **kwargs)
        if name in ("line",):
            return self.draw_line(*rest, **kwargs)
        if name in ("rect", "rectangle", "box"):
            return self.draw_rectangle(*rest, **kwargs)
        if name in ("circle",):
            return self.draw_circle(*rest, **kwargs)
        if name in ("cross",):
            return self.draw_cross(*rest, **kwargs)
        raise ValueError("unknown DisplaySPI draw primitive: " + primitive)

    def release(self):
        impl = self._impl
        self._impl = None
        try:
            if impl is not None:
                release = getattr(impl, "release", None)
                if release is not None:
                    release()
                else:
                    close = getattr(impl, "close", None)
                    if close is not None:
                        close()
        finally:
            if self._owns_spi and self._spi is not None:
                self._spi.deinit()
                self._spi = None
                self._owns_spi = False

    close = release
    deinit = release

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def __repr__(self):
        return f"DisplaySPI(spi={self._spi!r})"


class UART:
    def __init__(
        self,
        id=None,
        *args,
        baudrate=115200,
        tx=None,
        rx=None,
        rts=None,
        cts=None,
        pins=None,
        timeout=0,
        bind=False,
        backend="auto",
        bits=8,
        parity=None,
        stop=1,
        flow=0,
        loopback=False,
        source_clock_hz=24_000_000,
    ):
        self.id = id
        self.baudrate = baudrate
        self.timeout = timeout
        self.backend = _backend_name(backend)
        self.bits = int(bits)
        self.parity = parity
        self.stop = stop
        self.flow = flow
        self.loopback_mode = bool(loopback)
        self.source_clock_hz = int(source_clock_hz)
        self._pinmux = PinMux()
        self._fd = None
        self._reg = None
        self._cru = None

        id, positional_pins = _collect_positional_values(id, args)
        positional_pins, positional_baudrate = _split_trailing_int(positional_pins)
        if positional_baudrate is not None:
            baudrate = positional_baudrate
        if positional_pins:
            if len(positional_pins) > 4:
                raise ValueError("UART positional pins must include up to four UART pins")

        self.baudrate = int(baudrate)

        pin_list = []
        role_hints = []
        _append_pin_with_role(pin_list, role_hints, pins, None)
        _append_pin_with_role(pin_list, role_hints, positional_pins, None)
        for pin, role in ((tx, "tx"), (rx, "rx"), (rts, "rts"), (cts, "cts")):
            _append_pin_with_role(pin_list, role_hints, pin, role)

        requested_bus = _parse_bus_id(id, "uart")
        if pin_list:
            bus = _infer_uart_from_pins(self._pinmux, pin_list, requested_bus, role_hints)
            self.id = bus
            self.status = self._pinmux.uart(bus, pin_list, bind_driver=bind)
        elif requested_bus is not None:
            self.id = requested_bus
            self.status = _make_status(
                ok=False,
                bus=requested_bus,
                device=f"uart{requested_bus}",
                dev_path=f"/dev/ttyS{requested_bus}",
                group="",
                pins=[],
            )
        else:
            raise ValueError("UART requires pins when id is omitted; use UART(tx=..., rx=...)")
        self.path = self.status.dev_path
        self._lock = _peripheral_lock(f"uart{self.status.bus}")
        if self.backend in ("linux", "dev", "tty") or (bind and self.backend == "auto" and os.path.exists(self.path)):
            self._open_uart()
        elif self.backend in ("auto", "reg", "register", "direct"):
            self._reg = Reg(f"uart{self.status.bus}")
            self._enable_register_clock()
            self._open_register_uart()
        else:
            raise ValueError("UART backend must be auto, reg, register, direct, linux, dev, or tty")

    def _open_uart(self):
        import termios

        self._fd = os.open(self.path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
        attrs = termios.tcgetattr(self._fd)
        speed = getattr(termios, f"B{self.baudrate}", termios.B115200)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CLOCAL | termios.CREAD
        attrs[3] = 0
        attrs[4] = speed
        attrs[5] = speed
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = max(0, int(self.timeout * 10))
        termios.tcsetattr(self._fd, termios.TCSANOW, attrs)

    def _enable_register_clock(self):
        self._cru = Reg("cru")
        bus = int(self.status.bus)
        top = 0x10000
        source_gate = {
            0: [(top + 0x800, (1 << 11) | (1 << 13))],
            1: [(top + 0x800, (1 << 14) | (1 << 15)), (top + 0x804, 1 << 0)],
            2: [(top + 0x804, (1 << 1) | (1 << 3))],
            3: [(top + 0x804, (1 << 4) | (1 << 6))],
            4: [(top + 0x804, (1 << 7) | (1 << 9))],
            5: [(top + 0x804, (1 << 10) | (1 << 12))],
        }
        peri_gate = {
            0: [(0x12000 + 0x800 + 0x18, (1 << 11) | (1 << 14))],
            1: [(0x12000 + 0x800 + 0x18, 1 << 15), (0x12000 + 0x800 + 0x1C, 1 << 2)],
            2: [(0x12000 + 0x800 + 0x08, (1 << 3) | (1 << 6))],
            3: [(0x12000 + 0x800 + 0x08, (1 << 7) | (1 << 10))],
            4: [(0x12000 + 0x800 + 0x08, (1 << 11) | (1 << 14))],
            5: [(0x12000 + 0x800 + 0x08, 1 << 15), (0x12000 + 0x800 + 0x0C, 1 << 2)],
        }
        sclk_sel_offsets = {
            0: top + 0x31C,
            1: top + 0x324,
            2: top + 0x32C,
            3: top + 0x334,
            4: top + 0x33C,
            5: top + 0x344,
        }
        for offset, bits in source_gate.get(bus, ()):
            _cru_ungate(self._cru, offset, bits)
        if bus in sclk_sel_offsets:
            _cru_hiword_update(self._cru, sclk_sel_offsets[bus], 0, 2, 2)
            self.source_clock_hz = 24_000_000
        for offset, bits in peri_gate.get(bus, ()):
            _cru_ungate(self._cru, offset, bits)

    def _uart_lcr_value(self):
        if self.bits not in (5, 6, 7, 8):
            raise ValueError("UART bits must be 5, 6, 7, or 8")
        lcr = self.bits - 5
        if self.stop in (1.5, 2):
            lcr |= 1 << 2
        if self.parity is not None:
            parity = str(self.parity).lower()
            lcr |= 1 << 3
            if parity in ("even", "e", "0"):
                lcr |= 1 << 4
            elif parity not in ("odd", "o", "1"):
                raise ValueError("UART parity must be None, 'odd', or 'even'")
        return lcr

    def _open_register_uart(self):
        UART_DLL = 0x00
        UART_DLH = 0x04
        UART_IER = 0x04
        UART_FCR = 0x08
        UART_LCR = 0x0C
        UART_MCR = 0x10
        UART_USR = 0x7C
        UART_SRR = 0x88
        UART_SFE = 0x98
        UART_SRT = 0x9C
        UART_STET = 0xA0

        deadline = time.monotonic() + max(0.01, float(self.timeout) if self.timeout else 0.1)
        while (self._reg.read32(UART_USR) & 0x01) and time.monotonic() < deadline:
            pass

        lcr = self._uart_lcr_value()
        divisor = max(1, int((self.source_clock_hz + self.baudrate * 8) // (self.baudrate * 16)))
        divisor = min(divisor, 0xFFFF)
        self._reg.write8(UART_IER, 0)
        self._reg.write8(UART_SRR, 0x7)
        time.sleep(0.001)
        deadline = time.monotonic() + max(0.01, float(self.timeout) if self.timeout else 0.1)
        while (self._reg.read32(UART_USR) & 0x01) and time.monotonic() < deadline:
            pass
        self._reg.write8(UART_LCR, lcr | 0x80)
        self._reg.write8(UART_DLL, divisor & 0xFF)
        self._reg.write8(UART_DLH, (divisor >> 8) & 0xFF)
        for _ in range(20):
            self._reg.write8(UART_LCR, lcr)
            time.sleep(0.001)
            if (self._reg.read8(UART_LCR) & 0x80) == 0:
                break
        if self._reg.read8(UART_LCR) & 0x80:
            time.sleep(0.001)
            self._reg.write8(UART_LCR, lcr)
        self._reg.write8(UART_FCR, 0x07)
        self._reg.write8(UART_SFE, 1)
        self._reg.write8(UART_SRT, 0)
        self._reg.write8(UART_STET, 0)
        self._reg.write8(UART_MCR, self._mcr_value())
        if self._reg.read8(UART_LCR) & 0x80:
            time.sleep(0.005)
            self._reg.write8(UART_LCR, lcr)

    def _mcr_value(self):
        value = 0
        if self.flow:
            value |= 0x03 | (1 << 5)
        if self.loopback_mode:
            value |= 1 << 4
        return value

    def loopback(self, value=True):
        self.loopback_mode = bool(value)
        if self._reg is not None:
            self._reg.write8(0x10, self._mcr_value())
        return self

    def write(self, data):
        if self._fd is None and self._reg is not None:
            with self._lock:
                return self._write_reg(data)
        if self._fd is None:
            raise RuntimeError(f"{self.path} is not open")
        return os.write(self._fd, bytes(data))

    def _write_reg(self, data):
        return _uart_reg_write_native(int(self.status.bus), bytes(data), float(self.timeout))

    def read(self, nbytes=1):
        if self._fd is None and self._reg is not None:
            with self._lock:
                return self._read_reg(nbytes)
        if self._fd is None:
            raise RuntimeError(f"{self.path} is not open")
        try:
            return os.read(self._fd, nbytes)
        except BlockingIOError:
            return b""

    def _read_reg(self, nbytes=1):
        return _uart_reg_read_native(int(self.status.bus), int(nbytes), float(self.timeout))

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)

    def send(self, data):
        return self.write(data)

    def recv(self, nbytes=1):
        return self.read(nbytes)

    def any(self):
        if self._fd is None and self._reg is not None:
            with self._lock:
                return _uart_reg_any_native(int(self.status.bus))
        if self._fd is None:
            return 0
        try:
            import fcntl
            import termios
            import array

            value = array.array("i", [0])
            fcntl.ioctl(self._fd, termios.FIONREAD, value, True)
            return int(value[0])
        except Exception:
            return 0

    def mmio(self):
        return Reg(f"uart{self.status.bus}")

    def deinit(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._reg is not None:
            self._reg.close()
            self._reg = None
        if self._cru is not None:
            self._cru.close()
            self._cru = None
        self._pinmux.close()

    close = deinit

    def __repr__(self):
        return f"UART({self.id}, path='{self.path}', group='{self.status.group}')"


class I2C:
    def __init__(
        self,
        id=None,
        *args,
        scl=None,
        sda=None,
        pins=None,
        freq=400_000,
        timeout=1.0,
        bind=False,
        backend="auto",
        source_clock_hz=200_000_000,
        irq_guard=True,
    ):
        self.id = id
        self.freq_hz = freq
        self.timeout = timeout
        self.backend = _backend_name(backend)
        self.source_clock_hz = source_clock_hz
        self._irq_guard = bool(irq_guard)
        self._pinmux = PinMux()
        self._fd = None
        self._reg = None
        self._cru = None
        self._gicd = None

        id, positional_pins = _collect_positional_values(id, args)
        positional_pins, positional_freq = _split_trailing_int(positional_pins)
        if positional_freq is not None:
            freq = positional_freq
            self.freq_hz = freq
        if positional_pins:
            if len(positional_pins) != 2:
                raise ValueError("I2C positional pins must be (scl, sda)")

        pin_list = []
        role_hints = []
        _append_pin_with_role(pin_list, role_hints, pins, None)
        _append_pin_with_role(pin_list, role_hints, positional_pins, None)
        for pin, role in ((scl, "scl"), (sda, "sda")):
            _append_pin_with_role(pin_list, role_hints, pin, role)

        requested_bus = _parse_bus_id(id, "i2c")
        if pin_list:
            bus = _infer_i2c_from_pins(self._pinmux, pin_list, requested_bus, role_hints)
            self.id = bus
            self.status = self._pinmux.i2c(bus, pin_list, bind_driver=bind)
        elif requested_bus is not None:
            self.id = requested_bus
            self.status = _make_status(
                ok=False,
                bus=requested_bus,
                device=f"i2c{requested_bus}",
                dev_path=f"/dev/i2c-{requested_bus}",
                group="",
                pins=[],
            )
        else:
            raise ValueError("I2C requires pins when id is omitted; use I2C(scl=..., sda=...)")
        self.path = self.status.dev_path
        self._lock = _peripheral_lock(f"i2c{self.status.bus}")
        if self.backend in ("linux", "dev", "i2cdev") or (bind and self.backend == "auto" and os.path.exists(self.path)):
            self._fd = os.open(self.path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
        elif self.backend in ("auto", "reg", "register", "direct"):
            self._reg = Reg(f"i2c{self.status.bus}")
            self._enable_register_clock()
            self._configure_register_bus()
        else:
            raise ValueError("I2C backend must be auto, reg, register, direct, linux, dev, or i2cdev")

    def _i2c_irq_id(self):
        bus = int(self.status.bus)
        if bus < 0 or bus > 4:
            return None
        return 32 + 18 + bus

    def _mask_kernel_irq(self):
        if not self._irq_guard:
            return None
        irq_id = self._i2c_irq_id()
        if irq_id is None:
            return None
        if self._gicd is None:
            self._gicd = Reg("gicd")
        index = irq_id // 32
        bit = 1 << (irq_id % 32)
        enabled_offset = 0x100 + index * 4
        clear_offset = 0x180 + index * 4
        was_enabled = bool(self._gicd.read32(enabled_offset) & bit)
        if was_enabled:
            self._gicd.write32(clear_offset, bit)
        return (index, bit, was_enabled)

    def _restore_kernel_irq(self, token):
        if not token:
            return
        index, bit, was_enabled = token
        if self._gicd is None or not was_enabled:
            return
        pending_clear_offset = 0x280 + index * 4
        enable_offset = 0x100 + index * 4
        self._gicd.write32(pending_clear_offset, bit)
        self._gicd.write32(enable_offset, bit)

    def _select_slave(self, addr):
        if self._fd is None:
            raise RuntimeError(f"{self.path} is not open")
        import fcntl

        fcntl.ioctl(self._fd, 0x0703, int(addr))

    def _enable_register_clock(self):
        self._cru = Reg("cru")
        bus = int(self.status.bus)
        if bus != 1:
            _cru_ungate(
                self._cru,
                0x12000 + 0x800 + 0x00,
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6),
            )
        if bus == 0:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x04, 8, 2, 0)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x04, (1 << 6) | (1 << 7))
            _cru_hiword_update(self._cru, 0x12000 + 0xA00 + 0x04, 6, 2, 0)
        elif bus == 1:
            _cru_ungate(self._cru, 0x800 + 0x00, (1 << 0) | (1 << 1) | (1 << 2))
            _cru_hiword_update(self._cru, 0x300 + 0x00, 6, 2, 0)
            _cru_ungate(self._cru, 0x800 + 0x00, (1 << 3) | (1 << 4))
            _cru_hiword_update(self._cru, 0xA00 + 0x00, 3, 2, 0)
        elif bus == 2:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x04, 12, 2, 0)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x04, (1 << 10) | (1 << 11))
            _cru_hiword_update(self._cru, 0x12000 + 0xA00 + 0x04, 10, 2, 0)
        elif bus == 3:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x04, 14, 2, 0)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x04, (1 << 12) | (1 << 13))
            _cru_hiword_update(self._cru, 0x12000 + 0xA00 + 0x04, 12, 2, 0)
        elif bus == 4:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x08, 0, 2, 0)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x04, (1 << 14) | (1 << 15))
            _cru_hiword_update(self._cru, 0x12000 + 0xA00 + 0x04, 14, 2, 0)

    def _calculate_i2c_timing(self):
        # RV1106 exposes the v1 Rockchip I2C timing fields in CON[15:8].
        clk_rate_khz = max(1, int((self.source_clock_hz + 999) // 1000))
        scl_rate_khz = max(1, int(self.freq_hz // 1000))
        min_total_div = max(4, int((clk_rate_khz + scl_rate_khz * 8 - 1) // (scl_rate_khz * 8)))
        div_low = max(2, min_total_div // 2)
        div_high = max(2, min_total_div - div_low)
        data_upd = 3
        start_setup = 1
        stop_setup = 1
        return (
            min(div_low - 1, 0xFFFF),
            min(div_high - 1, 0xFFFF),
            ((data_upd & 0xF) << 8) | ((start_setup & 0x3) << 12) | ((stop_setup & 0x3) << 14),
        )

    def _configure_register_bus(self):
        REG_CON = 0x00
        REG_CLKDIV = 0x04
        REG_IEN = 0x18
        REG_IPD = 0x1C
        REG_SCL_OE_DB = 0x24
        REG_CON1 = 0x228
        div_low, div_high, self._i2c_tuning = self._calculate_i2c_timing()
        self._reg.write32(REG_CON, self._i2c_tuning)
        self._reg.write32(REG_IEN, 0)
        self._reg.write32(REG_IPD, 0xFF)
        self._reg.write32(REG_CON1, 0)
        self._reg.write32(REG_CLKDIV, (div_high << 16) | div_low)
        period_ns = max(1, int(1_000_000_000 // max(1, int(self.source_clock_hz))))
        self._reg.write32(REG_SCL_OE_DB, max(0x20, int(100_000_000 // period_ns)))

    def _write_i2c_words(self, base, data):
        data = bytes(data)
        for offset in range(0, len(data), 4):
            word = 0
            for index, value in enumerate(data[offset : offset + 4]):
                word |= int(value) << (8 * index)
            self._reg.write32(base + offset, word)

    def _read_i2c_words(self, base, length):
        out = bytearray()
        for offset in range(0, length, 4):
            word = self._reg.read32(base + offset)
            for index in range(4):
                if len(out) >= length:
                    break
                out.append((word >> (8 * index)) & 0xFF)
        return bytes(out)

    def _wait_i2c(self, wanted, *, ignore_nak=False):
        REG_IPD = 0x1C
        INT_NAKRCV = 1 << 6
        deadline = time.monotonic() + max(0.001, float(self.timeout))
        while time.monotonic() < deadline:
            status = self._reg.read32(REG_IPD)
            if status & INT_NAKRCV and not ignore_nak:
                self._reg.write32(REG_IPD, status)
                raise OSError("I2C NAK")
            if status & wanted:
                self._reg.write32(REG_IPD, status)
                return status
        raise TimeoutError("register I2C transfer timed out")

    def _start_i2c_reg(self, mode, *, lastack=False):
        REG_CON = 0x00
        REG_CON_EN = 1 << 0
        REG_CON_START = 1 << 3
        REG_CON_LASTACK = 1 << 5
        REG_CON_ACTACK = 1 << 6

        tuning = self._i2c_tuning or (self._reg.read32(REG_CON) & 0xFF00)
        con = tuning | REG_CON_EN | (int(mode) << 1) | REG_CON_START | REG_CON_ACTACK
        if lastack:
            con |= REG_CON_LASTACK
        self._reg.write32(REG_CON, con)

    def _stop_i2c_reg(self, mode=0, *, lastack=False, raise_on_timeout=True):
        REG_CON = 0x00
        REG_IEN = 0x18
        REG_CON_EN = 1 << 0
        REG_CON_START = 1 << 3
        REG_CON_STOP = 1 << 4
        REG_CON_LASTACK = 1 << 5
        REG_CON_ACTACK = 1 << 6
        INT_STOP = 1 << 5

        con = self._reg.read32(REG_CON)
        if (con & REG_CON_EN) == 0:
            con = (self._i2c_tuning or (con & 0xFF00)) | REG_CON_EN | (int(mode) << 1) | REG_CON_ACTACK
        con |= REG_CON_STOP
        con &= ~REG_CON_START
        if lastack:
            con |= REG_CON_LASTACK
        self._reg.write32(REG_IEN, INT_STOP)
        self._reg.write32(REG_CON, con)
        try:
            self._wait_i2c(INT_STOP, ignore_nak=True)
        except TimeoutError:
            if raise_on_timeout:
                raise
        finally:
            self._reg.write32(REG_CON, self._reg.read32(REG_CON) & ~REG_CON_STOP)

    def _writeto_reg(self, addr, buf):
        with self._lock:
            irq_token = self._mask_kernel_irq()
            try:
                return self._writeto_reg_unmasked(addr, buf)
            finally:
                self._restore_kernel_irq(irq_token)

    def _writeto_reg_unmasked(self, addr, buf):
        return _i2c_reg_writeto_native(
            int(self.status.bus),
            int(addr),
            bytes(buf),
            int(self._i2c_tuning),
            float(self.timeout),
        )

    def _readfrom_reg(self, addr, nbytes, memaddr_bytes=b""):
        with self._lock:
            irq_token = self._mask_kernel_irq()
            try:
                return self._readfrom_reg_unmasked(addr, nbytes, memaddr_bytes)
            finally:
                self._restore_kernel_irq(irq_token)

    def _readfrom_reg_unmasked(self, addr, nbytes, memaddr_bytes=b""):
        return _i2c_reg_readfrom_native(
            int(self.status.bus),
            int(addr),
            int(nbytes),
            bytes(memaddr_bytes),
            int(self._i2c_tuning),
            float(self.timeout),
        )

    def writeto(self, addr, buf, stop=True):
        del stop
        if self._fd is None and self._reg is not None:
            return self._writeto_reg(addr, buf)
        self._select_slave(addr)
        return os.write(self._fd, bytes(buf))

    def readfrom(self, addr, nbytes, stop=True):
        del stop
        if self._fd is None and self._reg is not None:
            return self._readfrom_reg(addr, nbytes)
        self._select_slave(addr)
        return os.read(self._fd, int(nbytes))

    def send(self, addr, data, stop=True):
        return self.writeto(addr, data, stop=stop)

    def read(self, addr, nbytes, stop=True):
        return self.readfrom(addr, nbytes, stop=stop)

    def recv(self, addr, nbytes, stop=True):
        return self.readfrom(addr, nbytes, stop=stop)

    def readfrom_into(self, addr, buf, stop=True):
        data = self.readfrom(addr, len(buf), stop=stop)
        buf[: len(data)] = data
        return None

    def writeto_mem(self, addr, memaddr, buf, *, addrsize=8):
        if addrsize not in (8, 16):
            raise ValueError("addrsize must be 8 or 16")
        prefix = bytes([memaddr & 0xFF]) if addrsize == 8 else bytes([(memaddr >> 8) & 0xFF, memaddr & 0xFF])
        return self.writeto(addr, prefix + bytes(buf))

    def readfrom_mem(self, addr, memaddr, nbytes, *, addrsize=8):
        if addrsize not in (8, 16):
            raise ValueError("addrsize must be 8 or 16")
        prefix = bytes([memaddr & 0xFF]) if addrsize == 8 else bytes([(memaddr >> 8) & 0xFF, memaddr & 0xFF])
        if self._fd is None and self._reg is not None:
            return self._readfrom_reg(addr, nbytes, prefix)
        self.writeto(addr, prefix)
        return self.readfrom(addr, nbytes)

    def readfrom_mem_into(self, addr, memaddr, buf, *, addrsize=8):
        data = self.readfrom_mem(addr, memaddr, len(buf), addrsize=addrsize)
        buf[: len(data)] = data
        return None

    def scan(self):
        found = []
        if self._fd is None and self._reg is not None:
            with self._lock:
                irq_token = self._mask_kernel_irq()
                old_timeout = self.timeout
                self.timeout = min(float(old_timeout), 0.005)
                try:
                    for addr in range(0x03, 0x78):
                        try:
                            self._readfrom_reg_unmasked(addr, 1)
                            found.append(addr)
                        except Exception:
                            pass
                    return found
                finally:
                    self.timeout = old_timeout
                    self._restore_kernel_irq(irq_token)
        if self._fd is None:
            return found
        import fcntl

        class _I2CSmbusData(ctypes.Union):
            _fields_ = [
                ("byte", ctypes.c_uint8),
                ("word", ctypes.c_uint16),
                ("block", ctypes.c_uint8 * 34),
            ]

        class _I2CSmbusIoctlData(ctypes.Structure):
            _fields_ = [
                ("read_write", ctypes.c_uint8),
                ("command", ctypes.c_uint8),
                ("size", ctypes.c_int),
                ("data", ctypes.POINTER(_I2CSmbusData)),
            ]

        for addr in range(0x03, 0x78):
            try:
                self._select_slave(addr)
                data = _I2CSmbusData()
                args = _I2CSmbusIoctlData(0, 0, 0, ctypes.pointer(data))
                fcntl.ioctl(self._fd, 0x0720, args)
                found.append(addr)
            except OSError:
                pass
        return found

    def mmio(self):
        return Reg(f"i2c{self.status.bus}")

    def deinit(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._reg is not None:
            try:
                self._reg.write32(0x00, 0)
            except Exception:
                pass
            self._reg.close()
            self._reg = None
        if self._cru is not None:
            self._cru.close()
            self._cru = None
        if self._gicd is not None:
            self._gicd.close()
            self._gicd = None
        self._pinmux.close()

    close = deinit

    def __repr__(self):
        return f"I2C({self.id}, path='{self.path}', group='{self.status.group}')"


class PWM:
    def __init__(
        self,
        id=None,
        *args,
        pin=None,
        freq=1000,
        duty=0,
        duty_u16=None,
        bind=False,
        backend="auto",
        source_clock_hz=24_000_000,
    ):
        self.id = id
        self._freq = int(freq)
        self._duty_u16 = 0
        self._enabled = False
        self.backend = _backend_name(backend)
        self.source_clock_hz = int(source_clock_hz)
        self._pinmux = PinMux()
        id, positional_values = _collect_positional_values(id, args)
        positional_values, positional_freq = _split_trailing_int(positional_values)
        if positional_freq is not None:
            freq = positional_freq
            self._freq = int(freq)
        if positional_values:
            if len(positional_values) != 1:
                raise ValueError("PWM positional form is PWM(pin), PWM(pin, freq), or PWM(channel, pin, freq)")
            if pin is None:
                pin = positional_values[0]
        pin_arg = _pin_name(pin) if pin is not None else None
        pins = [] if pin_arg is None else [pin_arg]

        requested_channel = _parse_bus_id(id, "pwm")
        if pin_arg is not None:
            channel = _infer_pwm_from_pin(self._pinmux, pin_arg, requested_channel)
            self.id = channel
            self.status = self._pinmux.pwm(channel, pins, bind_driver=bind)
        elif requested_channel is not None:
            self.id = requested_channel
            self.status = _make_status(
                ok=False,
                channel=requested_channel,
                device=f"pwm{requested_channel}",
                dev_path="",
                group="",
                pins=[],
            )
        else:
            raise ValueError("PWM requires pin when id is omitted; use PWM(pin=...)")
        self.path = self.status.dev_path
        self._reg = None
        self._cru = None
        self._lock = _peripheral_lock(f"pwm{self.status.channel}")
        self._use_sysfs = self.backend in ("sysfs", "linux", "dev")
        self._pwm_path = self._find_sysfs_pwm() if self._use_sysfs else None
        if self.backend in ("auto", "reg", "register", "direct"):
            self._reg = Reg(f"pwm{self.status.channel}")
            self._enable_register_clock()
        elif self._use_sysfs:
            if self._pwm_path is None:
                raise RuntimeError(f"PWM sysfs backend is unavailable for {self.status.device}")
        else:
            raise ValueError("PWM backend must be auto, reg, register, direct, sysfs, linux, or dev")

        value = duty_u16 if duty_u16 is not None else int(max(0, min(1023, duty)) * 65535 / 1023)
        self.duty_u16(value)

    def _find_sysfs_pwm(self):
        root = "/sys/class/pwm"
        if not os.path.isdir(root):
            return None
        for name in os.listdir(root):
            if not name.startswith("pwmchip"):
                continue
            chip = os.path.join(root, name)
            device_link = os.path.join(chip, "device")
            try:
                device_name = os.path.basename(os.path.realpath(device_link))
            except OSError:
                device_name = ""
            if device_name != self.status.device:
                continue
            pwm_path = os.path.join(chip, "pwm0")
            if not os.path.isdir(pwm_path):
                try:
                    with open(os.path.join(chip, "export"), "w", encoding="ascii") as f:
                        f.write("0")
                except OSError:
                    pass
            return pwm_path if os.path.isdir(pwm_path) else None
        return None

    def _write_sysfs(self, name, value):
        if not self._use_sysfs or self._pwm_path is None:
            return False
        try:
            with open(os.path.join(self._pwm_path, name), "w", encoding="ascii") as f:
                f.write(str(value))
            return True
        except OSError:
            return False

    def _apply_sysfs(self):
        if not self._use_sysfs or self._pwm_path is None or self._freq <= 0:
            return
        period_ns = max(1, int(1_000_000_000 / self._freq))
        duty_ns = int(period_ns * self._duty_u16 / 65535)
        self._write_sysfs("enable", 0)
        self._write_sysfs("period", period_ns)
        self._write_sysfs("duty_cycle", min(duty_ns, period_ns))
        if self._enabled:
            self._write_sysfs("enable", 1)

    def _select_pwm_clock(self):
        requested = int(self.source_clock_hz)
        if requested >= 75_000_000:
            self.source_clock_hz = 100_000_000
            return 0
        if requested >= 37_000_000:
            self.source_clock_hz = 50_000_000
            return 1
        self.source_clock_hz = 24_000_000
        return 2

    def _enable_register_clock(self):
        self._cru = Reg("cru")
        mux = self._select_pwm_clock()
        channel = int(self.status.channel)
        if channel <= 3:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x2C, 0, 2, mux)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x1C, (1 << 3) | (1 << 4))
        elif channel <= 7:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x18, 9, 2, mux)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x0C, 1 << 15)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x10, 1 << 0)
        else:
            _cru_hiword_update(self._cru, 0x12000 + 0x300 + 0x18, 11, 2, mux)
            _cru_ungate(self._cru, 0x12000 + 0x800 + 0x10, (1 << 2) | (1 << 3))

    def _apply_register(self):
        if self._reg is None or self._freq <= 0:
            return
        REG_CNTR = 0x00
        REG_PERIOD = 0x04
        REG_DUTY = 0x08
        REG_CTRL = 0x0C
        PWM_ENABLE = 1 << 0
        PWM_CONTINUOUS = 1 << 1
        PWM_DUTY_POSITIVE = 1 << 3
        PWM_LOCK_EN = 1 << 6
        period = max(2, int(self.source_clock_hz // self._freq))
        duty = min(period, int(period * self._duty_u16 / 65535))
        base_ctrl = PWM_CONTINUOUS | PWM_DUTY_POSITIVE
        self._reg.write32(REG_CTRL, base_ctrl | PWM_LOCK_EN)
        self._reg.write32(REG_CNTR, 0)
        self._reg.write32(REG_PERIOD, period)
        self._reg.write32(REG_DUTY, duty)
        self._reg.write32(REG_CTRL, base_ctrl | (PWM_ENABLE if self._enabled else 0))

    def freq(self, value=None):
        if value is None:
            return self._freq
        with self._lock:
            self._freq = int(value)
            self._apply_sysfs()
            self._apply_register()
            return self._freq

    def duty_u16(self, value=None):
        if value is None:
            return self._duty_u16
        with self._lock:
            self._duty_u16 = max(0, min(65535, int(value)))
            self._apply_sysfs()
            self._apply_register()
            return self._duty_u16

    def duty(self, value=None):
        if value is None:
            return int(self._duty_u16 * 1023 / 65535)
        return self.duty_u16(int(max(0, min(1023, int(value))) * 65535 / 1023))

    def enable(self, value=True):
        with self._lock:
            self._enabled = bool(value)
            self._write_sysfs("enable", 1 if self._enabled else 0)
            self._apply_register()

    def disable(self):
        self.enable(False)

    def mmio(self):
        return Reg(f"pwm{self.status.channel}")

    def deinit(self):
        self.disable()
        if self._reg is not None:
            try:
                self._reg.write32(0x0C, 0)
            except Exception:
                pass
            self._reg.close()
            self._reg = None
        if self._cru is not None:
            self._cru.close()
            self._cru = None
        self._pinmux.close()

    close = deinit

    def __repr__(self):
        backend = "reg" if self._reg is not None else "sysfs"
        return f"PWM({self.id}, group='{self.status.group}', backend='{backend}')"


MMIO = Reg
Register = Reg


class LKTracker:
    """Optional hardware LK tracking with measured velocity and round-trip checks.
    使用实测速度预测及前后向校验的可选硬件 LK 跟踪器。
    """

    def __init__(
        self,
        max_points=100,
        min_distance=10,
        quality_level=25,
        max_level=3,
        iterations=20,
        min_eigenvalue=100,
        epsilon=32,
        max_step=32.0,
        fb_threshold=1.0,
        border=16,
        max_error=None,
        max_interval=0.5,
        ive=None,
        appearance=True,
        normalize_brightness=True,
        max_patch_error=12.0,
        ambiguity_ratio=0.2,
        ambiguity_radius=16,
        appearance_backend="auto",
    ):
        self.max_points = self._integer(max_points, "max_points", 1, 500)
        self.min_distance = self._integer(min_distance, "min_distance", 1, 65535)
        self.quality_level = self._integer(quality_level, "quality_level", 1, 255)
        self.max_level = self._integer(max_level, "max_level", 0, 3)
        self.iterations = self._integer(iterations, "iterations", 1, 20)
        self.min_eigenvalue = self._integer(min_eigenvalue, "min_eigenvalue", 0, 255)
        self.epsilon = self._integer(epsilon, "epsilon", 0, 65535)
        self.border = self._integer(border, "border", 0, 65535)
        self.max_step = self._number(max_step, "max_step", positive=True)
        self.fb_threshold = self._number(fb_threshold, "fb_threshold")
        self.max_error = (
            None if max_error is None else self._number(max_error, "max_error")
        )
        self.max_interval = (
            None
            if max_interval is None
            else self._number(max_interval, "max_interval", positive=True)
        )
        self._ive = IVE() if ive is None else ive
        if not isinstance(appearance, bool) or not isinstance(
            normalize_brightness, bool
        ):
            raise ValueError("appearance and normalize_brightness must be bool")
        self.appearance = appearance
        self.normalize_brightness = normalize_brightness
        self.max_patch_error = self._number(max_patch_error, "max_patch_error")
        self.ambiguity_ratio = self._number(ambiguity_ratio, "ambiguity_ratio")
        if self.ambiguity_ratio > 1:
            raise ValueError("ambiguity_ratio must be in [0,1]")
        self.ambiguity_radius = self._integer(
            ambiguity_radius, "ambiguity_radius", 3, 32
        )
        if appearance_backend not in ("auto", "python", "native"):
            raise ValueError("appearance_backend must be auto, python, or native")
        self.appearance_backend = appearance_backend
        native = globals().get("_lk_tracker_appearance")
        self._appearance_native = (
            native
            if self.appearance and appearance_backend != "python" and callable(native)
            else None
        )
        if (
            self.appearance
            and appearance_backend == "native"
            and self._appearance_native is None
        ):
            raise RuntimeError("The native LK appearance helper is unavailable")
        offsets = set()
        for distance in range(3, self.ambiguity_radius + 1):
            offsets.update(
                (sx * distance, sy * distance)
                for sx, sy in (
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                )
            )
        offsets.update(
            (dx, dy)
            for dx in range(-self.ambiguity_radius, self.ambiguity_radius + 1, 4)
            for dy in range(-self.ambiguity_radius, self.ambiguity_radius + 1, 4)
            if max(abs(dx), abs(dy)) >= 3
        )
        self._ambiguity_offsets = sorted(
            offsets, key=lambda point: (point[0] ** 2 + point[1] ** 2, point)
        )
        self._lock = threading.RLock()
        self.reset()

    @staticmethod
    def _integer(value, name, minimum, maximum):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not minimum <= value <= maximum
        ):
            raise ValueError(f"{name} must be an integer in [{minimum},{maximum}]")
        return value

    @staticmethod
    def _number(value, name, positive=False):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be finite")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be finite") from None
        if not _math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(
                f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
            )
        return value

    @staticmethod
    def _pixel(value):
        return int(_math.floor(value + 0.5))

    @staticmethod
    def _median(values):
        ordered = sorted(values)
        middle = len(ordered) // 2
        return (
            ordered[middle]
            if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )

    def _inside(self, point, shape):
        x, y = point
        width, height = shape
        return (
            self.border <= x < width - self.border
            and self.border <= y < height - self.border
        )

    @staticmethod
    def _energy(values):
        return max(
            0.0, sum(value * value for value in values) - sum(values) ** 2 / len(values)
        )

    @staticmethod
    def _patch(data, width, x, y, sparse=False):
        offsets = (-3, 0, 3) if sparse else range(-3, 4)
        return [data[(y + dy) * width + x + dx] for dy in offsets for dx in offsets]

    def _appearance_at(self, data, shape, point, checks, cache):
        """Reject measured low texture or a measured nearby similar patch.
        拒绝实测低纹理及附近存在实测相似块的点。
        """
        if not self.appearance:
            return None
        point = (self._pixel(point[0]), self._pixel(point[1]))
        if point in cache:
            return cache[point]
        started = time.perf_counter()
        width, height = shape
        x, y = point
        reason, evidence = None, None
        if not 3 <= x < width - 3 or not 3 <= y < height - 3:
            reason = "patch_border"
        else:
            patch = self._patch(data, width, x, y)
            energy = self._energy(patch)
            if energy < 49 * 16:
                reason = "low_texture"
            else:
                descriptor = self._patch(data, width, x, y, True)
                descriptor_energy = self._energy(descriptor)
                ratio2 = self.ambiguity_ratio**2
                fine_checks = 0
                for dx, dy in self._ambiguity_offsets:
                    xx, yy = x + dx, y + dy
                    if not 3 <= xx < width - 3 or not 3 <= yy < height - 3:
                        continue
                    checks["ambiguity_candidates"] += 1
                    other = self._patch(data, width, xx, yy, True)
                    if self._energy(
                        [a - b for a, b in zip(descriptor, other)]
                    ) > ratio2 * max(descriptor_energy, 1):
                        continue
                    checks["ambiguity_fine_checks"] += 1
                    fine_checks += 1
                    other_patch = self._patch(data, width, xx, yy)
                    difference = self._energy(
                        [a - b for a, b in zip(patch, other_patch)]
                    )
                    if difference <= ratio2 * energy:
                        reason = "ambiguous"
                        evidence = dict(
                            point=list(point),
                            offset=[dx, dy],
                            relative_error=_math.sqrt(difference / energy),
                        )
                        break
                    if fine_checks == 8:
                        reason = "appearance_budget"
                        break
        checks["ambiguity_ms"] += (time.perf_counter() - started) * 1000
        checks["appearance_checks"] += 1
        if evidence is not None and len(checks["ambiguity_examples"]) < 8:
            checks["ambiguity_examples"].append(evidence)
        cache[point] = reason
        return reason

    def _photometric(self, previous, current, shape, start, endpoint, checks):
        """Measure zero-mean 7x7 residual with a bilinear Q7 target patch.
        使用双线性 Q7 目标块测量零均值 7x7 残差。
        """
        if not self.appearance:
            return None, None
        tick = time.perf_counter()
        width, height = shape
        x, y = int(_math.floor(endpoint[0])), int(_math.floor(endpoint[1]))
        if not 3 <= x < width - 4 or not 3 <= y < height - 4:
            return None, "patch_border"
        fx, fy = endpoint[0] - x, endpoint[1] - y
        target = []
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                index = (y + dy) * width + x + dx
                upper = current[index] * (1 - fx) + current[index + 1] * fx
                lower = (
                    current[index + width] * (1 - fx) + current[index + width + 1] * fx
                )
                target.append(upper * (1 - fy) + lower * fy)
        reference = self._patch(previous, width, start[0], start[1])
        difference = self._energy([a - b for a, b in zip(reference, target)])
        error = _math.sqrt(difference / 49)
        reason = (
            "low_texture"
            if self._energy(target) < 49 * 16
            else "photometric" if error > self.max_patch_error else None
        )
        checks["photometric_ms"] += (time.perf_counter() - tick) * 1000
        checks["photometric_checks"] += 1
        return error, reason

    def _batch_appearance(
        self, previous, current, shape, starts, endpoints, candidates, checks, cache
    ):
        """Keep the Python policy as a fallback; do not suppress native errors.
        保留 Python 策略作为回退，不隐藏原生实现的异常。
        """
        if self._appearance_native is None:
            return None
        output = self._appearance_native(
            previous,
            current,
            shape[0],
            shape[1],
            starts,
            endpoints,
            candidates,
            self.max_patch_error,
            self.ambiguity_ratio,
            self.ambiguity_radius,
        )
        native_checks = output["checks"]
        for name in (
            "photometric_checks",
            "appearance_checks",
            "ambiguity_candidates",
            "ambiguity_fine_checks",
            "photometric_ms",
            "ambiguity_ms",
            "native_ms",
        ):
            checks[name] = checks.get(name, 0) + native_checks[name]
        checks["native_calls"] = checks.get("native_calls", 0) + 1
        checks["backend"] = native_checks["backend"]
        remaining = 8 - len(checks["ambiguity_examples"])
        checks["ambiguity_examples"].extend(
            native_checks["ambiguity_examples"][:remaining]
        )
        for item in output["cache"]:
            cache[tuple(item["point"])] = item["reason"]
        return output["matches"]

    def _prepare_lk(self, frame, data, reference, checks):
        if not self.normalize_brightness:
            return frame, reference, dict(enabled=False, offset=0)
        tick = time.perf_counter()
        stride = max(1, len(data) // 4096) | 1
        sample = sorted(data[::stride])
        location = (sample[len(sample) // 4] + sample[3 * len(sample) // 4]) / 2.0
        reference = location if reference is None else reference
        offset = int(_math.floor(reference - location + 0.5))
        if abs(offset) <= 2:
            offset = 0
        if offset:
            table = bytes(max(0, min(255, value + offset)) for value in range(256))
            frame = ImageBuffer.from_bytes(
                data.translate(table), frame.width, frame.height, "gray8"
            )
        checks["normalization_ms"] += (time.perf_counter() - tick) * 1000
        return (
            frame,
            reference,
            dict(
                enabled=True,
                offset=offset,
                location=location,
                reference=reference,
                estimator="sample_quartile_midpoint",
            ),
        )

    def reset(self):
        """Release the retained frame and start a new identity sequence.
        释放保留帧并开始新的轨迹编号序列。
        """
        with self._lock:
            self._previous = None
            self._previous_lk = None
            self._previous_bytes = None
            self._brightness_reference = None
            self._shape = None
            self._timestamp = None
            self._clock_explicit = None
            self._tracks = []
            self._next_id = 0
            self._velocity = (0.0, 0.0)

    def _select(
        self, frame, tracks, next_id, points=None, data=None, checks=None, cache=None
    ):
        selected = [dict(track) for track in tracks]
        if len(selected) >= self.max_points:
            return selected, next_id, 0
        candidates = (
            self._ive.st_corner(
                frame,
                min(500, self.max_points * 4),
                self.min_distance,
                self.quality_level,
            )
            if points is None
            else points
        )
        distance2 = self.min_distance * self.min_distance
        if self._appearance_native is not None and points is None:
            # Precompute existing corner candidates; preserve selection and NMS order.
            # 仅预计算已有角点候选，保持选点及 NMS 顺序。
            batch = [
                point
                for point in candidates
                if len(point) == 2
                and all(
                    isinstance(value, int) and not isinstance(value, bool)
                    for value in point
                )
                and self._inside(point, (frame.width, frame.height))
                and tuple(point) not in cache
                and not any(
                    (point[0] - track["x"]) ** 2 + (point[1] - track["y"]) ** 2
                    < distance2
                    for track in selected
                )
            ]
            if batch:
                self._batch_appearance(
                    b"", data, (frame.width, frame.height), [], [], batch, checks, cache
                )
        added = 0
        for point in candidates:
            if len(point) != 2:
                raise ValueError("points must contain integer (x,y) pairs")
            x, y = point
            if (
                isinstance(x, bool)
                or isinstance(y, bool)
                or not isinstance(x, int)
                or not isinstance(y, int)
            ):
                raise ValueError("points must contain integer (x,y) pairs")
            if not self._inside((x, y), (frame.width, frame.height)):
                if points is not None:
                    raise ValueError(
                        "Initial points must satisfy the configured image border"
                    )
                continue
            if any(
                (x - track["x"]) ** 2 + (y - track["y"]) ** 2 < distance2
                for track in selected
            ):
                continue
            reason = self._appearance_at(
                data, (frame.width, frame.height), (x, y), checks, cache
            )
            if reason is not None:
                rejected = checks["selection_rejected"]
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            selected.append(
                dict(
                    id=next_id,
                    x=float(x),
                    y=float(y),
                    dx=0.0,
                    dy=0.0,
                    vx=0.0,
                    vy=0.0,
                    age=1,
                    error=None,
                    fb_error=None,
                    patch_error=None,
                )
            )
            next_id, added = next_id + 1, added + 1
            if len(selected) >= self.max_points:
                break
        return selected, next_id, added

    def _flow(self, previous, current, points, initial):
        vectors, errors = self._ive.lk_optical_flow_config(
            previous,
            current,
            points,
            self.max_level,
            self.iterations,
            self.min_eigenvalue,
            self.epsilon,
            initial,
        )
        if len(vectors) != len(points) or len(errors) != len(points):
            raise RuntimeError("LK returned an unexpected number of vectors or errors")
        return vectors, errors

    def _endpoint(self, point, vector, error):
        if vector.status != 0:
            return None, "status"
        dx, dy = float(vector.mv_x) / 128.0, float(vector.mv_y) / 128.0
        residual = float(error) / 128.0
        if (
            not all(_math.isfinite(value) for value in (dx, dy, residual))
            or residual < 0
        ):
            return None, "nonfinite"
        if self.max_error is not None and residual > self.max_error:
            return None, "residual"
        return (point[0] + dx, point[1] + dy, residual), None

    def update(self, frame, timestamp=None, points=None):
        """Return independent track/loss dictionaries; points seeds the first frame.
        返回独立的轨迹及丢点字典；points 仅用于首帧选点。
        """
        with self._lock:
            update_started = time.perf_counter()
            explicit = timestamp is not None
            now = (
                time.monotonic()
                if timestamp is None
                else self._number(timestamp, "timestamp")
            )
            if not frame.is_valid() or str(frame.format).lower() != "gray8":
                raise ValueError("LKTracker requires a valid GRAY8 frame")
            shape = (int(frame.width), int(frame.height))
            if min(shape) < 64 or min(shape) <= self.border * 2:
                raise ValueError("Frame is too small for LK or the configured border")
            if self._timestamp is not None:
                if explicit != self._clock_explicit:
                    raise ValueError(
                        "Do not mix explicit timestamps and the monotonic clock"
                    )
                if now <= self._timestamp:
                    raise ValueError("timestamp must increase strictly")
                if points is not None:
                    raise ValueError("points may only seed the first frame after reset")
            current = frame.copy()
            lost, accepted = [], []
            previous_tracks = self._tracks
            dt = None if self._timestamp is None else now - self._timestamp
            reset_reason = None
            if self._shape is not None and shape != self._shape:
                reset_reason = "size_changed"
            elif (
                dt is not None
                and self.max_interval is not None
                and dt > self.max_interval
            ):
                reset_reason = "time_gap"
            if reset_reason is not None:
                lost = [
                    dict(id=track["id"], reason=reset_reason)
                    for track in previous_tracks
                ]
                previous_tracks = []
            checks = dict(
                normalization_ms=0.0,
                photometric_ms=0.0,
                ambiguity_ms=0.0,
                appearance_checks=0,
                photometric_checks=0,
                ambiguity_candidates=0,
                ambiguity_fine_checks=0,
                ambiguity_examples=[],
                selection_rejected={},
                backend="python" if self.appearance else "disabled",
                native_calls=0,
                native_ms=0.0,
            )
            current_bytes = (
                current.data if self.appearance or self.normalize_brightness else None
            )
            reference = self._brightness_reference if reset_reason is None else None
            current_lk, reference, normalization = self._prepare_lk(
                current, current_bytes, reference, checks
            )
            appearance_cache = {}
            eligible, source_points, initial_points = [], [], []
            seeded = 0
            if self._previous is not None and previous_tracks:
                for track in previous_tracks:
                    start = (self._pixel(track["x"]), self._pixel(track["y"]))
                    vx, vy = (
                        (track["vx"], track["vy"])
                        if track["age"] > 1
                        else self._velocity
                    )
                    predicted = (
                        self._pixel(start[0] + vx * dt),
                        self._pixel(start[1] + vy * dt),
                    )
                    if not self._inside(start, shape) or not self._inside(
                        predicted, shape
                    ):
                        lost.append(dict(id=track["id"], reason="prediction_border"))
                        continue
                    if _math.hypot(vx * dt, vy * dt) > self.max_step:
                        lost.append(dict(id=track["id"], reason="prediction_step"))
                        continue
                    eligible.append(track)
                    source_points.append(start)
                    initial_points.append(predicted)
                if eligible:
                    initial = (
                        initial_points
                        if any(track["age"] > 1 for track in eligible)
                        else []
                    )
                    seeded = len(initial)
                    vectors, errors = self._flow(
                        self._previous_lk, current_lk, source_points, initial
                    )
                    forward, backward_points, backward_initial = [], [], []
                    geometry = []
                    forward_lost = []
                    eligible_order = {
                        track["id"]: index for index, track in enumerate(eligible)
                    }
                    for track, start, vector, error in zip(
                        eligible, source_points, vectors, errors
                    ):
                        endpoint, reason = self._endpoint(start, vector, error)
                        if reason is None:
                            native_x, native_y, residual = endpoint
                            x = track["x"] + native_x - start[0]
                            y = track["y"] + native_y - start[1]
                            rounded = (self._pixel(native_x), self._pixel(native_y))
                            if not self._inside((x, y), shape) or not self._inside(
                                rounded, shape
                            ):
                                reason = "border"
                            elif (
                                _math.hypot(x - track["x"], y - track["y"])
                                > self.max_step
                            ):
                                reason = "step"
                        if reason is not None:
                            forward_lost.append(dict(id=track["id"], reason=reason))
                            continue
                        geometry.append((track, start, endpoint, (x, y), rounded))
                    batch = (
                        self._batch_appearance(
                            self._previous_bytes,
                            current_bytes,
                            shape,
                            [item[1] for item in geometry],
                            [item[2][:2] for item in geometry],
                            [],
                            checks,
                            appearance_cache,
                        )
                        if geometry
                        else None
                    )
                    for index, (track, start, endpoint, (x, y), rounded) in enumerate(
                        geometry
                    ):
                        if batch is not None:
                            patch_error, reason = (
                                batch[index]["error"],
                                batch[index]["reason"],
                            )
                        else:
                            patch_error, reason = self._photometric(
                                self._previous_bytes,
                                current_bytes,
                                shape,
                                start,
                                endpoint[:2],
                                checks,
                            )
                            if reason is None:
                                reason = self._appearance_at(
                                    current_bytes,
                                    shape,
                                    rounded,
                                    checks,
                                    appearance_cache,
                                )
                        if reason is not None:
                            forward_lost.append(dict(id=track["id"], reason=reason))
                            continue
                        forward.append((track, start, endpoint, (x, y), patch_error))
                        backward_points.append(rounded)
                        backward_initial.append(start)
                    lost.extend(
                        sorted(
                            forward_lost, key=lambda item: eligible_order[item["id"]]
                        )
                    )
                    if forward:
                        reverse, reverse_errors = self._flow(
                            current_lk,
                            self._previous_lk,
                            backward_points,
                            backward_initial,
                        )
                        for item, end_point, vector, error in zip(
                            forward, backward_points, reverse, reverse_errors
                        ):
                            track, start, endpoint, tracked_point, patch_error = item
                            back, reason = self._endpoint(end_point, vector, error)
                            if reason is None:
                                fb_error = _math.hypot(
                                    endpoint[0] - start[0] + back[0] - end_point[0],
                                    endpoint[1] - start[1] + back[1] - end_point[1],
                                )
                                if not self._inside(back[:2], shape):
                                    reason = "backward_border"
                                elif fb_error > self.fb_threshold:
                                    reason = "forward_backward"
                            if reason is not None:
                                lost.append(
                                    dict(
                                        id=track["id"],
                                        reason=(
                                            "backward_" + reason
                                            if reason
                                            in ("status", "residual", "nonfinite")
                                            else reason
                                        ),
                                    )
                                )
                                continue
                            x, y = tracked_point
                            residual = endpoint[2]
                            dx, dy = x - track["x"], y - track["y"]
                            accepted.append(
                                dict(
                                    id=track["id"],
                                    x=x,
                                    y=y,
                                    dx=dx,
                                    dy=dy,
                                    vx=dx / dt,
                                    vy=dy / dt,
                                    age=track["age"] + 1,
                                    error=residual,
                                    fb_error=fb_error,
                                    patch_error=patch_error,
                                )
                            )
            velocity = (
                (
                    self._median([track["vx"] for track in accepted]),
                    self._median([track["vy"] for track in accepted]),
                )
                if accepted
                else (0.0, 0.0)
            )
            tracks, next_id, added = self._select(
                current,
                accepted,
                self._next_id,
                points,
                current_bytes,
                checks,
                appearance_cache,
            )
            self._previous, self._shape = current, shape
            self._previous_lk, self._previous_bytes = current_lk, (
                current_bytes if self.appearance else None
            )
            self._brightness_reference = reference
            self._timestamp, self._clock_explicit = now, explicit
            self._tracks, self._next_id, self._velocity = tracks, next_id, velocity
            return dict(
                tracks=[dict(track) for track in tracks],
                lost=lost,
                added=added,
                retained=len(accepted),
                timestamp=now,
                reset_reason=reset_reason,
                prediction=dict(seeded=seeded, velocity=tuple(velocity)),
                max_level=self.max_level,
                appearance_enabled=self.appearance,
                normalization=normalization,
                checks=checks,
                update_ms=(time.perf_counter() - update_started) * 1000,
            )


__all__ = [n for n in globals() if not n.startswith("_")]
