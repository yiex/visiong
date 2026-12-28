// SPDX-License-Identifier: LGPL-3.0-or-later
#include "internal/bindings_common.h"
#include "internal/media_input.h"
#include "visiong/modules/DisplayUSB.h"

namespace {
bool send_buffer(DisplayUSB& display, py::buffer jpeg, uint32_t width, uint32_t height) {
    auto info = jpeg.request();
    if (info.ndim != 1 || info.itemsize != 1 || info.strides[0] != 1) {
        throw py::value_error("Pass contiguous JPEG bytes.");
    }
    py::gil_scoped_release release;
    return display.send_jpeg(info.ptr, static_cast<size_t>(info.size), width, height);
}

py::object read_usb_command() {
    std::string line;
    if (!DisplayUSB::read_command(line)) return py::none();
    PyObject* value = PyUnicode_DecodeUTF8(line.data(), static_cast<Py_ssize_t>(line.size()), "replace");
    if (!value) throw py::error_already_set();
    return py::reinterpret_steal<py::str>(value);
}
}  // namespace

void bind_usb(py::module_& m) {
    m.def("_media_receive", &visiong::MediaReader::receive, py::call_guard<py::gil_scoped_release>());
    py::class_<DisplayUSB>(m, "DisplayUSB", "Send JPEG frames to the board's VisionG USB service.")
        .def(py::init<int, int>(), "jpeg_quality"_a = 75, "mpp_channel"_a = -1)
        .def_static("available", &DisplayUSB::available, "True when the launcher supplied a connected USB preview socket.")
        .def("init", &DisplayUSB::init, "jpeg_quality"_a = 75, "mpp_channel"_a = -1,
             py::call_guard<py::gil_scoped_release>())
        .def("display", &DisplayUSB::display, "img_buf"_a, py::call_guard<py::gil_scoped_release>())
        // Compatibility with scripts written against the first USB build.
        .def(py::init<int, int>(), "quality"_a, "mpp_channel"_a = -1)
        .def("show", &DisplayUSB::display, "image"_a, py::call_guard<py::gil_scoped_release>())
        .def("display", &DisplayUSB::display, "image"_a, py::call_guard<py::gil_scoped_release>())
        .def("show", &send_buffer, "image"_a, "width"_a = 0, "height"_a = 0)
        .def("display", &send_buffer, "image"_a, "width"_a = 0, "height"_a = 0)
        .def("send_jpeg", &send_buffer, "jpeg"_a, "width"_a = 0, "height"_a = 0,
             "Send a pre-encoded JPEG without acquiring an MPP channel.")
        .def_property("jpeg_quality", &DisplayUSB::quality, &DisplayUSB::set_quality)
        .def_property("quality", &DisplayUSB::quality, &DisplayUSB::set_quality)
        .def("submit", &DisplayUSB::submit, "image"_a, "copy"_a=false,
             py::call_guard<py::gil_scoped_release>(),
             "Queue the latest preview, replacing any waiting frame. Treat DMA input as read-only until "
             "flush(), or use copy=True. CPU arrays are always copied.")
        .def("flush", &DisplayUSB::flush, "timeout_ms"_a=2000, py::call_guard<py::gil_scoped_release>(),
             "Wait for pending USB frames. Returns False on timeout and raises on worker failure.")
        .def("stats", [](const DisplayUSB& display) {
            const auto p = display.stats();
            return py::dict("sent"_a=p.sent, "bytes"_a=p.bytes, "dma_inputs"_a=p.dma_inputs,
                            "staged_inputs"_a=p.staged_inputs, "wrapped_packets"_a=p.wrapped_packets,
                            "errors"_a=p.errors, "submitted"_a=p.submitted, "superseded"_a=p.superseded,
                            "queue_copies"_a=p.queue_copies, "pending"_a=p.pending, "busy"_a=p.busy);
        })
        .def("is_initialized", &DisplayUSB::is_initialized)
        .def("get_mpp_channel", &DisplayUSB::get_mpp_channel)
        .def("close", &DisplayUSB::release, py::call_guard<py::gil_scoped_release>())
        .def("release", &DisplayUSB::release, py::call_guard<py::gil_scoped_release>())
        .def_static("read_command", &read_usb_command);
    m.def("read_command", &read_usb_command, "Return one USB command without blocking, or None.");
}
