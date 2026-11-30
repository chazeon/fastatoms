// SPDX-License-Identifier: MIT
/// \file bind_scan.cpp
/// \brief `fastatoms._core.scan`: the resumable frame scanner.
///
/// Scanner(format, cursor=None) takes bytes pushed in any size and returns, per
/// push, a float64 array of shape (m, 6): one row per complete frame,
/// [number, start, end, timestep | NaN, header start | -1, header end | -1].
/// Offsets are byte offsets from the start of the input, a BOM included. Input
/// is read through the buffer protocol, so bytes and memoryviews are not copied
/// unless the scanner holds a partial line from an earlier push.

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/io/scan.hpp"

namespace fastatoms::bindings {

namespace {

/// Raises FrameError(text) with its `frame` attribute set.
[[noreturn]] void raise_frame_error(const py::object& frame_error, const io::scan::ScanError& err) {
    py::object exc = frame_error(err.text);
    exc.attr("frame") = err.frame;
    PyErr_SetObject(frame_error.ptr(), exc.ptr());
    throw py::error_already_set();
}

}  // namespace

void bind_scan(py::module_& m) {
    py::module_ scan = m.def_submodule("scan", "Resumable frame scanner: finds the frames of a trajectory.");

    // FrameError(ValueError) with a `frame` attribute: 0 when the error names no frame.
    py::object frame_error = py::reinterpret_steal<py::object>(
        PyErr_NewException("fastatoms._core.FrameError", PyExc_ValueError, nullptr));
    if (!frame_error) {
        throw py::error_already_set();
    }
    m.attr("FrameError") = frame_error;

    py::class_<io::scan::Stream>(scan, "Scanner")
        .def(py::init([](const std::string& format, const std::optional<py::bytes>& cursor) {
                 if (!cursor) {
                     return std::make_unique<io::scan::Stream>(format);
                 }
                 const std::string bytes = cursor->cast<std::string>();
                 io::scan::Cursor resume;
                 io::scan::ScanError err;
                 if (!io::scan::Cursor::from_bytes(bytes, resume, err)) {
                     throw io::FormatError("scan: " + err.text);
                 }
                 return std::make_unique<io::scan::Stream>(format, io::scan::ScanOptions{}, &resume);
             }),
             py::arg("format"), py::arg("cursor") = py::none(),
             "Scanner for `format` (\"lines-test\" is the test machine). `cursor` is the bytes of "
             "a saved cursor: the scan resumes there.")
        .def(
            "push",
            [frame_error](io::scan::Stream& self, const py::buffer& data, bool final) {
                const py::buffer_info info = data.request();
                if (info.ndim > 1 || (info.ndim == 1 && info.strides[0] != info.itemsize)) {
                    throw py::value_error("scanner input must be a contiguous buffer");
                }
                const auto size = static_cast<std::size_t>(info.size * info.itemsize);
                const std::string_view bytes(static_cast<const char*>(info.ptr), size);

                std::vector<io::scan::FrameRef> refs;
                io::scan::ScanError err;
                if (!self.push(bytes, final, refs, err)) {
                    raise_frame_error(frame_error, err);
                }
                constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
                std::vector<double> flat;
                flat.reserve(6 * refs.size());
                for (const io::scan::FrameRef& r : refs) {
                    flat.push_back(static_cast<double>(r.number));
                    flat.push_back(static_cast<double>(r.span.start));
                    flat.push_back(static_cast<double>(r.span.end));
                    flat.push_back(r.has_timestep ? static_cast<double>(r.timestep) : kNaN);
                    flat.push_back(r.has_header ? static_cast<double>(r.header.start) : -1.0);
                    flat.push_back(r.has_header ? static_cast<double>(r.header.end) : -1.0);
                }
                return move_to_array(std::move(flat),
                                     {static_cast<py::ssize_t>(refs.size()), 6});
            },
            py::arg("data"), py::arg("final"),
            "Pushes the next bytes of the input and returns the frames they complete, as an "
            "(m, 6) float64 array: number, start, end, timestep (NaN if none), header start and "
            "end (-1 if none). The scanner holds the bytes after its last complete line, so push "
            "the bytes that come next. `final` marks the last push.")
        .def_property_readonly(
            "cursor",
            [](const io::scan::Stream& self) { return py::bytes(self.cursor().to_bytes()); },
            "The cursor as bytes (72 bytes, little endian). Pass it to a new Scanner to resume; "
            "that Scanner is then fed from the cursor's offset on.");
}

}  // namespace fastatoms::bindings
