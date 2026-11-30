// SPDX-License-Identifier: MIT
/// \file bind_scan.cpp
/// \brief `fastatoms._core.scan`: the resumable frame scanner.
///
/// Scanner(format, cursor=None, name=None) takes bytes pushed in any size and
/// returns, per push, a float64 array of shape (m, 7): one row per complete
/// frame, [number, start, end, timestep | NaN, header start | -1, header end | -1,
/// first line]. Offsets are byte offsets from the start of the input, a BOM
/// included. Input is read through the buffer protocol, so bytes and memoryviews
/// are not copied unless the scanner holds a partial line from an earlier push.
///
/// Every scanner error is a FrameError (a ValueError): an unknown format, a bad
/// cursor, end() before the final push, a framing error. Its `frame` is the frame
/// it names, None for none. A `name` is prepended to the message as "name: ".

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/io/scan.hpp"

namespace fastatoms::bindings {

namespace {

/// A scanner as Python holds it: the stream, and the name its errors carry.
struct PyScanner {
    PyScanner(std::string_view format, const io::scan::Cursor* resume, std::string scanner_name)
        : name(std::move(scanner_name)), stream(format, resume) {}

    std::string name;
    io::scan::Stream stream;
};

/// Raises FrameError(name: text) with its `frame` attribute set (None for 0).
[[noreturn]] void raise_frame_error(const py::object& frame_error, const std::string& name,
                                    const std::string& text, std::uint32_t frame) {
    const std::string message = name.empty() ? text : name + ": " + text;
    py::object exc = frame_error(message);
    exc.attr("frame") = frame == 0 ? py::none() : py::object(py::int_(frame));
    PyErr_SetObject(frame_error.ptr(), exc.ptr());
    throw py::error_already_set();
}

}  // namespace

void bind_scan(py::module_& m) {
    py::module_ scan = m.def_submodule("scan", "Resumable frame scanner: finds the frames of a trajectory.");

    // FrameError(ValueError) with a `frame` attribute: None when the error names no frame.
    py::object frame_error = py::reinterpret_steal<py::object>(
        PyErr_NewException("fastatoms._core.FrameError", PyExc_ValueError, nullptr));
    if (!frame_error) {
        throw py::error_already_set();
    }
    m.attr("FrameError") = frame_error;

    py::class_<PyScanner>(scan, "Scanner")
        .def(py::init([frame_error](const std::string& format, const std::optional<py::bytes>& cursor,
                                    const std::optional<std::string>& name) {
                 const std::string scanner_name = name.value_or("");
                 std::optional<std::string> failure;
                 std::unique_ptr<PyScanner> made;
                 try {
                     if (!cursor) {
                         made = std::make_unique<PyScanner>(format, nullptr, scanner_name);
                     } else {
                         const std::string bytes = cursor->cast<std::string>();
                         io::scan::Cursor resume;
                         io::scan::ScanError err;
                         if (!io::scan::Cursor::from_bytes(bytes, resume, err)) {
                             failure = "scan: " + err.text;
                         } else {
                             made = std::make_unique<PyScanner>(format, &resume, scanner_name);
                         }
                     }
                 } catch (const io::FormatError& e) {
                     failure = e.what();
                 }
                 if (failure) {
                     raise_frame_error(frame_error, scanner_name, *failure, 0);
                 }
                 return made;
             }),
             py::arg("format"), py::arg("cursor") = py::none(), py::arg("name") = py::none(),
             "Scanner for `format`: \"lammps-dump\" (or \"dump\"), \"extxyz\", \"xdatcar\" (or "
             "\"vasp-xdatcar\"), or \"lines-test\" in test builds. The input must be that layout by "
             "its content (see sniff). `cursor` is the bytes of a saved cursor: the scan resumes "
             "there. `name` is prepended to the messages of its errors.")
        .def(
            "push",
            [frame_error](PyScanner& self, const py::buffer& data, bool final) {
                const py::buffer_info info = data.request();
                if (info.itemsize != 1) {
                    throw py::value_error("scanner input must be bytes: a buffer of itemsize 1");
                }
                if (info.ndim > 1 || (info.ndim == 1 && info.strides[0] != info.itemsize)) {
                    throw py::value_error("scanner input must be a contiguous buffer");
                }
                const auto size = static_cast<std::size_t>(info.size);
                const std::string_view bytes(static_cast<const char*>(info.ptr), size);

                std::vector<io::scan::FrameRef> refs;
                io::scan::ScanError err;
                if (!self.stream.push(bytes, final, refs, err)) {
                    raise_frame_error(frame_error, self.name, err.text, err.frame);
                }
                constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
                std::vector<double> flat;
                flat.reserve(7 * refs.size());
                for (const io::scan::FrameRef& r : refs) {
                    flat.push_back(static_cast<double>(r.number));
                    flat.push_back(static_cast<double>(r.span.start));
                    flat.push_back(static_cast<double>(r.span.end));
                    flat.push_back(r.has_timestep ? static_cast<double>(r.timestep) : kNaN);
                    flat.push_back(r.has_header ? static_cast<double>(r.header.start) : -1.0);
                    flat.push_back(r.has_header ? static_cast<double>(r.header.end) : -1.0);
                    flat.push_back(static_cast<double>(r.first_line));
                }
                return move_to_array(std::move(flat), {static_cast<py::ssize_t>(refs.size()), 7});
            },
            py::arg("data"), py::arg("final"),
            "Pushes the next bytes of the input and returns the frames they complete, as an "
            "(m, 7) float64 array: number, start, end, timestep (NaN if none), header start and "
            "end (-1 if none), first line. The scanner holds the bytes after its last complete "
            "line, so push the bytes that come next. `final` marks the last push. A frame still "
            "open then is dropped; end() reports it. An error discards the rows of this push.")
        .def(
            "end",
            [frame_error](const PyScanner& self) {
                std::optional<std::string> failure;
                std::optional<io::scan::ScanEnd> outcome;
                try {
                    outcome = self.stream.end();
                } catch (const io::FormatError& e) {
                    failure = e.what();
                }
                if (failure) {
                    raise_frame_error(frame_error, self.name, *failure, 0);
                }
                py::dict out;
                out["dropped_tail"] = outcome->dropped_tail;
                out["frames"] = outcome->frames;
                return out;
            },
            "The outcome of the final push, as a dict: `dropped_tail` (bool, an open frame was "
            "cut and dropped) and `frames` (complete frames emitted). Raises FrameError before the "
            "final push.")
        .def_property_readonly(
            "cursor",
            [](const PyScanner& self) { return py::bytes(self.stream.cursor().to_bytes()); },
            "The cursor as bytes (little endian: 48 bytes, then 8 per machine word). Pass it to a "
            "new Scanner to resume; that Scanner is then fed from the cursor's offset on.");

    scan.def(
        "sniff",
        [frame_error](const py::buffer& data, bool final) {
            const py::buffer_info info = data.request();
            if (info.itemsize != 1 || info.ndim > 1 || (info.ndim == 1 && info.strides[0] != info.itemsize)) {
                throw py::value_error("sniff input must be contiguous bytes");
            }
            const std::string_view bytes(static_cast<const char*>(info.ptr), static_cast<std::size_t>(info.size));
            return std::string(io::scan::sniff(bytes, final));
        },
        py::arg("data"), py::arg("final"),
        "The layout of the input from its first bytes: \"lammps-dump\", \"extxyz\" or \"xdatcar\"; "
        "\"none\" when it is not a multi-frame layout; \"undecided\" when more bytes are needed "
        "(only with final=False). A BOM is skipped.");

    scan.def(
        "frame_text",
        [frame_error](const py::buffer& data, const std::vector<double>& row, const std::string& format) {
            if (row.size() != 7) {
                throw py::value_error("frame_text: a ref is one row of a scanner push (7 values)");
            }
            const py::buffer_info info = data.request();
            if (info.itemsize != 1 || info.ndim > 1 || (info.ndim == 1 && info.strides[0] != info.itemsize)) {
                throw py::value_error("frame_text input must be contiguous bytes");
            }
            const std::string_view bytes(static_cast<const char*>(info.ptr), static_cast<std::size_t>(info.size));
            // The row layout of Scanner.push: number, start, end, timestep | NaN, header start | -1,
            // header end | -1, first line.
            io::scan::FrameRef ref;
            ref.number = static_cast<std::uint32_t>(row[0]);
            ref.span = io::scan::Span{static_cast<std::uint64_t>(row[1]), static_cast<std::uint64_t>(row[2])};
            if (!std::isnan(row[3])) {
                ref.has_timestep = true;
                ref.timestep = static_cast<std::int64_t>(row[3]);
            }
            if (row[4] >= 0) {
                ref.has_header = true;
                ref.header = io::scan::Span{static_cast<std::uint64_t>(row[4]), static_cast<std::uint64_t>(row[5])};
            }
            ref.first_line = static_cast<std::uint64_t>(row[6]);
            try {
                return io::scan::frame_text(bytes, ref, format);
            } catch (const io::FormatError& e) {
                raise_frame_error(frame_error, "", e.what(), 0);
            }
        },
        py::arg("data"), py::arg("ref"), py::arg("format"),
        "The canonical text of one frame: `ref` is a row of a Scanner.push result, `data` the whole "
        "input, `format` the layout name (\"lammps-dump\", \"extxyz\" or \"xdatcar\"). Each kept line "
        "is its content and one LF; the XDATCAR header comes first.");
}

}  // namespace fastatoms::bindings
