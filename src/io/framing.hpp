// SPDX-License-Identifier: MIT
#pragma once

/// \file framing.hpp
/// \brief Internal: the multi-frame readers (extended XYZ, LAMMPS dump, XDATCAR)
///        frame their input with the scanner, then parse each frame with its
///        per-frame parser. The index helpers let `read` parse one frame only.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "fastatoms/io/format.hpp"
#include "fastatoms/io/lammps.hpp"
#include "fastatoms/io/scan.hpp"
#include "fastatoms/io/vasp.hpp"
#include "fastatoms/io/xyz.hpp"

namespace fastatoms::io::detail {

/// The frames of a whole input, as the scanner found them.
struct Framing {
    std::vector<scan::FrameRef> refs;  ///< complete frames, in file order
    bool dropped_tail{false};          ///< a cut frame at the end was dropped
};

/// Frames `text` in `layout` ("extxyz", "lammps-dump" or "xdatcar") with one final
/// push. A scanner error throws FormatError with `prefix` and the scanner's text;
/// no complete frame is an error too.
[[nodiscard]] Framing scan_frames(std::string_view text, std::string_view layout,
                                  std::string_view prefix);

/// The position of frame `index` among `count` frames: a negative index counts
/// from the end (-1 is the last). Throws FormatError when it is out of range.
[[nodiscard]] std::size_t resolve_index(std::size_t count, std::int64_t index);

/// The bytes of `span` in `text`.
[[nodiscard]] std::string_view span_text(std::string_view text, const scan::Span& span);

// Per-format parsers of one ref (the frame's span, from `text`), and the one
// frame at a (possibly negative) index. Defined beside each reader.
[[nodiscard]] Atoms read_xyz_ref(std::string_view text, const scan::FrameRef& ref,
                                 const XyzReadOptions& options);
[[nodiscard]] Atoms read_xyz_at(std::string_view text, const XyzReadOptions& options,
                                std::int64_t index);
[[nodiscard]] Atoms read_lammps_dump_ref(std::string_view text, const scan::FrameRef& ref,
                                         const LammpsDumpReadOptions& options);
[[nodiscard]] Atoms read_lammps_dump_at(std::string_view text,
                                        const LammpsDumpReadOptions& options,
                                        std::int64_t index);
[[nodiscard]] Atoms read_xdatcar_ref(std::string_view text, const scan::FrameRef& ref,
                                     const PoscarReadOptions& options, std::size_t header_base);
[[nodiscard]] Atoms read_xdatcar_at(std::string_view text, const PoscarReadOptions& options,
                                    std::int64_t index);

}  // namespace fastatoms::io::detail
