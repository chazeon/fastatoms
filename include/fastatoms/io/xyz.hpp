// SPDX-License-Identifier: MIT
#pragma once

/// \file xyz.hpp
/// \brief Plain XYZ and extended XYZ (read + write, multi-frame).
///
/// Plain XYZ: no cell, pbc all false, the comment line kept verbatim in
/// info["comment"] and never parsed as key=value (as ASE's ase.io.xyz reader).
/// Extended XYZ: Lattice (pbc defaults to T T T, `pbc=` overrides),
/// Properties columns -> positions / arrays (string columns kept as string
/// arrays, one space-joined value per atom when a column has several tokens;
/// a `species` column also fills "labels"), other key=value pairs -> info.
/// Number formatting on write is shortest round-trip.
///
/// Framing (both formats): frame boundaries come from the scanner's extended XYZ
/// layout, which reads a `Properties=` key of the comment line for the row width.
/// So plain XYZ (format "xyz") is framed by a Properties= width too, although its
/// comment line is never parsed: with Properties=species:S:1:pos:R:3:x:R:2 a row
/// needs six fields. Fields are split on spaces and tabs only.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "fastatoms/core/atoms.hpp"

namespace fastatoms::io {

struct XyzReadOptions {
    bool extended{true};  ///< false reads plain XYZ: the comment line is never parsed
};

[[nodiscard]] std::vector<Atoms> read_xyz(std::string_view text,
                                          const XyzReadOptions& options = {});

/// One frame. `frame` starts at the atom count line and runs through the frame's
/// last line (its atoms and any VEC lines); `first_line` is that line's 1-based
/// number in the file, so messages name file lines. `header` is unused for XYZ
/// and is passed empty. `frame` must hold exactly one frame: blank lines may
/// follow it, anything else is a FormatError.
/// \throws FormatError as read_xyz does for the same frame.
[[nodiscard]] Atoms read_xyz_frame(std::string_view frame, std::string_view header,
                                   const XyzReadOptions& options, std::uint64_t first_line);

struct XyzWriteOptions {
    bool extended{true};   ///< false writes plain XYZ (symbols + positions, comment line)
    int precision{0};      ///< 0 = shortest round-trip, 1 to 17 significant digits; else FormatError
};

[[nodiscard]] std::string write_xyz(const Atoms& atoms, const XyzWriteOptions& options = {});
[[nodiscard]] std::string write_xyz(const std::vector<Atoms>& frames,
                                    const XyzWriteOptions& options = {});

}  // namespace fastatoms::io
