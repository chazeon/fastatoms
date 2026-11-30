// SPDX-License-Identifier: MIT
#pragma once

/// \file vasp.hpp
/// \brief POSCAR / CONTCAR and XDATCAR (read + write).
///
/// XDATCAR frames headed "Cartesian configuration" are read as Cartesian
/// (times the scale), unlike ASE 3.29, which treats every frame as Direct.
///
/// See PLAN.md §4 "VASP" for every edge case the reader must accept. In short:
/// VASP 4 and 5+, labels such as Fe1 / Fe_pv / Fe/hash on the species line
/// (kept in "labels", element via `number_from_label`), negative (volume) and
/// three-component scale factors, selective dynamics per axis, Direct /
/// Cartesian keyed on the first non-blank letter, an optional velocity block,
/// CRLF, Fortran `D` exponents.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "fastatoms/core/atoms.hpp"

namespace fastatoms::io {

struct PoscarReadOptions {
    /// Species for a VASP 4 file (no species line), one entry per count.
    /// Ignored when the file has a species line. Option key: "species".
    std::vector<std::string> species{};
};

struct PoscarWriteOptions {
    bool direct{true};              ///< "direct"
    bool write_labels{true};        ///< "labels": species line from "labels", else symbols
    bool vasp5{true};               ///< "vasp5": false omits the species line; the comment
                                    ///< line then carries the species (VASP 4 convention)
    bool sort{false};               ///< "sort": group by label in first-appearance order;
                                    ///< false groups only consecutive runs (keeps order)
    std::string comment{};          ///< "comment": empty -> info["comment"] or the formula;
                                    ///< with vasp5=false it must equal the species line
                                    ///< (FormatError otherwise)
};

[[nodiscard]] Atoms read_poscar(std::string_view text, const PoscarReadOptions& options = {});
[[nodiscard]] std::string write_poscar(const Atoms& atoms, const PoscarWriteOptions& options = {});

/// Every frame of an XDATCAR, fixed-cell and variable-cell layouts.
[[nodiscard]] std::vector<Atoms> read_xdatcar(std::string_view text,
                                              const PoscarReadOptions& options = {});

/// One XDATCAR frame. A fixed-cell file passes the shared `header` (the lines
/// from the first header through its atom counts line) and `frame` from the
/// configuration line to the frame's last row. A variable-cell frame has its own
/// header, so `frame` starts there and `header` is empty. `first_line` is the
/// 1-based file line of the frame's first line.
/// The span must hold exactly one frame: blank lines may follow it, anything else
/// is a FormatError. A BOM at the start of a frame that starts the file is skipped.
/// \throws FormatError as read_xdatcar does for the same frame.
[[nodiscard]] Atoms read_xdatcar_frame(std::string_view frame, std::string_view header,
                                       const PoscarReadOptions& options, std::uint64_t first_line);

struct XdatcarWriteOptions {
    bool write_labels{true};  ///< "labels": species line from "labels", else symbols
    std::string comment{};    ///< "comment": empty -> info["comment"] of frame 0, else the species
};

/// An XDATCAR (VASP 5 layout, Direct). Every frame must have frame 0's atoms
/// in the same species order; frames must share frame 0's species line exactly,
/// so labels must match too (Fe1 vs Fe is a mismatch). One header when all cells are equal, else a
/// header before each frame (VASP's variable-cell layout). Numbers are the
/// shortest decimals that read back to the same doubles.
/// \throws FormatError for no frames, mismatched atom lists or a singular cell.
[[nodiscard]] std::string write_xdatcar(const std::vector<Atoms>& frames,
                                        const XdatcarWriteOptions& options = {});

}  // namespace fastatoms::io
