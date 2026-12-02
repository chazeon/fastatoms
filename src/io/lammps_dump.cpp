// SPDX-License-Identifier: MIT
#include "fastatoms/io/lammps.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/elements.hpp"
#include "lammps_common.hpp"
#include "framing.hpp"

namespace fastatoms::io {
namespace {

using namespace lammps_common;

/// The box of one frame, already converted to the origin-shifted cell.
struct FrameBox {
    Mat3 matrix{};
    Vec3 origin{};
    std::array<bool, 3> pbc{false, false, false};
};

bool is_tilt_name(std::string_view s) { return s == "xy" || s == "xz" || s == "yz"; }

/// Field separators of the dump grammar: spaces and tabs only (the spec's S5), so
/// \v and \f stay in a field.
bool is_dump_space(char c) noexcept { return c == ' ' || c == '\t'; }

/// The line's fields, split on spaces and tabs.
std::vector<std::string_view> dump_fields(std::string_view line) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && is_dump_space(line[i])) {
            ++i;
        }
        const std::size_t start = i;
        while (i < line.size() && !is_dump_space(line[i])) {
            ++i;
        }
        if (i > start) {
            out.push_back(line.substr(start, i - start));
        }
    }
    return out;
}

/// The fields after "ITEM:" on an ITEM: line (the block name is the first), or
/// nullopt for any other line. The spaces and tabs around the colon are optional,
/// so "ITEM:ATOMS" and "ITEM: ATOMS" are the same block (the spec's dumpHeader).
std::optional<std::vector<std::string_view>> item_tokens(std::string_view line) {
    while (!line.empty() && is_dump_space(line.front())) {
        line.remove_prefix(1);
    }
    while (!line.empty() && is_dump_space(line.back())) {
        line.remove_suffix(1);
    }
    if (line.substr(0, 5) != "ITEM:") {
        return std::nullopt;
    }
    return dump_fields(line.substr(5));
}

/// A token that is one run of digits: the spec's integer (no sign, no exponent).
bool is_digits(std::string_view token) {
    return !token.empty() && std::all_of(token.begin(), token.end(), [](char c) {
               return c >= '0' && c <= '9';
           });
}

/// The integer of a digits-only token. Throws, naming the line, when it does not fit.
std::int64_t parse_digits(std::string_view token, std::size_t line_number) {
    std::int64_t value = 0;
    if (!is_digits(token) || !try_parse_int(token, value)) {
        line_error(line_number, "expected an integer, got '" + std::string(token) + "'");
    }
    return value;
}

/// Marks the last frame of a dump whose trailing frame was cut and dropped.
void mark_truncated(Atoms& atoms) {
    // Overwrites an existing key (a comment's own "truncated=" is replaced), so one key remains.
    Value::Map info = atoms.info().as_map();
    for (Value::Item& item : info) {
        if (item.first == "truncated") {
            item.second = Value(true);
            atoms.set_info(Value(std::move(info)));
            return;
        }
    }
    info.emplace_back("truncated", Value(true));
    atoms.set_info(Value(std::move(info)));
}

/// The box of the BOX BOUNDS block at line index `i` (its ITEM: line), whose
/// arguments are `tail`. Its three rows are the next three non-blank lines, and
/// `i` is left at the last of them. Another ITEM: line before the third row is
/// an error (the spec's BOX rule). `first_line` is the file line of index 0.
FrameBox read_box(const util::LineIndex& lines, std::size_t& i, std::size_t first_line,
                  const std::vector<std::string_view>& tail) {
    const std::size_t item = i;
    FrameBox box;
    if (tail.size() >= 3) {
        const std::size_t k = tail.size() - 3;
        for (std::size_t d = 0; d < 3; ++d) {
            // "pp", "ff", "fs", "ss" or "mm" per axis: periodic when it has a 'p'.
            box.pbc[d] = tail[k + d].find_first_of("pP") != std::string_view::npos;
        }
    }

    std::vector<std::vector<std::string_view>> rows;
    std::vector<std::size_t> row_lines;
    std::size_t at = item;
    for (std::size_t r = 0; r < 3; ++r) {
        std::size_t j = at + 1;
        while (j < lines.size() && dump_fields(lines[j]).empty()) {
            ++j;
        }
        if (j >= lines.size() || item_tokens(lines[j])) {
            line_error(first_line + item, "frame has a BOX BOUNDS block with " +
                                              std::to_string(r) + " lines, but it needs 3");
        }
        rows.push_back(dump_fields(lines[j]));
        row_lines.push_back(first_line + j);
        at = j;
    }
    i = at;


    const bool general = tail.size() >= 2 && tail[0] == "abc" && tail[1] == "origin";
    if (general) {
        Mat3 m{};
        Vec3 origin{};
        for (std::size_t r = 0; r < 3; ++r) {
            if (rows[r].size() < 4) {
                line_error(row_lines[r], "general triclinic BOX BOUNDS rows need 4 numbers");
            }
            m.set_row(r, Vec3(parse_double(rows[r][0], row_lines[r]),
                              parse_double(rows[r][1], row_lines[r]),
                              parse_double(rows[r][2], row_lines[r])));
            origin[r] = parse_double(rows[r][3], row_lines[r]);
        }
        box.matrix = m;
        box.origin = origin;
        return box;
    }

    for (std::size_t r = 0; r < 3; ++r) {
        if (rows[r].size() < 2) {
            line_error(row_lines[r], "BOX BOUNDS rows need lo and hi");
        }
    }
    double lo[3], hi[3];
    for (std::size_t d = 0; d < 3; ++d) {
        lo[d] = parse_double(rows[d][0], row_lines[d]);
        hi[d] = parse_double(rows[d][1], row_lines[d]);
    }

    const bool tilted = tail.size() >= 6 && is_tilt_name(tail[0]) && is_tilt_name(tail[1]) &&
                        is_tilt_name(tail[2]);
    if (!tilted) {
        box.origin = Vec3(lo[0], lo[1], lo[2]);
        box.matrix = restricted_cell(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 0.0, 0.0, 0.0)
                         .matrix();
        return box;
    }

    // Tilt factors: row r carries the tilt named by header label r.
    double tilt_xy = 0.0, tilt_xz = 0.0, tilt_yz = 0.0;
    for (std::size_t r = 0; r < 3; ++r) {
        if (rows[r].size() < 3) {
            line_error(row_lines[r], "tilted BOX BOUNDS rows need lo, hi and a tilt");
        }
        const double tilt = parse_double(rows[r][2], row_lines[r]);
        if (tail[r] == "xy") {
            tilt_xy = tilt;
        } else if (tail[r] == "xz") {
            tilt_xz = tilt;
        } else {
            tilt_yz = tilt;
        }
    }

    // LAMMPS writes the bounds that enclose the tilted box (see
    // https://docs.lammps.org/dump.html); undo them.
    const double xlo = lo[0] - std::min({0.0, tilt_xy, tilt_xz, tilt_xy + tilt_xz});
    const double xhi = hi[0] - std::max({0.0, tilt_xy, tilt_xz, tilt_xy + tilt_xz});
    const double ylo = lo[1] - std::min(0.0, tilt_yz);
    const double yhi = hi[1] - std::max(0.0, tilt_yz);
    const double zlo = lo[2];
    const double zhi = hi[2];
    box.origin = Vec3(xlo, ylo, zlo);
    box.matrix = restricted_cell(xhi - xlo, yhi - ylo, zhi - zlo, tilt_xy, tilt_xz, tilt_yz)
                     .matrix();
    return box;
}

/// Parses one frame: `lines` holds its lines from the ITEM: TIMESTEP line (index 0)
/// through the line that completes it, as the scanner gives them. `first_line` is
/// index 0's file line, for messages. The blocks are read in the order they come:
/// the TIMESTEP and NUMBER OF ATOMS values are the next non-blank line, the BOX
/// BOUNDS rows are the next three non-blank lines, and the ATOMS rows are the next
/// NUMBER OF ATOMS non-blank lines. Other blocks, and stray text, are skipped.
Atoms parse_frame(const util::LineIndex& lines, std::size_t first_line,
                  const LammpsDumpReadOptions& options) {
    std::int64_t timestep = 0;
    std::int64_t natoms = -1;
    std::optional<FrameBox> box;
    std::vector<std::string> names;
    std::vector<std::vector<std::string_view>> columns;
    std::vector<std::size_t> row_lines;  // 1-based line of each atom row
    bool have_atoms = false;
    bool have_natoms = false;
    bool have_box_block = false;
    const std::size_t start_line = first_line;

    // The first non-blank line from `from` on, or the line count.
    const auto next_nonblank = [&lines](std::size_t from) {
        std::size_t j = from;
        while (j < lines.size() && dump_fields(lines[j]).empty()) {
            ++j;
        }
        return j;
    };
    // The single digits-only field of the value line after a block's ITEM: line.
    const auto value_after = [&](std::size_t item, const char* what) {
        const std::size_t value = next_nonblank(item + 1);
        const auto f = value < lines.size() ? dump_fields(lines[value]) : std::vector<std::string_view>{};
        if (f.size() != 1 || !is_digits(f[0])) {
            line_error(first_line + item, std::string("ITEM: ") + what + " block has no " +
                                              (what[0] == 'T' ? "number" : "count"));
        }
        return std::pair<std::size_t, std::int64_t>{value, parse_digits(f[0], first_line + value)};
    };

    std::size_t i = 0;
    while (i < lines.size()) {
        const auto item = item_tokens(lines[i]);
        if (!item) {
            ++i;  // a blank line, or stray text between blocks
            continue;
        }
        const std::vector<std::string_view>& t = *item;
        const std::size_t lineno = first_line + i;
        if (!t.empty() && t[0] == "TIMESTEP") {
            const auto [value, step] = value_after(i, "TIMESTEP");
            timestep = step;
            i = value + 1;
        } else if (t.size() >= 2 && t[0] == "NUMBER" && t[1] == "OF") {
            if (have_natoms) {
                line_error(lineno, "repeated ITEM: NUMBER OF ATOMS in one frame");
            }
            have_natoms = true;
            const auto [value, count] = value_after(i, "NUMBER OF ATOMS");
            natoms = count;
            i = value + 1;
        } else if (t.size() >= 2 && t[0] == "BOX" && t[1] == "BOUNDS") {
            if (have_box_block) {
                line_error(lineno, "repeated ITEM: BOX BOUNDS in one frame");
            }
            have_box_block = true;
            const std::vector<std::string_view> tail(t.begin() + 2, t.end());
            box = read_box(lines, i, first_line, tail);
            ++i;
        } else if (!t.empty() && t[0] == "ATOMS") {
            if (natoms < 0) {
                line_error(lineno, "ITEM: ATOMS before NUMBER OF ATOMS");
            }
            if (have_atoms) {
                line_error(lineno, "repeated ITEM: ATOMS block in one frame");
            }
            names.clear();
            for (std::size_t k = 1; k < t.size(); ++k) {
                names.emplace_back(t[k]);
            }
            columns.assign(names.size(), std::vector<std::string_view>{});
            row_lines.clear();
            const auto want = static_cast<std::size_t>(natoms);
            ++i;
            std::size_t read = 0;
            while (read < want) {
                if (i >= lines.size() || item_tokens(lines[i])) {
                    line_error(lineno, "ITEM: ATOMS block has fewer rows than NUMBER OF ATOMS declares");
                }
                const auto row = dump_fields(lines[i]);
                const std::size_t row_line = first_line + i;
                ++i;
                if (row.empty()) {
                    continue;
                }
                if (row.size() != names.size()) {
                    line_error(row_line, "expected " + std::to_string(names.size()) +
                                             " columns, got " + std::to_string(row.size()));
                }
                for (std::size_t k = 0; k < row.size(); ++k) {
                    columns[k].push_back(row[k]);
                }
                row_lines.push_back(row_line);
                ++read;
            }
            have_atoms = true;
        } else {
            ++i;  // TIME, UNITS and other blocks: their body is skipped
        }
    }

    if (!have_atoms) {
        line_error(start_line, "frame has no ITEM: ATOMS block");
    }
    if (!box) {
        line_error(start_line, "frame has no ITEM: BOX BOUNDS block");
    }


    const auto n = static_cast<std::size_t>(natoms);
    for (const auto& column : columns) {
        if (column.size() != n) {
            line_error(start_line, "ITEM: ATOMS column length differs from NUMBER OF ATOMS");
        }
    }
    const auto column_index = [&names](const std::string& name) -> int {
        const auto it = std::find(names.begin(), names.end(), name);
        return it == names.end() ? -1 : static_cast<int>(it - names.begin());
    };
    const auto has_all = [&](std::initializer_list<const char*> cols) {
        return std::all_of(cols.begin(), cols.end(),
                           [&](const char* c) { return column_index(c) >= 0; });
    };
    const auto col = [&](const std::string& name) -> const std::vector<std::string_view>& {
        return columns[static_cast<std::size_t>(column_index(name))];
    };

    // Atoms sorted by id when there is an id column and options.order is set;
    // file order otherwise.
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const int id_col = column_index("id");
    if (id_col >= 0 && options.order) {
        std::vector<std::int64_t> file_ids(n);
        for (std::size_t r = 0; r < n; ++r) {
            file_ids[r] = parse_int(col("id")[r], row_lines[r]);
        }
        std::stable_sort(order.begin(), order.end(), [&file_ids](std::size_t a, std::size_t b) {
            return file_ids[a] < file_ids[b];
        });
    }
    // Accessors by sorted position k; errors name the row's own line.
    const auto numbers_of = [&](const std::string& name) {
        std::vector<double> out(n);
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t r = order[k];
            out[k] = parse_double(col(name)[r], row_lines[r]);
        }
        return out;
    };
    const auto ints_of = [&](const std::string& name) {
        std::vector<std::int64_t> out(n);
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t r = order[k];
            out[k] = parse_int(col(name)[r], row_lines[r]);
        }
        return out;
    };

    // Coordinates. Columns are x, y, z with a base of "", "s" (scaled), "u"
    // (unwrapped) or "su" (scaled and unwrapped), tried in the order of the
    // PLAN.md priority list.
    const Mat3 M = box->matrix;
    const Vec3 origin = box->origin;
    const bool has_image = has_all({"ix", "iy", "iz"});
    const std::vector<std::string> priority =
        options.unwrap ? std::vector<std::string>{"u", "su", "", "s"}
                       : std::vector<std::string>{"", "s", "u", "su"};

    std::vector<double> positions(3 * n, 0.0);
    bool found = false;
    for (const std::string& base : priority) {
        const std::string names3[3] = {std::string("x") + base, std::string("y") + base,
                                       std::string("z") + base};
        if (!has_all({names3[0].c_str(), names3[1].c_str(), names3[2].c_str()})) {
            continue;
        }
        found = true;
        const bool scaled = base == "s" || base == "su";
        // Image flags shift the wrapped coordinates (x, or xs as a fraction of
        // the box). xu and xsu are unwrapped already, so they are left alone.
        const bool use_image = options.unwrap && has_image && (base.empty() || base == "s");
        const std::vector<double> x = numbers_of(names3[0]);
        const std::vector<double> y = numbers_of(names3[1]);
        const std::vector<double> z = numbers_of(names3[2]);
        std::vector<std::int64_t> ix, iy, iz;
        if (use_image) {
            ix = ints_of("ix");
            iy = ints_of("iy");
            iz = ints_of("iz");
        }
        for (std::size_t k = 0; k < n; ++k) {
            // Fractional -> Cartesian with the rows of the cell; otherwise
            // shift to the box origin.
            Vec3 p = scaled ? Vec3(x[k], y[k], z[k]) * M : Vec3(x[k], y[k], z[k]) - origin;
            if (use_image) {
                p += static_cast<double>(ix[k]) * M.row(0) + static_cast<double>(iy[k]) * M.row(1) +
                     static_cast<double>(iz[k]) * M.row(2);
            }
            p.store(positions.data() + 3 * k);
        }
        break;
    }
    if (!found) {
        throw FormatError("LAMMPS dump: no coordinate columns (x, xs, xu or xsu)");
    }

    // Species, per row: an explicit `types` entry for the row's type decides
    // (the caller's choice beats the file, and the element column is then
    // not consulted, nor validated); else the 'element' column; else 'type',
    // an integer type or a label (a label is its own species name). The
    // 'type' array is decoded separately below, so it survives either way.
    std::vector<int> numbers(n);
    std::vector<std::string> labels(n);
    const int element_col = column_index("element");
    const int type_col = column_index("type");
    if (element_col < 0 && type_col < 0) {
        throw FormatError("LAMMPS dump: needs a 'type' or 'element' column");
    }
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t r = order[k];
        const std::size_t line = row_lines[r];
        std::int64_t t = 0;
        const bool integer_type = type_col >= 0 && try_parse_int(col("type")[r], t);
        const auto mapped = integer_type ? options.types.find(static_cast<int>(t))
                                         : options.types.end();
        if (mapped != options.types.end()) {
            labels[k] = mapped->second;
            numbers[k] = element_of_label(mapped->second, line);
        } else if (element_col >= 0) {
            const std::string label(col("element")[r]);
            labels[k] = label;
            numbers[k] = label == "X" ? kDummyAtomicNumber : element_of_label(label, line);
        } else if (integer_type) {
            // A type with no label, and not in the map, is the dummy X named by its number.
            labels[k] = std::to_string(t);
            numbers[k] = kDummyAtomicNumber;
        } else {
            // A type label such as "Fe1" or "O": the element when it names one.
            const std::string_view token = col("type")[r];
            labels[k] = std::string(token);
            const int z = try_number_from_label(token);
            numbers[k] = z >= 0 ? z : kDummyAtomicNumber;
        }
    }
    // The 'type' array holds integers only, and only when every row has one.
    bool type_numeric = type_col >= 0;
    std::vector<std::int64_t> type_ints(n, 0);
    if (type_numeric) {
        for (std::size_t k = 0; k < n && type_numeric; ++k) {
            type_numeric = try_parse_int(col("type")[order[k]], type_ints[k]);
        }
    }

    Atoms atoms(numbers, positions, Cell(box->matrix, box->pbc));
    atoms.set_string_array("labels", labels);
    if (id_col >= 0) {
        atoms.set_int_array("id", ints_of("id"));
    }
    if (type_numeric) {
        atoms.set_int_array("type", type_ints);
    }
    if (column_index("mol") >= 0) {
        atoms.set_int_array("mol", ints_of("mol"));
    }
    if (has_image) {
        std::vector<std::int64_t> img(3 * n);
        const auto ix = ints_of("ix");
        const auto iy = ints_of("iy");
        const auto iz = ints_of("iz");
        for (std::size_t k = 0; k < n; ++k) {
            img[3 * k] = ix[k];
            img[3 * k + 1] = iy[k];
            img[3 * k + 2] = iz[k];
        }
        atoms.set_int_array("image", img, 3);
    }
    if (column_index("q") >= 0) {
        atoms.set_charges(numbers_of("q"));
    }
    if (has_all({"vx", "vy", "vz"})) {
        const auto vx = numbers_of("vx");
        const auto vy = numbers_of("vy");
        const auto vz = numbers_of("vz");
        std::vector<double> v(3 * n);
        for (std::size_t k = 0; k < n; ++k) {
            v[3 * k] = vx[k];
            v[3 * k + 1] = vy[k];
            v[3 * k + 2] = vz[k];
        }
        atoms.set_velocities(v);
    }
    if (has_all({"fx", "fy", "fz"})) {
        const auto fx = numbers_of("fx");
        const auto fy = numbers_of("fy");
        const auto fz = numbers_of("fz");
        std::vector<double> force(3 * n);
        for (std::size_t k = 0; k < n; ++k) {
            force[3 * k] = fx[k];
            force[3 * k + 1] = fy[k];
            force[3 * k + 2] = fz[k];
        }
        atoms.set_array("forces", force, 3);
    }

    // Every column not consumed above becomes an array named after it. A
    // component that does not complete a triplet (a lone vx, say) is kept
    // on its own.
    std::vector<std::string> consumed = {"id", "type", "element", "mol", "q"};
    const auto consume = [&consumed](std::initializer_list<const char*> cols) {
        consumed.insert(consumed.end(), cols.begin(), cols.end());
    };
    if (has_image) {
        consume({"ix", "iy", "iz"});
    }
    if (has_all({"vx", "vy", "vz"})) {
        consume({"vx", "vy", "vz"});
    }
    if (has_all({"fx", "fy", "fz"})) {
        consume({"fx", "fy", "fz"});
    }
    for (const char* base : {"", "s", "u", "su"}) {
        const std::string names3[3] = {std::string("x") + base, std::string("y") + base,
                                       std::string("z") + base};
        if (has_all({names3[0].c_str(), names3[1].c_str(), names3[2].c_str()})) {
            consumed.insert(consumed.end(), names3, names3 + 3);
        }
    }
    for (std::size_t c = 0; c < names.size(); ++c) {
        const std::string& name = names[c];
        if (std::find(consumed.begin(), consumed.end(), name) != consumed.end()) {
            continue;
        }
        bool numeric = true;
        std::vector<double> values(n);
        for (std::size_t k = 0; k < n && numeric; ++k) {
            numeric = try_parse_double(columns[c][order[k]], values[k]);
        }
        if (numeric) {
            atoms.set_array(name, values, 1);
        } else {
            std::vector<std::string> text(n);
            for (std::size_t k = 0; k < n; ++k) {
                text[k] = std::string(columns[c][order[k]]);
            }
            atoms.set_string_array(name, text);
        }
    }

    Value::Map info;
    info.emplace_back("timestep", Value(timestep));
    atoms.set_info(Value(std::move(info)));
    return atoms;
}


}  // namespace

Atoms read_lammps_dump_frame(std::string_view frame, [[maybe_unused]] std::string_view header,
                             const LammpsDumpReadOptions& options, std::uint64_t first_line) {
    // A BOM at the start of the file is not text (the scanner skips it).
    if (first_line == 1) {
        frame = strip_bom(frame);
    }
    if (frame.empty()) {
        throw FormatError("LAMMPS dump: the frame is empty");
    }
    const util::LineIndex lines(frame, util::LineRule::scan);
    const auto base = static_cast<std::size_t>(first_line);
    std::optional<std::vector<std::string_view>> first;
    if (lines.size() > 0) {
        first = item_tokens(lines[0]);
    }
    // A frame opens at TIMESTEP, or at a TIME or UNITS block that comes before it.
    if (!first || first->empty() ||
        ((*first)[0] != "TIMESTEP" && (*first)[0] != "TIME" && (*first)[0] != "UNITS")) {
        line_error(base, "the frame does not start with ITEM: TIMESTEP, TIME or UNITS");
    }
    // The frame's own faults are reported first; a second ITEM: TIMESTEP in the span
    // is an error after that, since it is not a frame of this span.
    Atoms atoms = parse_frame(lines, base, options);
    bool seen_timestep = false;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const auto item = item_tokens(lines[i]);
        if (item && !item->empty() && (*item)[0] == "TIMESTEP") {
            if (seen_timestep) {
                line_error(base + i, "the span holds more than one frame: a second ITEM: TIMESTEP");
            }
            seen_timestep = true;
        }
    }
    return atoms;
}

namespace detail {

Atoms read_lammps_dump_ref(std::string_view text, const scan::FrameRef& ref,
                           const LammpsDumpReadOptions& options) {
    return read_lammps_dump_frame(span_text(text, ref.span), {}, options, ref.first_line);
}

Atoms read_lammps_dump_at(std::string_view text, const LammpsDumpReadOptions& options,
                          std::int64_t index) {
    const Framing framed = scan_frames(text, "lammps-dump", "LAMMPS dump: ");
    const std::size_t k = resolve_index(framed.refs.size(), index);
    Atoms atoms = read_lammps_dump_ref(text, framed.refs[k], options);
    if (framed.dropped_tail && k + 1 == framed.refs.size()) {
        mark_truncated(atoms);
    }
    return atoms;
}

}  // namespace detail

std::vector<Atoms> read_lammps_dump(std::string_view text, const LammpsDumpReadOptions& options) {
    const detail::Framing framed = detail::scan_frames(text, "lammps-dump", "LAMMPS dump: ");
    std::vector<Atoms> frames;
    frames.reserve(framed.refs.size());
    for (const scan::FrameRef& ref : framed.refs) {
        frames.push_back(detail::read_lammps_dump_ref(text, ref, options));
    }
    // A truncated last frame is dropped; the last complete one is marked.
    if (framed.dropped_tail && !frames.empty()) {
        mark_truncated(frames.back());
    }
    return frames;
}

}  // namespace fastatoms::io
