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

/// True when no line from `i` on has any token.
bool blank_from(const util::LineIndex& lines, std::size_t i) {
    for (; i < lines.size(); ++i) {
        if (!fields(lines[i]).empty()) {
            return false;
        }
    }
    return true;
}

/// Parse "ITEM: BOX BOUNDS ..." (line index `i`) and the three lines after it.
/// On return `i` is the last of those lines. Nullopt when the input ends first.
/// `first_line` is the file line of index 0.
std::optional<FrameBox> read_box(const util::LineIndex& lines, std::size_t& i,
                                 std::size_t first_line) {
    const auto header = fields(lines[i]);
    std::vector<std::string_view> tail(header.begin() + std::min<std::size_t>(3, header.size()),
                                       header.end());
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
    for (std::size_t r = 0; r < 3; ++r) {
        // Blank lines do not count as rows; running out of input is EOF.
        while (i + 1 < lines.size() && fields(lines[i + 1]).empty()) {
            ++i;
        }
        if (i + 1 >= lines.size()) {
            return std::nullopt;
        }
        ++i;
        rows.push_back(fields(lines[i]));
        row_lines.push_back(first_line + i);
    }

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

/// The end of the frame whose ITEM: TIMESTEP line is `start`: the first line
/// after it, which is the next ITEM: TIMESTEP line or the line count. It walks
/// the blocks as the frame parser reads them (blank lines, the rows a block
/// takes, the three BOX BOUNDS rows), so the frame holds exactly the lines the
/// parser reads. A line where the parser would throw, or a cut at the end of the
/// input, runs the span to the end of the input, so every check the parser makes
/// on the remaining lines sees what it would see on the whole text.
std::size_t frame_span(const util::LineIndex& lines, std::size_t start) {
    const std::size_t size = lines.size();
    bool have_natoms = false;
    bool have_box_block = false;
    bool have_atoms = false;
    std::int64_t natoms = -1;

    // The TIMESTEP value: the first non-blank line after the header.
    std::size_t i = start + 1;
    while (i < size && fields(lines[i]).empty()) {
        ++i;
    }
    if (i >= size) {
        return size;
    }
    ++i;

    while (i < size) {
        const auto f = fields(lines[i]);
        if (f.empty() || f[0] != "ITEM:") {
            ++i;  // blank, or stray text between blocks
            continue;
        }
        const std::string_view item = f.size() > 1 ? f[1] : std::string_view{};
        if (item == "TIMESTEP") {
            return i;  // the next frame
        }
        if (item == "NUMBER" && f.size() > 2 && f[2] == "OF") {
            if (have_natoms) {
                return size;
            }
            have_natoms = true;
            ++i;
            while (i < size && fields(lines[i]).empty()) {
                ++i;
            }
            if (i >= size) {
                return size;
            }
            std::int64_t value = 0;
            if (!try_parse_int(fields(lines[i]).front(), value) || value < 0) {
                return size;
            }
            natoms = value;
            ++i;
        } else if (item == "BOX" && f.size() > 2 && f[2] == "BOUNDS") {
            if (have_box_block) {
                return size;
            }
            have_box_block = true;
            // The three rows after the header, blank lines skipped.
            std::size_t row = i;
            for (int r = 0; r < 3; ++r) {
                while (row + 1 < size && fields(lines[row + 1]).empty()) {
                    ++row;
                }
                if (row + 1 >= size) {
                    return size;
                }
                ++row;
            }
            i = row + 1;
        } else if (item == "ATOMS") {
            if (natoms < 0 || have_atoms) {
                return size;
            }
            const std::size_t names = f.size() > 2 ? f.size() - 2 : 0;
            if (static_cast<std::uint64_t>(natoms) > size - (i + 1)) {
                return size;
            }
            const auto want = static_cast<std::size_t>(natoms);
            ++i;
            std::size_t read = 0;
            while (read < want) {
                if (i >= size) {
                    return size;
                }
                const auto row = fields(lines[i]);
                ++i;
                if (row.empty()) {
                    continue;
                }
                if (row.size() != names) {
                    // A short row at the end of the input is a cut, and any other
                    // bad row an error: the parser decides, on the rest of the input.
                    return size;
                }
                ++read;
            }
            have_atoms = true;
        } else {
            ++i;  // an unknown ITEM block, or TIME and UNITS
        }
    }
    return size;
}

/// Parse one frame from `frame`, whose first line (the ITEM: TIMESTEP line) is
/// file line `first_line`. `ends_input` says the frame runs to the end of the
/// input: a frame that ends there without its ITEM: ATOMS block is cut short,
/// not missing a block. Its lines are indexed as the whole text's are, so the
/// counts of remaining lines agree with the whole-text reader.
///
/// Nullopt when the input ends inside the frame before its ITEM: ATOMS block
/// is complete: a truncated frame, which the caller drops. `cut_line` then names
/// the last ITEM: line reached.
std::optional<Atoms> parse_frame(std::string_view frame, std::size_t first_line, bool ends_input,
                                 const LammpsDumpReadOptions& options, std::size_t& cut_line) {
    const util::LineIndex lines = ends_input ? lammps_lines(frame) : util::LineIndex(frame);
    std::size_t i = 0;
    const std::size_t start_line = first_line;
    std::int64_t timestep = 0;
    std::int64_t natoms = -1;
    std::optional<FrameBox> box;
    std::vector<std::string> names;
    std::vector<std::vector<std::string_view>> columns;
    std::vector<std::size_t> row_lines;  // 1-based line of each atom row
    bool have_atoms = false;
    bool have_natoms = false;
    bool have_box_block = false;
    bool started = false;
    std::size_t item_line = start_line;  // the last ITEM: line, for error messages

    // The input ends inside this frame: report the last block it reached.
    const auto cut = [&]() -> std::optional<Atoms> {
        cut_line = item_line;
        return std::nullopt;
    };

    // Skip blank lines; false at the end of input.
    const auto skip_blank = [&]() {
        while (i < lines.size() && fields(lines[i]).empty()) {
            ++i;
        }
        return i < lines.size();
    };

    while (i < lines.size()) {
        const std::size_t lineno = first_line + i;
        const auto f = fields(lines[i]);
        if (f.empty()) {
            ++i;
            continue;
        }
        if (f[0] != "ITEM:") {
            ++i;  // stray text between blocks
            continue;
        }
        const std::string_view item = f.size() > 1 ? f[1] : std::string_view{};
        item_line = lineno;
        if (item == "TIMESTEP") {
            if (started) {
                break;  // next frame
            }
            started = true;
            ++i;
            if (!skip_blank()) {
                return cut();
            }
            timestep = parse_int(fields(lines[i]).front(), first_line + i);
            ++i;
        } else if (item == "NUMBER" && f.size() > 2 && f[2] == "OF") {
            if (have_natoms) {
                line_error(lineno, "repeated ITEM: NUMBER OF ATOMS in one frame");
            }
            have_natoms = true;
            ++i;
            if (!skip_blank()) {
                return cut();
            }
            natoms = parse_int(fields(lines[i]).front(), first_line + i);
            if (natoms < 0) {
                line_error(first_line + i, "NUMBER OF ATOMS is negative");
            }
            ++i;
        } else if (item == "BOX" && f.size() > 2 && f[2] == "BOUNDS") {
            if (have_box_block) {
                line_error(lineno, "repeated ITEM: BOX BOUNDS in one frame");
            }
            have_box_block = true;
            auto parsed = read_box(lines, i, first_line);
            if (!parsed) {
                return cut();
            }
            box = *parsed;
            ++i;
        } else if (item == "ATOMS") {
            if (natoms < 0) {
                line_error(lineno, "ITEM: ATOMS before NUMBER OF ATOMS");
            }
            if (have_atoms) {
                line_error(lineno, "repeated ITEM: ATOMS block in one frame");
            }
            names.clear();
            for (std::size_t k = 2; k < f.size(); ++k) {
                names.emplace_back(f[k]);
            }
            // Every row takes a line, so a count above the lines left cannot
            // be finished: the input ends inside this frame. Checked as 64-bit
            // before any narrowing to size_t.
            if (static_cast<std::uint64_t>(natoms) > lines.size() - (i + 1)) {
                return cut();
            }
            const auto want = static_cast<std::size_t>(natoms);
            // Rows are appended only once validated, so memory follows the
            // input actually read, never the header's shape alone.
            columns.assign(names.size(), std::vector<std::string_view>{});
            row_lines.clear();
            ++i;
            std::size_t read = 0;
            while (read < want) {
                if (i >= lines.size()) {
                    return cut();
                }
                const auto row = fields(lines[i]);
                const std::size_t row_line = first_line + i;
                ++i;
                if (row.empty()) {
                    continue;
                }
                if (row.size() != names.size()) {
                    // A short last line is a row cut off by EOF; anything else is malformed.
                    // Only a frame that ends the input can see that EOF.
                    if (row.size() < names.size() && ends_input && blank_from(lines, i)) {
                        return cut();
                    }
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
            ++i;  // unknown ITEM block
        }
    }

    if (!have_atoms) {
        if (ends_input) {
            return cut();
        }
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

    // Atoms sorted by id when there is an id column; file order otherwise.
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const int id_col = column_index("id");
    if (id_col >= 0) {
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

/// Whether a line is an "ITEM: TIMESTEP" line, as parse_frame reads it. The
/// quick test on the word spares the token split on most lines.
bool is_timestep_line(std::string_view line) {
    if (line.find("TIMESTEP") == std::string_view::npos) {
        return false;
    }
    const auto f = fields(line);
    return f.size() >= 2 && f[0] == "ITEM:" && f[1] == "TIMESTEP";
}

Atoms read_lammps_dump_frame(std::string_view frame, [[maybe_unused]] std::string_view header,
                             const LammpsDumpReadOptions& options, std::uint64_t first_line) {
    // As read_lammps_dump: a BOM at the start of the file is not part of the first line.
    if (first_line == 1) {
        frame = strip_bom(frame);
    }
    if (frame.empty()) {
        throw FormatError("LAMMPS dump: the frame is empty");
    }
    // The span is one frame: it starts at its TIMESTEP line and holds no other.
    const util::LineIndex lines = lammps_lines(frame);
    const auto base = static_cast<std::size_t>(first_line);
    if (lines.empty() || !is_timestep_line(lines[0])) {
        line_error(base, "the frame does not start with ITEM: TIMESTEP");
    }
    // The frame is the whole input here: its end is the end of the input. The
    // parse runs first, so a frame that is malformed reports its own fault; a
    // second TIMESTEP can only be seen once the frame parses (parse_frame stops
    // at it, and the spans of a legacy reader run past it).
    std::size_t cut_line = 0;
    auto atoms = parse_frame(frame, base, true, options, cut_line);
    if (!atoms) {
        line_error(cut_line, "truncated frame: the input ends before its atom rows are complete");
    }
    for (std::size_t i = 1; i < lines.size(); ++i) {
        if (is_timestep_line(lines[i])) {
            line_error(base + i, "the span holds more than one frame: a second ITEM: TIMESTEP");
        }
    }
    return std::move(*atoms);
}

std::vector<Atoms> read_lammps_dump(std::string_view text, const LammpsDumpReadOptions& options) {
    text = strip_bom(text);
    const util::LineIndex lines = lammps_lines(text);
    std::vector<Atoms> frames;
    bool saw_timestep = false;
    std::optional<std::size_t> cut_line;  // 1-based line where a frame was cut short
    std::size_t i = 0;
    while (i < lines.size()) {
        const auto f = fields(lines[i]);
        if (f.size() >= 2 && f[0] == "ITEM:" && f[1] == "TIMESTEP") {
            saw_timestep = true;
            const std::size_t end = frame_span(lines, i);
            const bool ends_input = end == lines.size();
            const std::size_t begin = lines.begin(i);
            const std::string_view frame = text.substr(begin, lines.next(end - 1) - begin);
            std::size_t where = i + 1;
            auto parsed = parse_frame(frame, i + 1, ends_input, options, where);
            if (!parsed) {
                cut_line = where;  // the input ends inside this frame
                break;
            }
            frames.push_back(std::move(*parsed));
            i = end;
        } else {
            ++i;
        }
    }
    if (!saw_timestep) {
        throw FormatError("LAMMPS dump: no 'ITEM: TIMESTEP' block found");
    }
    if (cut_line) {
        if (frames.empty()) {
            line_error(*cut_line, "truncated frame: the input ends before its atom rows are complete");
        }
        // A truncated last frame is dropped; the last complete one is marked.
        Value::Map info = frames.back().info().as_map();
        info.emplace_back("truncated", Value(true));
        frames.back().set_info(Value(std::move(info)));
    }
    return frames;
}

}  // namespace fastatoms::io
