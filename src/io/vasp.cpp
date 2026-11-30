// SPDX-License-Identifier: MIT
#include "fastatoms/io/vasp.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/elements.hpp"
#include "fastatoms/core/value.hpp"
#include "fastatoms/core/vec3.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/util/line_index.hpp"
#include "framing.hpp"

namespace fastatoms::io {
namespace {

using Lines = util::LineIndex;
using Tokens = std::vector<std::string_view>;

bool is_blank_char(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f';
}

/// The text without a leading UTF-8 byte-order mark. The readers index its
/// lines, so the offsets they keep are into this text.
std::string_view without_bom(std::string_view text) {
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);
    }
    return text;
}

Tokens tokens(std::string_view line) {
    Tokens out;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && is_blank_char(line[i])) {
            ++i;
        }
        const std::size_t start = i;
        while (i < line.size() && !is_blank_char(line[i])) {
            ++i;
        }
        if (i > start) {
            out.push_back(line.substr(start, i - start));
        }
    }
    return out;
}

/// The first non-blank character of a line, or '\0' for a blank line.
char first_char(std::string_view line) noexcept {
    for (const char c : line) {
        if (!is_blank_char(c)) {
            return c;
        }
    }
    return '\0';
}

bool is_blank(std::string_view line) noexcept { return first_char(line) == '\0'; }

/// The XDATCAR reader's separators: spaces and tabs only (the spec's S5), so \v and
/// \f stay in a field and make it not a number.
Tokens strict_tokens(std::string_view line) {
    Tokens out;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) {
            ++i;
        }
        const std::size_t start = i;
        while (i < line.size() && line[i] != ' ' && line[i] != '\t') {
            ++i;
        }
        if (i > start) {
            out.push_back(line.substr(start, i - start));
        }
    }
    return out;
}

/// A blank line of the XDATCAR reader: spaces and tabs only.
bool is_blank_strict(std::string_view line) noexcept {
    return line.find_first_not_of(" \t") == std::string_view::npos;
}

/// The number of line ends in `text`: LF, CRLF and a lone CR each end one line (the
/// scanner's line rule). Used to turn a header's span into its first file line.
std::size_t count_terminators(std::string_view text) noexcept {
    std::size_t n = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\n' || (text[i] == '\r' && (i + 1 == text.size() || text[i + 1] != '\n'))) {
            ++n;
        }
    }
    return n;
}

[[noreturn]] void fail(std::size_t index, const std::string& what) {
    throw FormatError("vasp: line " + std::to_string(index + 1) + ": " + what);
}

std::string_view line_at(const Lines& lines, std::size_t index, const char* what) {
    if (index >= lines.size()) {
        throw FormatError("vasp: unexpected end of file, expected " + std::string(what) +
                          " at line " + std::to_string(index + 1));
    }
    return lines[index];
}

/// line_at with the file base: `base` is the 0-based file index of lines[0].
std::string_view line_at_base(std::size_t base, const Lines& lines, std::size_t index,
                              const char* what) {
    if (index >= lines.size()) {
        throw FormatError("vasp: unexpected end of file, expected " + std::string(what) +
                          " at line " + std::to_string(base + index + 1));
    }
    return lines[index];
}

std::size_t skip_blank(const Lines& lines, std::size_t i) noexcept {
    while (i < lines.size() && is_blank(lines[i])) {
        ++i;
    }
    return i;
}

/// Drops an optional leading '+' so from_chars (which rejects it) can parse.
/// A second sign after the '+' is rejected.
std::optional<std::string_view> strip_plus(std::string_view s) {
    if (!s.empty() && s.front() == '+') {
        s.remove_prefix(1);
        if (!s.empty() && (s.front() == '+' || s.front() == '-')) {
            return std::nullopt;
        }
    }
    return s;
}

/// A finite real number. Fortran exponents (`1.0D-03`) are accepted. A number
/// too small for a double (`1e-400`) reads as zero; too large (`1e400`), nan
/// and inf are rejected.
std::optional<double> parse_double(std::string_view token) {
    std::string text(token);
    for (char& c : text) {
        if (c == 'd' || c == 'D') {
            c = 'e';
        }
    }
    const auto body = strip_plus(text);
    if (!body || body->empty()) {
        return std::nullopt;
    }
    double value = 0.0;
    const char* end = body->data() + body->size();
    const auto [ptr, ec] = std::from_chars(body->data(), end, value);
    if (ptr != end) {
        return std::nullopt;
    }
    if (ec == std::errc::result_out_of_range) {
        // The exponent decides: a negative one is underflow, anything else overflow.
        const std::size_t e = body->find_first_of("eE");
        if (e == std::string_view::npos || e + 1 >= body->size() || (*body)[e + 1] != '-') {
            return std::nullopt;
        }
        return 0.0;
    }
    if (ec != std::errc{} || !std::isfinite(value)) {
        return std::nullopt;
    }
    return value;
}

/// A whole-token integer, with an optional sign.
std::optional<std::int64_t> parse_integer(std::string_view token) {
    const auto body = strip_plus(token);
    if (!body || body->empty()) {
        return std::nullopt;
    }
    std::int64_t value = 0;
    const char* end = body->data() + body->size();
    const auto [ptr, ec] = std::from_chars(body->data(), end, value);
    if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}

/// Parsed structure header: everything before the coordinates.
struct Header {
    std::string comment;
    std::array<Vec3, 3> lattice{};        ///< lattice vectors, scale applied
    std::array<double, 3> factor{1, 1, 1};  ///< per-axis scale for Cartesian coordinates
    std::vector<std::string> species;     ///< one label per species block
    std::vector<int> numbers;             ///< atomic number per species block
    std::vector<std::size_t> counts;      ///< atoms per species block
    std::size_t next{0};                  ///< first line after the counts line

    [[nodiscard]] std::size_t size() const noexcept {
        std::size_t n = 0;
        for (const std::size_t c : counts) {
            n += c;
        }
        return n;
    }
};

/// Parses a header starting at `first` (the comment line). Handles VASP 4 and
/// VASP 5 layouts, scale lines and atom counts. `check_counts` tests each count
/// against the coordinate lines left in `lines`; the frame reader turns it off,
/// since the framing has checked the counts against the whole file.
Header parse_header(const Lines& lines, std::size_t first, const PoscarReadOptions& options,
                    bool check_counts = true, bool strict = false, std::size_t base = 0) {
    Header h;
    // Messages name file lines: index i of `lines` is file line base + i + 1.
    const auto fail_at = [base](std::size_t index, const std::string& what) {
        fail(base + index, what);
    };
    // POSCAR splits on every blank character; the XDATCAR reader (strict) on spaces and
    // tabs. A `#` or `!` comment ends the code tokens of a line.
    const auto words = [strict](std::string_view line) {
        return strict ? strict_tokens(line) : tokens(line);
    };
    const auto code = [&words](std::string_view line) {
        const std::size_t cut = line.find_first_of("#!");
        return words(cut == std::string_view::npos ? line : line.substr(0, cut));
    };
    h.comment = std::string(line_at_base(base, lines, first, "comment line"));

    const std::size_t scale_index = first + 1;
    const Tokens scale_tokens = code(line_at_base(base, lines, scale_index, "scale line"));
    std::vector<double> scale;
    for (std::size_t k = 0; k < scale_tokens.size() && k < 3; ++k) {
        const auto value = parse_double(scale_tokens[k]);
        if (!value) {
            break;
        }
        scale.push_back(*value);
    }
    if (scale.size() != 1 && scale.size() != 3) {
        fail_at(scale_index, "the scale line needs one or three numbers");
    }

    std::array<Vec3, 3> lattice{};
    for (std::size_t r = 0; r < 3; ++r) {
        const std::size_t index = first + 2 + r;
        const Tokens t = words(line_at_base(base, lines, index, "lattice vector"));
        if (t.size() < 3) {
            fail_at(index, "a lattice vector needs three numbers");
        }
        std::array<double, 3> v{};
        for (std::size_t k = 0; k < 3; ++k) {
            const auto value = parse_double(t[k]);
            if (!value) {
                fail_at(index, "bad lattice number '" + std::string(t[k]) + "'");
            }
            v[k] = *value;
        }
        lattice[r] = Vec3(v[0], v[1], v[2]);
    }

    // Scale semantics follow ASE (read_vasp): a single positive value scales
    // everything; a negative value is a target volume; three values are
    // per-axis factors applied to the components of the lattice vectors (and
    // of Cartesian coordinates) along x, y and z.
    if (scale.size() == 1) {
        const double s = scale[0];
        if (s < 0.0) {
            const double det = Mat3::from_rows(lattice[0], lattice[1], lattice[2]).determinant();
            if (det == 0.0) {
                fail_at(scale_index, "a negative scale (target volume) needs a non-singular cell");
            }
            const double f = std::cbrt(-s / std::abs(det));
            h.factor = {f, f, f};
        } else {
            if (s == 0.0) {
                fail_at(scale_index, "the scale factor must be nonzero");
            }
            h.factor = {s, s, s};
        }
    } else {
        for (std::size_t k = 0; k < 3; ++k) {
            if (!(scale[k] > 0.0)) {
                fail_at(scale_index, "per-axis scale factors must be positive");
            }
            h.factor[k] = scale[k];
        }
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t k = 0; k < 3; ++k) {
            lattice[r][k] *= h.factor[k];
        }
    }
    h.lattice = lattice;

    // Line 6 is either the VASP 5 species line or the VASP 4 counts line.
    std::size_t counts_at = first + 5;
    const Tokens line5 = code(line_at_base(base, lines, counts_at, "species or counts line"));
    Tokens labels;
    if (line5.empty()) {
        // XDATCAR (strict): a blank species line is no species line. The canonical text drops
        // it, so the counts follow at line 6 and the species come from the comment line.
        if (!strict) {
            fail_at(counts_at, "blank line where the species or counts line is expected");
        }
        counts_at = first + 6;
    } else if (!parse_integer(line5[0])) {
        labels = line5;
        counts_at = first + 6;
    }
    const Tokens count_tokens = code(line_at_base(base, lines, counts_at, "atom counts line"));
    h.next = counts_at + 1;
    if (count_tokens.empty()) {
        fail_at(counts_at, "no atom counts");
    }
    // Every atom needs its own coordinate line after the counts line. The
    // bound is checked per count, before the sum, so the sum cannot overflow,
    // and it keeps 3 * size() representable. Nothing is allocated from a count
    // that fails it.
    constexpr std::size_t kMaxFor3 = std::numeric_limits<std::size_t>::max() / 3;
    const std::size_t remaining = std::min(lines.size() - h.next, kMaxFor3);
    std::size_t total = 0;
    for (const std::string_view t : count_tokens) {
        const auto c = parse_integer(t);
        if (!c || *c < 0) {
            fail_at(counts_at, "bad atom count '" + std::string(t) + "'");
        }
        const auto count = static_cast<std::uint64_t>(*c);
        if (check_counts && count > remaining - total) {
            fail_at(counts_at, "atom count '" + std::string(t) + "' needs more coordinate lines than the " +
                                std::to_string(remaining) + " left in the file");
        }
        total += static_cast<std::size_t>(count);
        h.counts.push_back(static_cast<std::size_t>(count));
    }

    auto resolve = [&](const std::vector<std::string>& names, std::size_t index) {
        for (const std::string& name : names) {
            const int z = try_number_from_label(name);
            if (z < 0) {
                fail_at(index, "cannot tell the element of species '" + name + "'");
            }
            h.numbers.push_back(z);
        }
        h.species = names;
    };

    if (!labels.empty()) {
        if (labels.size() != count_tokens.size()) {
            fail_at(first + 5, "the species line names " + std::to_string(labels.size()) +
                                " species but the counts line has " +
                                std::to_string(count_tokens.size()));
        }
        std::vector<std::string> names;
        for (const std::string_view l : labels) {
            names.emplace_back(l);
        }
        resolve(names, first + 5);
    } else {
        // VASP 4: no species line. Use the option, else comment-line tokens
        // that all resolve as labels.
        std::vector<std::string> names = options.species;
        if (names.empty()) {
            const Tokens comment_tokens = words(lines[first]);
            const bool all_labels =
                !comment_tokens.empty() &&
                std::all_of(comment_tokens.begin(), comment_tokens.end(),
                            [](std::string_view t) { return try_number_from_label(t) >= 0; });
            if (!all_labels) {
                fail_at(first, "VASP 4 file without a species line: pass the species option "
                            "or name the species in the comment line");
            }
            for (const std::string_view t : comment_tokens) {
                names.emplace_back(t);
            }
        }
        if (names.size() != count_tokens.size()) {
            fail_at(counts_at, std::to_string(names.size()) + " species given but the counts line has " +
                                std::to_string(count_tokens.size()) + " entries");
        }
        resolve(names, counts_at);
    }

    if (h.size() == 0) {
        fail_at(counts_at, "the structure has no atoms");
    }
    return h;
}

/// Fractional -> Cartesian with the header's lattice rows.
Vec3 to_cartesian(const Header& h, const Vec3& frac) {
    Vec3 r = h.lattice[0] * frac.x;
    r += h.lattice[1] * frac.y;
    r += h.lattice[2] * frac.z;
    return r;
}

/// One coordinate line: three numbers, then T/F flags if selective dynamics
/// is on. Trailing tokens (e.g. a `! Fe1` site label) are ignored.
void parse_position(std::string_view line, std::size_t index, bool selective, double* xyz,
                    std::int64_t* flags, bool strict = false) {
    const Tokens t = strict ? strict_tokens(line) : tokens(line);
    if (t.size() < 3) {
        fail(index, "a position needs three coordinates");
    }
    for (std::size_t k = 0; k < 3; ++k) {
        const auto value = parse_double(t[k]);
        if (!value) {
            fail(index, "bad coordinate '" + std::string(t[k]) + "'");
        }
        xyz[k] = *value;
    }
    if (!selective) {
        return;
    }
    if (t.size() < 6) {
        fail(index, "selective dynamics is on but the position has no T/F flags");
    }
    for (std::size_t k = 0; k < 3; ++k) {
        const char c = t[3 + k].size() == 1 ? t[3 + k][0] : '\0';
        if (c == 'T' || c == 't') {
            flags[k] = 1;
        } else if (c == 'F' || c == 'f') {
            flags[k] = 0;
        } else {
            fail(index, "bad selective-dynamics flag '" + std::string(t[3 + k]) + "'");
        }
    }
}

/// Three numbers from a line, or false. Never throws, for the optional block.
bool try_vec3(std::string_view line, double* out, bool strict = false) {
    const Tokens t = strict ? strict_tokens(line) : tokens(line);
    if (t.size() < 3) {
        return false;
    }
    for (std::size_t k = 0; k < 3; ++k) {
        const auto value = parse_double(t[k]);
        if (!value) {
            return false;
        }
        out[k] = *value;
    }
    return true;
}

/// Optional velocity block after the coordinates. Returns 3N values in
/// Cartesian units, or empty when there is none. A predictor-corrector block
/// (or anything else that does not start with numbers or a mode line) is
/// skipped silently, and so is a block that is malformed or short: the read
/// still succeeds, without velocities.
std::vector<double> read_velocities(const Lines& lines, std::size_t i, const Header& h,
                                    std::size_t n) {
    i = skip_blank(lines, i);
    // Lattice-velocity block from VASP MD runs: skip it up to the next blank line.
    if (i < lines.size() && (first_char(lines[i]) == 'l' || first_char(lines[i]) == 'L')) {
        while (i < lines.size() && !is_blank(lines[i])) {
            ++i;
        }
        i = skip_blank(lines, i);
    }
    if (i >= lines.size()) {
        return {};
    }

    bool direct = false;
    if (!parse_double(tokens(lines[i]).front())) {
        // A mode line: c/C/k/K is Cartesian, d/D is Direct, anything else is not ours.
        switch (first_char(lines[i])) {
            case 'c':
            case 'C':
            case 'k':
            case 'K':
                break;
            case 'd':
            case 'D':
                direct = true;
                break;
            default:
                return {};
        }
        ++i;
    }

    std::vector<double> v(3 * n);
    for (std::size_t a = 0; a < n; ++a) {
        if (i >= lines.size() || !try_vec3(lines[i], v.data() + 3 * a)) {
            return {};
        }
        ++i;
    }
    if (direct) {
        for (std::size_t a = 0; a < n; ++a) {
            const Vec3 cart = to_cartesian(h, Vec3::load(v.data() + 3 * a));
            cart.store(v.data() + 3 * a);
        }
    }
    return v;
}

/// Builds the Atoms for one frame. Species blocks expand to per-atom labels,
/// atomic numbers and (optionally) selective-dynamics flags.
Atoms make_atoms(const Header& h, const std::vector<double>& coords, bool cartesian,
                 const std::vector<std::int64_t>& flags) {
    std::vector<int> numbers;
    std::vector<std::string> labels;
    numbers.reserve(h.size());
    labels.reserve(h.size());
    for (std::size_t s = 0; s < h.species.size(); ++s) {
        for (std::size_t c = 0; c < h.counts[s]; ++c) {
            numbers.push_back(h.numbers[s]);
            labels.push_back(h.species[s]);
        }
    }

    const std::size_t n = numbers.size();
    std::vector<double> positions(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3 x = Vec3::load(coords.data() + 3 * i);
        const Vec3 r = cartesian ? Vec3(x.x * h.factor[0], x.y * h.factor[1], x.z * h.factor[2])
                                 : to_cartesian(h, x);
        r.store(positions.data() + 3 * i);
    }

    const Mat3 lattice = Mat3::from_rows(h.lattice[0], h.lattice[1], h.lattice[2]);
    Atoms atoms(std::move(numbers), std::move(positions), Cell(lattice, {true, true, true}));
    atoms.set_pbc(true);
    atoms.set_string_array("labels", labels);
    if (!flags.empty()) {
        atoms.set_int_array("selective_dynamics", flags, 3);
    }
    atoms.info()[std::string("comment")] = Value(h.comment);
    return atoms;
}

/// Shortest decimal that reads back to the same double.
void append_double(std::string& out, double value) {
    char buf[64];
    const auto [end, ec] = std::to_chars(buf, buf + sizeof buf, value);
    if (ec == std::errc{}) {
        out.append(buf, end);
    }
}

void append_vec(std::string& out, const double* p) {
    for (std::size_t k = 0; k < 3; ++k) {
        out += ' ';
        append_double(out, p[k]);
    }
}

/// The coordinate mode of an XDATCAR configuration line (the spec's S4): the line,
/// after any spaces and tabs, starts `Direct configuration=` or `Cartesian
/// configuration=`, spelled as VASP writes them. What follows the '=' is not read.
/// Returns true for Cartesian, false for Direct, nullopt for any other line.
std::optional<bool> configuration_mode(std::string_view line) {
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
        line.remove_prefix(1);
    }
    if (line.starts_with("Direct configuration=")) {
        return false;
    }
    if (line.starts_with("Cartesian configuration=")) {
        return true;
    }
    return std::nullopt;
}

/// Atoms grouped for writing: each group is one species line entry.
struct Group {
    std::string name;
    std::vector<std::size_t> atoms;
};

/// The species line entries of `atoms`. A label is written only if it
/// resolves to the atom's own element and would survive the species line as
/// one token; otherwise the symbol is. With `sort`, atoms are grouped by name
/// in first-appearance order; otherwise only consecutive runs are grouped.
std::vector<Group> species_groups(const Atoms& atoms, bool write_labels, bool sort) {
    const std::size_t n = atoms.size();
    std::vector<std::string> names = atoms.symbols();
    if (write_labels) {
        const std::vector<std::string> labels = atoms.labels();
        const std::vector<int> numbers = atoms.numbers();
        for (std::size_t i = 0; i < n; ++i) {
            const std::string& label = labels[i];
            const bool one_token = !label.empty() && tokens(label).size() == 1 &&
                                   label.find_first_of("#!") == std::string::npos;
            if (one_token && try_number_from_label(label) == numbers[i]) {
                names[i] = label;
            }
        }
    }
    std::vector<Group> groups;
    if (sort) {
        std::map<std::string, std::size_t> index;
        for (std::size_t i = 0; i < n; ++i) {
            const auto [it, inserted] = index.try_emplace(names[i], groups.size());
            if (inserted) {
                groups.push_back({names[i], {}});
            }
            groups[it->second].atoms.push_back(i);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            if (groups.empty() || groups.back().name != names[i]) {
                groups.push_back({names[i], {}});
            }
            groups.back().atoms.push_back(i);
        }
    }
    return groups;
}

/// The cell rows, the species line (when `vasp5`) and the counts, each line
/// ending in a newline: the part of a POSCAR or XDATCAR header after the
/// comment.
void append_lattice_and_species(std::string& out, const Atoms& atoms, const std::vector<Group>& groups,
                                bool vasp5) {
    out += "1.0\n";
    for (std::size_t r = 0; r < 3; ++r) {
        const Vec3 v = atoms.cell().vector(r);
        const double row[3] = {v.x, v.y, v.z};
        append_vec(out, row);
        out += '\n';
    }
    if (vasp5) {
        for (std::size_t g = 0; g < groups.size(); ++g) {
            out += (g == 0 ? "" : " ") + groups[g].name;
        }
        out += '\n';
    }
    for (std::size_t g = 0; g < groups.size(); ++g) {
        out += (g == 0 ? "" : " ") + std::to_string(groups[g].atoms.size());
    }
    out += '\n';
}

/// A comment for one header line: no line breaks.
std::string one_line(std::string text) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    std::replace(text.begin(), text.end(), '\r', ' ');
    return text;
}

}  // namespace

Atoms read_poscar(std::string_view text, const PoscarReadOptions& options) {
    const Lines lines(without_bom(text));
    const Header h = parse_header(lines, 0, options);
    const std::size_t n = h.size();

    std::size_t i = h.next;
    bool selective = false;
    const char first = first_char(line_at(lines, i, "coordinate mode line"));
    if (first == 's' || first == 'S') {
        selective = true;
        ++i;
    }

    const std::string_view mode_line = line_at(lines, i, "coordinate mode line");
    const char mode = first_char(mode_line);
    if (mode == '\0') {
        fail(i, "empty coordinate mode line");
    }
    const bool cartesian = mode == 'c' || mode == 'C' || mode == 'k' || mode == 'K';
    ++i;

    std::vector<double> coords(3 * n);
    std::vector<std::int64_t> flags(selective ? 3 * n : 0);
    for (std::size_t a = 0; a < n; ++a) {
        if (i >= lines.size()) {
            fail(lines.size() - 1, "expected " + std::to_string(n) + " position lines, found " +
                                       std::to_string(a));
        }
        parse_position(lines[i], i, selective, coords.data() + 3 * a,
                       selective ? flags.data() + 3 * a : nullptr);
        ++i;
    }

    Atoms atoms = make_atoms(h, coords, cartesian, flags);
    const std::vector<double> velocities = read_velocities(lines, i, h, n);
    if (!velocities.empty()) {
        atoms.set_velocities(velocities);
    }
    return atoms;
}

std::string write_poscar(const Atoms& atoms, const PoscarWriteOptions& options) {
    const std::size_t n = atoms.size();
    const std::vector<Group> groups = species_groups(atoms, options.write_labels, options.sort);
    std::vector<std::size_t> order;
    order.reserve(n);
    for (const Group& g : groups) {
        order.insert(order.end(), g.atoms.begin(), g.atoms.end());
    }

    const bool selective = atoms.has_int_array("selective_dynamics");
    if (selective && atoms.int_array("selective_dynamics").ncols != 3) {
        throw FormatError("vasp: the selective_dynamics array must have 3 columns");
    }
    if (options.direct && !atoms.cell().is_invertible()) {
        throw FormatError("vasp: Direct coordinates need an invertible cell; use direct=false");
    }

    // A VASP 4 file has no species line, so the species ride on the comment
    // line: the element symbols, one per count. Plain symbols, since VASP 4
    // era tools know nothing of labels. The reader takes every comment token
    // as a species, so a VASP 4 comment cannot carry anything else.
    std::string species_line;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        species_line += (g == 0 ? "" : " ") + atoms.symbol(groups[g].atoms.front());
    }
    std::string comment = options.comment;
    if (comment.empty() && !options.vasp5) {
        comment = species_line;
    }
    if (comment.empty()) {
        const Value* c = atoms.info().find("comment");
        if (c != nullptr && c->is_string()) {
            comment = c->as_string();
        }
    }
    if (comment.empty()) {
        comment = atoms.formula();
    }
    comment = one_line(std::move(comment));
    if (!options.vasp5 && tokens(comment) != tokens(species_line)) {
        throw FormatError("vasp: with vasp5=false the comment line is the species line, so the "
                          "comment must be \"" + species_line + "\" or empty; "
                          "use vasp5=true to write a comment of your own");
    }

    std::string out = comment + "\n";
    append_lattice_and_species(out, atoms, groups, options.vasp5);

    if (selective) {
        out += "Selective dynamics\n";
    }
    out += options.direct ? "Direct\n" : "Cartesian\n";

    const std::vector<double> frac = options.direct ? atoms.scaled_positions() : std::vector<double>{};
    const std::vector<double>& cart = atoms.positions();
    const std::vector<std::int64_t>* flags = selective ? &atoms.int_array("selective_dynamics").data : nullptr;
    for (const std::size_t i : order) {
        append_vec(out, options.direct ? frac.data() + 3 * i : cart.data() + 3 * i);
        if (flags != nullptr) {
            for (std::size_t k = 0; k < 3; ++k) {
                out += (*flags)[3 * i + k] != 0 ? " T" : " F";
            }
        }
        out += '\n';
    }

    if (atoms.has_momenta()) {
        const std::vector<double> velocities = atoms.velocities();
        out += '\n';
        for (const std::size_t i : order) {
            append_vec(out, velocities.data() + 3 * i);
            out += '\n';
        }
    }
    return out;
}

// The frame reader. `header_base` is the 0-based file index of the header's first line, used
// when the header is given (a fixed-cell frame's governing header).
static Atoms read_xdatcar_frame_from(std::string_view frame, std::string_view header,
                                     const PoscarReadOptions& options, std::uint64_t first_line,
                                     std::size_t header_base) {
    // A BOM at the start of the file is not text (the scanner skips it).
    if (first_line == 1) {
        frame = without_bom(frame);
    }
    // Messages name the file line of index i: first_line is index 0 of the frame.
    const std::size_t file_base = static_cast<std::size_t>(first_line) - 1;
    const Lines lines(frame, util::LineRule::scan);
    if (lines.size() == 0) {
        throw FormatError("vasp: XDATCAR frame is empty");
    }
    std::size_t i = 0;
    std::optional<Header> parsed;
    if (!header.empty()) {
        parsed = parse_header(Lines(header, util::LineRule::scan), 0, options, false, true,
                              header_base);
    } else {
        // The frame has its own header (a variable-cell file): skip it.
        parsed = parse_header(lines, 0, options, false, true, file_base);
        i = parsed->next;
    }
    const Header& h = *parsed;
    if (i >= lines.size()) {
        throw FormatError("vasp: XDATCAR frame has no configuration line");
    }
    const std::optional<bool> cartesian = configuration_mode(lines[i]);
    if (!cartesian) {
        fail(file_base + i, "expected a 'Direct configuration=' line");
    }
    ++i;

    const std::size_t n = h.size();
    std::vector<double> coords(3 * n);
    for (std::size_t a = 0; a < n; ++a) {
        // Blank lines are not rows (the spec's ROWS state): skip them.
        while (i < lines.size() && is_blank_strict(lines[i])) {
            ++i;
        }
        if (i >= lines.size()) {
            throw FormatError("vasp: XDATCAR frame ends before its atoms");
        }
        double* xyz = coords.data() + 3 * a;
        if (!try_vec3(lines[i], xyz, true)) {
            // Throws, naming the line.
            parse_position(lines[i], file_base + i, false, xyz, nullptr, true);
        }
        ++i;
    }
    // The span is one frame: only blank lines may follow its last row.
    for (; i < lines.size(); ++i) {
        if (!is_blank_strict(lines[i])) {
            fail(file_base + i, "the span holds more than one frame: text follows the frame's last row");
        }
    }
    return make_atoms(h, coords, *cartesian, {});
}

Atoms read_xdatcar_frame(std::string_view frame, std::string_view header,
                         const PoscarReadOptions& options, std::uint64_t first_line) {
    // A header given without its place sits right before the frame: its first line is the
    // frame's line minus the header's own line count.
    const std::size_t file_base = static_cast<std::size_t>(first_line) - 1;
    const std::size_t lines_in_header = count_terminators(header);
    const std::size_t header_base = lines_in_header <= file_base ? file_base - lines_in_header : 0;
    return read_xdatcar_frame_from(frame, header, options, first_line, header_base);
}

std::vector<Atoms> read_xdatcar(std::string_view text, const PoscarReadOptions& options) {
    const detail::Framing framed = detail::scan_frames(text, "xdatcar", "vasp: ");
    std::vector<Atoms> frames;
    frames.reserve(framed.refs.size());
    // The header of a fixed-cell frame is the governing one; the header offsets only move forward,
    // so the line of each header is found by counting the line ends since the last one.
    std::size_t counted_to = 0;
    std::size_t lines_before = 0;
    for (const scan::FrameRef& ref : framed.refs) {
        // Only a fixed-cell frame has a header before its span; a variable-cell header is the span's start.
        std::size_t header_base = 0;
        if (ref.has_header && ref.header.start < ref.span.start) {
            if (ref.header.start >= counted_to) {
                lines_before += count_terminators(text.substr(counted_to, ref.header.start - counted_to));
                counted_to = ref.header.start;
            } else {
                lines_before = count_terminators(text.substr(0, ref.header.start));
                counted_to = ref.header.start;
            }
            header_base = lines_before;
        }
        frames.push_back(detail::read_xdatcar_ref(text, ref, options, header_base));
    }
    // A cut last frame is dropped; the last complete one is marked.
    if (framed.dropped_tail && !frames.empty()) {
        frames.back().info()[std::string("truncated")] = Value(true);
    }
    return frames;
}

namespace detail {

Atoms read_xdatcar_ref(std::string_view text, const scan::FrameRef& ref,
                       const PoscarReadOptions& options, std::size_t header_base) {
    if (!ref.has_header) {
        throw FormatError("vasp: XDATCAR frame " + std::to_string(ref.number) + " has no header");
    }
    const std::string_view frame = span_text(text, ref.span);
    // A variable-cell frame has its own header at the start of its span. A fixed-cell
    // frame starts at its configuration line, and its header is the one before it.
    if (ref.header.start >= ref.span.start) {
        return read_xdatcar_frame_from(frame, {}, options, ref.first_line, 0);
    }
    return read_xdatcar_frame_from(frame, span_text(text, ref.header), options, ref.first_line,
                                   header_base);
}

Atoms read_xdatcar_at(std::string_view text, const PoscarReadOptions& options,
                      std::int64_t index) {
    const Framing framed = scan_frames(text, "xdatcar", "vasp: ");
    const std::size_t k = resolve_index(framed.refs.size(), index);
    const scan::FrameRef& ref = framed.refs[k];
    const std::size_t header_base =
        ref.has_header && ref.header.start < ref.span.start ? count_terminators(text.substr(0, ref.header.start))
                                                             : 0;
    Atoms atoms = read_xdatcar_ref(text, ref, options, header_base);
    if (framed.dropped_tail && k + 1 == framed.refs.size()) {
        atoms.info()[std::string("truncated")] = Value(true);
    }
    return atoms;
}

}  // namespace detail

std::string write_xdatcar(const std::vector<Atoms>& frames, const XdatcarWriteOptions& options) {
    if (frames.empty()) {
        throw FormatError("xdatcar: no frames to write");
    }
    const Atoms& first = frames.front();
    const std::vector<Group> groups = species_groups(first, options.write_labels, false);
    std::vector<std::string> names;
    names.reserve(groups.size());
    for (const Group& g : groups) {
        names.push_back(g.name);
    }

    // The comment heads every repeated header, and the reader takes a line
    // that reads as a configuration line for a frame header. A blank comment
    // counts as none.
    std::string comment = one_line(options.comment);
    if (tokens(comment).empty()) {
        comment.clear();
    } else if (configuration_mode(comment)) {
        throw FormatError("xdatcar: the comment would read as a configuration line, which the "
                          "reader takes for a frame header");
    }
    if (comment.empty()) {
        const Value* c = first.info().find("comment");
        if (c != nullptr && c->is_string()) {
            comment = one_line(c->as_string());
            if (tokens(comment).empty() || configuration_mode(comment)) {
                comment.clear();
            }
        }
    }
    if (comment.empty()) {
        for (std::size_t g = 0; g < groups.size(); ++g) {
            comment += (g == 0 ? "" : " ") + first.symbol(groups[g].atoms.front());
        }
    }

    // One header when every frame has the first frame's cell (VASP's
    // fixed-cell layout); otherwise a header before each frame, as VASP
    // writes a variable-cell run.
    bool fixed_cell = true;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        const Atoms& frame = frames[f];
        const std::string where = "xdatcar: frame " + std::to_string(f);
        if (frame.size() == 0) {
            throw FormatError(where + " has no atoms");
        }
        if (frame.size() != first.size()) {
            throw FormatError(where + " has " + std::to_string(frame.size()) + " atoms, frame 0 has " +
                              std::to_string(first.size()) + "; an XDATCAR keeps one atom list");
        }
        const std::vector<Group> own = species_groups(frame, options.write_labels, false);
        bool same = own.size() == groups.size();
        for (std::size_t g = 0; same && g < own.size(); ++g) {
            same = own[g].name == names[g] && own[g].atoms.size() == groups[g].atoms.size();
        }
        if (!same) {
            throw FormatError(where + " has other species than frame 0; an XDATCAR keeps one atom list");
        }
        // NaN passes is_invertible, and "nan" or "inf" would not read back.
        for (const double v : frame.cell().matrix().m) {
            if (!std::isfinite(v)) {
                throw FormatError(where + " has a non-finite cell entry");
            }
        }
        for (const double v : frame.positions()) {
            if (!std::isfinite(v)) {
                throw FormatError(where + " has a non-finite position");
            }
        }
        if (!frame.cell().is_invertible()) {
            throw FormatError(where + " has no invertible cell; XDATCAR positions are Direct");
        }
        fixed_cell = fixed_cell && frame.cell().matrix().m == first.cell().matrix().m;
    }

    std::string out;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        const Atoms& frame = frames[f];
        if (f == 0 || !fixed_cell) {
            out += comment + "\n";
            append_lattice_and_species(out, frame, groups, true);
        }
        out += "Direct configuration=" + std::to_string(f + 1) + "\n";
        const std::vector<double> frac = frame.scaled_positions();
        for (std::size_t i = 0; i < frame.size(); ++i) {
            append_vec(out, frac.data() + 3 * i);
            out += '\n';
        }
    }
    return out;
}

}  // namespace fastatoms::io
