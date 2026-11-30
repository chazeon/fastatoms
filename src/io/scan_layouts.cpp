// SPDX-License-Identifier: MIT
/// \file scan_layouts.cpp
/// \brief The three multi-frame layouts of the frame scanner: the LAMMPS dump,
///        extended XYZ and XDATCAR machines, the sniffing that starts each of
///        them, and the canonical frame text.
///
/// The rules are the spec's (web/src/scan/README.md). Each function names the
/// rule it follows. The reference implementation is the spec's TypeScript
/// (web/src/scan/*.ts); the states, the cut policy and the errors mirror it.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastatoms/io/format.hpp"
#include "fastatoms/io/scan.hpp"
#include "fastatoms/util/line_index.hpp"
#include "scan_machine.hpp"

namespace fastatoms::io::scan {

namespace detail {
namespace {

using U64 = std::uint64_t;
constexpr std::size_t kNpos = std::string_view::npos;

// ---------------------------------------------------------------------------
// Text of a line (README, Shared rules: blank, fields, numbers S3, trims S5)
// ---------------------------------------------------------------------------

bool is_sp(char c) noexcept { return c == ' ' || c == '\t'; }
bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }
bool is_exp(char c) noexcept { return c == 'e' || c == 'E' || c == 'd' || c == 'D'; }
bool is_sign(char c) noexcept { return c == '+' || c == '-'; }

/// Text without its leading and trailing spaces and tabs (S5: nothing else).
std::string_view trim(std::string_view s) noexcept {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && is_sp(s[b])) {
        ++b;
    }
    while (e > b && is_sp(s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

/// Text without its leading spaces and tabs.
std::string_view skip_left(std::string_view s) noexcept {
    std::size_t b = 0;
    while (b < s.size() && is_sp(s[b])) {
        ++b;
    }
    return s.substr(b);
}

/// The number of fields: the runs of bytes that are not spaces or tabs.
std::size_t field_count(std::string_view s) noexcept {
    std::size_t n = 0;
    bool in_field = false;
    for (const char c : s) {
        const bool sep = is_sp(c);
        if (!sep && !in_field) {
            ++n;
        }
        in_field = !sep;
    }
    return n;
}

/// The fields of `s`, in order.
std::vector<std::string_view> fields_of(std::string_view s) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_sp(s[i])) {
            ++i;
        }
        std::size_t j = i;
        while (j < s.size() && !is_sp(s[j])) {
            ++j;
        }
        if (j > i) {
            out.push_back(s.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

/// Whether `part` is a prefix of `whole`.
bool is_prefix_of(std::string_view part, std::string_view whole) noexcept {
    return part.size() <= whole.size() && whole.substr(0, part.size()) == part;
}

/// `[0-9]+`: the scanner's integers (S3).
bool all_digits(std::string_view s) noexcept {
    if (s.empty()) {
        return false;
    }
    for (const char c : s) {
        if (!is_digit(c)) {
            return false;
        }
    }
    return true;
}

/// The value of a run of digits, saturated at 2^64 - 1: a count that large is
/// never reached, so the frame it counts never completes (S5).
U64 to_u64(std::string_view digits) noexcept {
    constexpr U64 kMax = std::numeric_limits<U64>::max();
    U64 v = 0;
    for (const char c : digits) {
        const U64 d = static_cast<U64>(c - '0');
        if (v > (kMax - d) / 10) {
            return kMax;
        }
        v = v * 10 + d;
    }
    return v;
}

/// The sum of two counts, saturated at 2^64 - 1 (see to_u64).
U64 sat_add(U64 a, U64 b) noexcept {
    constexpr U64 kMax = std::numeric_limits<U64>::max();
    return b > kMax - a ? kMax : a + b;
}

/// The double nearest the integer `digits` (exact up to 2^53, rounded above it,
/// as a JS Number is). A TIMESTEP is not a count, so it does not saturate.
double digits_to_double(std::string_view digits) {
    const std::string text(digits);
    return std::strtod(text.c_str(), nullptr);
}

/// S3 real: [+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eEdD][+-]?[0-9]+)?, the whole text.
bool real_text(std::string_view w) noexcept {
    std::size_t i = 0;
    const std::size_t n = w.size();
    if (i < n && is_sign(w[i])) {
        ++i;
    }
    std::size_t digits = 0;
    while (i < n && is_digit(w[i])) {
        ++i;
        ++digits;
    }
    if (i < n && w[i] == '.') {
        ++i;
        std::size_t frac = 0;
        while (i < n && is_digit(w[i])) {
            ++i;
            ++frac;
        }
        if (digits == 0 && frac == 0) {
            return false;
        }
    } else if (digits == 0) {
        return false;
    }
    if (i < n && is_exp(w[i])) {
        ++i;
        if (i < n && is_sign(w[i])) {
            ++i;
        }
        std::size_t e = 0;
        while (i < n && is_digit(w[i])) {
            ++i;
            ++e;
        }
        if (e == 0) {
            return false;
        }
    }
    return i == n;
}

/// Whether the text is the start of a real (T1: a clipped line may be cut
/// anywhere): a prefix of some S3 real. The mantissa has at most one dot, and an
/// exponent needs a mantissa digit before it (so `D` and `1.1.` are not starts).
bool real_prefix_text(std::string_view w) noexcept {
    std::size_t i = 0;
    const std::size_t n = w.size();
    if (i < n && is_sign(w[i])) {
        ++i;
    }
    std::size_t digits = 0;
    std::size_t dots = 0;
    while (i < n && (is_digit(w[i]) || w[i] == '.')) {
        if (w[i] == '.') {
            if (++dots > 1) {
                return false;
            }
        } else {
            ++digits;
        }
        ++i;
    }
    if (i < n && is_exp(w[i])) {
        if (digits == 0) {
            return false;
        }
        ++i;
        if (i < n && is_sign(w[i])) {
            ++i;
        }
        while (i < n && is_digit(w[i])) {
            ++i;
        }
    }
    return i == n;
}

// ---------------------------------------------------------------------------
// Line predicates (README, Shared rules and classify)
// ---------------------------------------------------------------------------

bool blank(const Line& ln) noexcept { return field_count(ln.text) == 0; }

/// A line that is one integer alone (surrounded by spaces and tabs at most).
bool count_line(const Line& ln) noexcept {
    return field_count(ln.text) == 1 && all_digits(trim(ln.text));
}

/// A line of integer fields only (XDATCAR counts).
bool counts_line(const Line& ln) {
    const std::vector<std::string_view> f = fields_of(ln.text);
    return !f.empty() && std::all_of(f.begin(), f.end(), [](std::string_view w) { return all_digits(w); });
}

/// The atom count a counts line gives: the sum of its integers.
U64 counts_of(const Line& ln) {
    U64 sum = 0;
    for (const std::string_view w : fields_of(ln.text)) {
        sum = sat_add(sum, to_u64(w));
    }
    return sum;
}

/// A line of exactly one real: the XDATCAR scale factor.
bool scale_line(const Line& ln) noexcept {
    return field_count(ln.text) == 1 && real_text(trim(ln.text));
}

/// A line of exactly three reals: an XDATCAR lattice row.
bool lattice_line(const Line& ln) {
    const std::vector<std::string_view> f = fields_of(ln.text);
    return f.size() == 3 && std::all_of(f.begin(), f.end(), [](std::string_view w) { return real_text(w); });
}

/// Whether the line starts `ITEM:` after spaces and tabs (a dump block line).
bool item_line(const Line& ln) noexcept { return skip_left(ln.text).starts_with("ITEM:"); }

constexpr std::string_view kDirect = "Direct configuration=";
constexpr std::string_view kCartesian = "Cartesian configuration=";

/// S4: `Direct configuration=` or `Cartesian configuration=`, after optional
/// spaces and tabs.
bool configuration_line(const Line& ln) noexcept {
    const std::string_view t = skip_left(ln.text);
    return t.starts_with(kDirect) || t.starts_with(kCartesian);
}

/// A configuration line cut short: its text, without spaces and tabs at either
/// end, is a prefix of one of the two words (`C` is one).
bool configuration_prefix(const Line& ln) noexcept {
    const std::string_view t = trim(ln.text);
    if (t.empty() || (t[0] != 'D' && t[0] != 'C')) {
        return false;
    }
    return is_prefix_of(t, kDirect) || is_prefix_of(t, kCartesian);
}

bool may_be_configuration(const Line& ln) noexcept {
    return configuration_line(ln) || configuration_prefix(ln);
}

// ---------------------------------------------------------------------------
// LAMMPS dump block headers (README, dumpHeader)
// ---------------------------------------------------------------------------

/// The block an ITEM: line starts, and its number of column words.
struct DumpBlock {
    std::string_view name;
    U64 columns{0};
};

/// The block's words, separated by spaces or tabs, matched on whole tokens. The
/// length of the match in `rest`, or kNpos.
std::size_t match_block(std::string_view rest, std::string_view name) noexcept {
    std::size_t pos = 0;
    std::size_t k = 0;
    while (k < name.size()) {
        if (name[k] == ' ') {
            if (pos >= rest.size() || !is_sp(rest[pos])) {
                return kNpos;
            }
            while (pos < rest.size() && is_sp(rest[pos])) {
                ++pos;
            }
            ++k;
            continue;
        }
        if (pos >= rest.size() || rest[pos] != name[k]) {
            return kNpos;
        }
        ++pos;
        ++k;
    }
    if (pos < rest.size() && !is_sp(rest[pos])) {
        return kNpos;
    }
    return pos;
}

/// The text after `ITEM:` with its spaces and tabs trimmed (an ITEM: line).
std::string_view item_rest(const Line& ln) noexcept { return trim(trim(ln.text).substr(5)); }

/// The block an ITEM: line names (R-e, decided 19): ITEM:ATOMS and ITEM: ATOMS
/// are the same block. A name that is not one of the known blocks is its first word.
DumpBlock dump_header(const Line& ln) {
    static constexpr std::array<std::string_view, 6> kBlocks = {
        "NUMBER OF ATOMS", "BOX BOUNDS", "TIMESTEP", "ATOMS", "TIME", "UNITS"};
    const std::string_view rest = item_rest(ln);
    for (const std::string_view name : kBlocks) {
        const std::size_t len = match_block(rest, name);
        if (len != kNpos) {
            return DumpBlock{name, fields_of(rest.substr(len)).size()};
        }
    }
    const std::vector<std::string_view> f = fields_of(rest);
    const std::string_view first = f.empty() ? std::string_view{} : f[0];
    return DumpBlock{first, fields_of(rest.substr(first.size())).size()};
}

// ---------------------------------------------------------------------------
// extended XYZ comment (T6: key=value pairs, README "Machine: extended XYZ")
// ---------------------------------------------------------------------------

/// The end of the value that starts at `at`: a quoted value (a backslash
/// escapes the byte after it), a {...} or [...] group (nested groups count), or
/// one word.
std::size_t value_end(std::string_view s, std::size_t at) noexcept {
    const std::size_t n = s.size();
    if (at >= n) {
        return n;
    }
    const char open = s[at];
    if (open == '"' || open == '\'') {
        std::size_t end = at + 1;
        while (end < n && s[end] != open) {
            end += s[end] == '\\' ? 2 : 1;
        }
        return std::min(end + 1, n);
    }
    if (open == '{' || open == '[') {
        int depth = 0;
        for (std::size_t end = at; end < n; ++end) {
            if (s[end] == '{' || s[end] == '[') {
                ++depth;
            }
            if (s[end] == '}' || s[end] == ']') {
                --depth;
            }
            if (depth == 0) {
                return end + 1;
            }
        }
        return n;
    }
    std::size_t end = at;
    while (end < n && !is_sp(s[end])) {
        ++end;
    }
    return end;
}

/// The text of a value: the inside of a quoted value (its escapes as written),
/// or the value as written.
std::string_view value_text(std::string_view raw) noexcept {
    const bool quoted = !raw.empty() && (raw[0] == '"' || raw[0] == '\'');
    return quoted && raw.size() >= 2 ? raw.substr(1, raw.size() - 2) : raw;
}

/// The text of the comment's top-level `key`, or nullopt when it has none (or
/// only as a bare word). Only a top-level key is a key: text inside a value is not.
std::optional<std::string_view> comment_value(std::string_view comment, std::string_view key) noexcept {
    const std::size_t n = comment.size();
    std::size_t at = 0;
    while (at < n) {
        while (at < n && is_sp(comment[at])) {
            ++at;
        }
        const std::size_t name_start = at;
        while (at < n && !is_sp(comment[at]) && comment[at] != '=') {
            ++at;
        }
        const std::string_view name = comment.substr(name_start, at - name_start);
        if (at >= n || comment[at] != '=') {
            continue;
        }
        const std::size_t value_start = at + 1;
        at = value_end(comment, value_start);
        if (name == key) {
            return value_text(comment.substr(value_start, at - value_start));
        }
    }
    return std::nullopt;
}

/// The atom columns a comment names: the sum of the Properties widths, 4 when
/// there is no Properties key. A width that is not an integer (S3) gives nullopt
/// (h: the Properties cannot be read).
std::optional<U64> extxyz_columns(std::string_view comment) {
    const std::optional<std::string_view> properties = comment_value(comment, "Properties");
    if (!properties) {
        return U64{4};
    }
    // The fields of Properties are name:type:width triples, split on ':'.
    std::vector<std::string_view> parts;
    std::size_t from = 0;
    for (std::size_t at = 0; at <= properties->size(); ++at) {
        if (at == properties->size() || (*properties)[at] == ':') {
            parts.push_back(properties->substr(from, at - from));
            from = at + 1;
        }
    }
    U64 columns = 0;
    for (std::size_t k = 2; k < parts.size(); k += 3) {
        if (!all_digits(parts[k])) {
            return std::nullopt;
        }
        columns = sat_add(columns, to_u64(parts[k]));
    }
    return columns;
}

/// T7: a VEC line starts VEC1, VEC2 or VEC3 after spaces and tabs.
bool vec_line(const Line& ln) noexcept {
    const std::string_view t = skip_left(ln.text);
    return t.size() >= 4 && t.substr(0, 3) == "VEC" && t[3] >= '1' && t[3] <= '3';
}

/// The start of a VEC line: V, VE or VEC, after spaces and tabs (T1 rule B).
bool vec_prefix(const Line& ln) noexcept {
    const std::string_view t = trim(ln.text);
    return t == "V" || t == "VE" || t == "VEC";
}

// ---------------------------------------------------------------------------
// XDATCAR headers (README, matchHeader: tri-state, and S4)
// ---------------------------------------------------------------------------

struct HeaderMatch {
    enum class Kind : std::uint8_t { no, prefix, yes };
    Kind kind{Kind::no};
    std::size_t config_at{0};  ///< yes: the configuration line's index (6 or 7)
    U64 end{0};                ///< yes: after the counts line's terminator
    U64 atoms{0};              ///< yes: the atom count the counts line gives
};

constexpr std::size_t kMaxWindow = 9;  ///< a line and its 8 lookahead lines (sniffing)
constexpr std::size_t kSniffLookahead = 8;
constexpr std::size_t kXdatcarLookahead = 7;

/// The lines a decision reads: window[0] is the line, the rest follow it.
struct Window {
    std::array<Line, kMaxWindow> lines{};
    std::size_t size{0};
    const Line& operator[](std::size_t k) const noexcept { return lines[k]; }
};

/// The current line and up to `after` lines past it. A machine with lookahead
/// `after` needs the line past its window too, so when this push does not hold
/// it (and the push is not final) the call returns false: the line is held.
/// `at_end` is set when the window's last line is the input's last line.
bool gather(const Sink& sink, std::size_t after, Window& w, bool& at_end) {
    Line beyond;
    const bool has_beyond = sink.ahead(after + 1, beyond);
    if (!has_beyond && after > 0 && !sink.final()) {
        return false;
    }
    at_end = sink.final() && !has_beyond;
    w.size = 0;
    w.lines[w.size++] = sink.current();
    for (std::size_t k = 1; k <= after; ++k) {
        Line ln;
        if (!sink.ahead(k, ln)) {
            break;
        }
        w.lines[w.size++] = ln;
    }
    return true;
}

/// A line whose only missing part may be a clipped end: an unterminated line
/// that is not blank and fits (T1, prefix).
HeaderMatch::Kind partial(const Line& ln, bool fits) noexcept {
    return !ln.terminated && !blank(ln) && fits ? HeaderMatch::Kind::prefix : HeaderMatch::Kind::no;
}

/// A scale line's start: at most one field, and that field the start of a real.
bool scale_prefix(const Line& ln) noexcept {
    return field_count(ln.text) <= 1 && real_prefix_text(trim(ln.text));
}

/// A lattice row's start: at most three fields, all reals but a last one that may
/// be the start of a real.
bool lattice_prefix(const Line& ln) {
    const std::vector<std::string_view> f = fields_of(ln.text);
    if (f.size() > 3) {
        return false;
    }
    for (std::size_t k = 0; k < f.size(); ++k) {
        const bool ok = real_text(f[k]) || (k + 1 == f.size() && real_prefix_text(f[k]));
        if (!ok) {
            return false;
        }
    }
    return true;
}

/// Who asks a header question. The XDATCAR machine (its own sniffing included) reads
/// a configuration word at the end of the input as a cut tail, terminated or not
/// (Decided 25). The public sniff() reads it as a cut prefix only when the line is
/// unterminated (Decided 28): a complete "Direct" line is no XDATCAR evidence.
enum class Reader : std::uint8_t { scanner, sniff };

/// A configuration line cut by the end of the input (the window's last line).
HeaderMatch::Kind config_cut(const Window& w, std::size_t at, bool at_end, Reader reader) noexcept {
    const bool cut_line = reader == Reader::scanner || !w[at].terminated;
    return at_end && at + 1 == w.size && cut_line && configuration_prefix(w[at])
               ? HeaderMatch::Kind::prefix
               : HeaderMatch::Kind::no;
}

HeaderMatch prefix_match() {
    HeaderMatch m;
    m.kind = HeaderMatch::Kind::prefix;
    return m;
}

HeaderMatch vasp4_at(const Window& w, bool at_end, Reader reader) {
    if (w.size <= 6) {
        return prefix_match();
    }
    HeaderMatch m;
    if (!configuration_line(w[6])) {
        m.kind = config_cut(w, 6, at_end, reader);
        return m;
    }
    m.kind = HeaderMatch::Kind::yes;
    m.config_at = 6;
    m.end = w[5].end;
    m.atoms = counts_of(w[5]);
    return m;
}

HeaderMatch vasp5_at(const Window& w, bool at_end, Reader reader) {
    if (w.size <= 6) {
        return prefix_match();
    }
    HeaderMatch m;
    if (!counts_line(w[6])) {
        const std::vector<std::string_view> f = fields_of(w[6].text);
        const bool integers = std::all_of(f.begin(), f.end(), [](std::string_view s) { return all_digits(s); });
        m.kind = partial(w[6], integers);
        return m;
    }
    if (w.size <= 7) {
        return prefix_match();
    }
    if (!configuration_line(w[7])) {
        m.kind = config_cut(w, 7, at_end, reader);
        return m;
    }
    m.kind = HeaderMatch::Kind::yes;
    m.config_at = 7;
    m.end = w[6].end;
    m.atoms = counts_of(w[6]);
    return m;
}

/// matchHeader's numeric part: the scale line at 1, three lattice rows at 2 to 4,
/// then the VASP 4 or VASP 5 layout lines.
HeaderMatch header_tail(const Window& w, bool at_end, Reader reader) {
    if (w.size < 2) {
        return HeaderMatch{};
    }
    if (!scale_line(w[1])) {
        HeaderMatch m;
        m.kind = partial(w[1], scale_prefix(w[1]));
        return m;
    }
    for (std::size_t k = 2; k <= 4; ++k) {
        if (k >= w.size) {
            return prefix_match();
        }
        if (!lattice_line(w[k])) {
            HeaderMatch m;
            m.kind = partial(w[k], lattice_prefix(w[k]));
            return m;
        }
    }
    if (w.size <= 5) {
        return prefix_match();
    }
    return counts_line(w[5]) ? vasp4_at(w, at_end, reader) : vasp5_at(w, at_end, reader);
}

/// matchHeader (README): whether the window starts an XDATCAR header. The
/// configuration lines are checked first, on two lines only, since this runs on
/// every row.
HeaderMatch match_header(const Window& w, bool at_end, Reader reader) {
    if (w.size >= 8 && !may_be_configuration(w[6]) && !may_be_configuration(w[7])) {
        return HeaderMatch{};
    }
    return header_tail(w, at_end, reader);
}

// ---------------------------------------------------------------------------
// Format by content (README, "Format by content", sniff.ts)
// ---------------------------------------------------------------------------

/// What sniffing decides for the window at its first line.
enum class Verdict : std::uint8_t { skip, none, lammps_dump, extxyz, xdatcar };

/// A count line, a scale number on line 2, and three lattice rows: a POSCAR.
bool poscar_like(const Window& w) {
    return w.size >= 5 && scale_line(w[1]) && lattice_line(w[2]) && lattice_line(w[3]) && lattice_line(w[4]);
}

/// The sniffing step at the window's first line (the spec's sniffRow, and the
/// blank-line rule of the driver). A blank line is skipped unless a header
/// starts on it (R19a), in which case the XDATCAR machine reads it.
Verdict sniff_first(const Window& w, bool at_end, Reader reader) {
    const Line& first = w[0];
    if (blank(first)) {
        return match_header(w, at_end, reader).kind == HeaderMatch::Kind::no ? Verdict::skip : Verdict::xdatcar;
    }
    if (item_line(first)) {
        return Verdict::lammps_dump;
    }
    if (match_header(w, at_end, reader).kind != HeaderMatch::Kind::no) {
        return Verdict::xdatcar;
    }
    if (!count_line(first) || w.size < 2) {
        return Verdict::none;
    }
    return poscar_like(w) ? Verdict::none : Verdict::extxyz;
}

// ---------------------------------------------------------------------------
// Frames: the cut policy (README, "Cut policy"; log.ts)
// ---------------------------------------------------------------------------

/// Throws the framing error for `frame`: "frame N" followed by `text`, which
/// starts with a space or an 's (the possessive form).
[[noreturn]] void frame_fault(U64 frame, std::string_view text) {
    throw ScanFault{ScanError{static_cast<std::uint32_t>(frame),
                              "frame " + std::to_string(frame) + std::string(text)}};
}

/// Emits a frame, or throws the ScanFault when the frame numbers are used up.
void emit(Sink& sink, const FrameRef& ref) {
    if (sink.frame(ref) == Step::failed) {
        throw ScanFault{sink.error()};
    }
}

/// The open frame, the one complete frame that waits for its VEC lines, and the
/// cut flag. Every layout opens, completes and cuts frames through this log, so
/// the rule exists once.
class FrameLog {
public:
    U64 count{0};         ///< frames begun, cut ones included: the number an error names
    bool open{false};     ///< a frame is begun and not complete
    U64 open_start{0};    ///< its first byte
    U64 open_line{0};     ///< its first line
    bool pending{false};  ///< a complete frame that waits for its VEC lines (extended XYZ)
    FrameRef held{};      ///< the pending frame
    bool cut{false};      ///< the file ends inside a cut tail (droppedTail)

    /// Set by the lines of one call, not saved: the frame that the last kept
    /// line completed or extended ends at kept_at (rule A, Decided 24).
    bool kept{false};
    U64 kept_at{0};

    /// A new frame starts at `ln`. An open frame that is not complete is cut.
    void begin(Sink& sink, const Line& ln) {
        if (open) {
            frame_fault(count, " is cut short, but only the last frame may be");
        }
        flush(sink);
        ++count;
        open = true;
        open_start = ln.start;
        open_line = ln.number;
    }

    /// The open frame is complete, ending at `end`. `extra` carries the timestep
    /// or the header. With `hold`, it waits as the pending frame; otherwise it is
    /// emitted now.
    void finish(Sink& sink, U64 end, FrameRef extra, bool hold) {
        FrameRef ref = extra;
        ref.span = Span{open_start, end};
        ref.first_line = open_line;
        open = false;
        kept = true;
        kept_at = end;
        if (hold) {
            pending = true;
            held = ref;
            return;
        }
        emit(sink, ref);
    }

    /// Whether a frame that a line completes is kept: an unterminated line (T1)
    /// completes only the first frame.
    bool keeps(const Line& ln) const noexcept { return ln.terminated || count == 1; }

    void cut_tail() noexcept { cut = true; }

    /// The pending frame is cut: its tail is clipped (T1).
    void drop_pending() noexcept {
        if (pending) {
            pending = false;
            cut = true;
        }
    }

    /// The pending frame grows to `end` (one of its VEC lines is read).
    void extend(U64 end) noexcept {
        if (pending) {
            held.span.end = end;
            kept = true;
            kept_at = end;
        }
    }

    /// The pending frame is emitted: its tail has ended.
    void flush(Sink& sink) {
        if (pending) {
            pending = false;
            emit(sink, held);
        }
    }

    /// The end of the input: the pending frame is emitted. An open frame is
    /// dropped by the caller (finish reports it).
    void close(Sink& sink) { flush(sink); }
};

// ---------------------------------------------------------------------------
// Canonical text (README, Canonical text; frame-text.ts) and UTF-8
// ---------------------------------------------------------------------------

/// Decodes UTF-8 as the WHATWG decoder does: each invalid sequence (its maximal
/// subpart) is one U+FFFD (decided 23).
void decode_utf8_into(std::string& out, std::string_view s) {
    constexpr std::string_view kReplacement = "\xEF\xBF\xBD";
    std::size_t i = 0;
    while (i < s.size()) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        std::size_t need = 0;
        unsigned char lo = 0x80;
        unsigned char hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) {
            need = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 2;
            lo = c == 0xE0 ? 0xA0 : 0x80;
            hi = c == 0xED ? 0x9F : 0xBF;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 3;
            lo = c == 0xF0 ? 0x90 : 0x80;
            hi = c == 0xF4 ? 0x8F : 0xBF;
        } else {
            out.append(kReplacement);
            ++i;
            continue;
        }
        std::size_t j = i + 1;
        bool ok = true;
        for (std::size_t k = 0; k < need; ++k, ++j) {
            if (j >= s.size()) {
                ok = false;
                break;
            }
            const auto d = static_cast<unsigned char>(s[j]);
            const unsigned char l = k == 0 ? lo : 0x80;
            const unsigned char h = k == 0 ? hi : 0xBF;
            if (d < l || d > h) {
                ok = false;
                break;
            }
        }
        if (ok) {
            out.append(s.substr(i, need + 1));
            i += need + 1;
        } else {
            out.append(kReplacement);
            i = j;
        }
    }
}

/// The canonical text of some lines: each kept line as its decoded content and
/// one LF, appended to `out` (no string per line). A blank line is dropped unless
/// `keep` names its index.
template <typename Keep>
void frame_lines_into(std::string& out, std::string_view text, Keep keep) {
    const util::LineIndex lines(text, util::LineRule::scan, true);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string_view content = lines[i];
        if (keep(i) || field_count(content) != 0) {
            decode_utf8_into(out, content);
            out.push_back('\n');
        }
    }
}

template <typename Keep>
std::string frame_lines(std::string_view text, Keep keep) {
    std::string out;
    frame_lines_into(out, text, keep);
    return out;
}

// ---------------------------------------------------------------------------
// The layout machine
// ---------------------------------------------------------------------------

enum class Phase : std::uint8_t { sniff, active, none };

// extended XYZ states (README table)
constexpr U64 kXyzCount = 0;
constexpr U64 kXyzComment = 1;
constexpr U64 kXyzRows = 2;
constexpr U64 kXyzTailcut = 3;
constexpr U64 kXyzBadprops = 4;

struct XyzState {
    U64 kind{kXyzCount};
    bool has_tail{false};  ///< COUNT with a tail: the number of VEC lines read after the frame (S2)
    U64 tail{0};
    U64 declared{0};
    U64 columns{0};
    U64 row{0};
    bool has_short{false};  ///< a remembered short row (R-a)
    U64 short_fields{0};
};

// LAMMPS dump states (README table)
constexpr U64 kDumpSkip = 0;
constexpr U64 kDumpTs = 1;
constexpr U64 kDumpNum = 2;
constexpr U64 kDumpBox = 3;
constexpr U64 kDumpAtoms = 4;

struct DumpState {
    U64 kind{kDumpSkip};
    bool has_step{false};
    double step{0.0};  ///< the TIMESTEP, as the double nearest it (saved as its bit pattern)
    bool has_count{false};
    U64 count{0};
    U64 box{0};  ///< the BOX BOUNDS lines read, of 3
    bool seen_num{false};
    bool seen_box{false};
    bool seen_atoms{false};  ///< the ATOMS block has begun (its columns are set)
    U64 columns{0};
    U64 rows{0};
    bool has_short{false};
    U64 short_fields{0};
};

// XDATCAR states (README table)
constexpr U64 kXdatStart = 0;
constexpr U64 kXdatHeader = 1;
constexpr U64 kXdatRows = 2;
constexpr U64 kXdatAfter = 3;
constexpr U64 kXdatTailcut = 4;

struct XdatState {
    U64 kind{kXdatStart};
    U64 left{0};  ///< HEADER: the header lines still to read
    U64 h_start{0};
    U64 h_end{0};
    U64 h_atoms{0};
    U64 row{0};
    bool has_short{false};
    U64 short_fields{0};
};

/// A scanner machine for one of the three layouts. It sniffs the input first
/// (the spec's driver: the first state is "Format by content"), so a named
/// layout that the input is not is "no complete frame".
class LayoutMachine final : public Machine {
public:
    explicit LayoutMachine(Row row) : row_(row) {}

    Step line(const Line& /*ln*/, Sink& sink) override { return process(sink); }

    Step tail(const Line& ln, Sink& sink, bool& cut) override {
        log_.kept = false;
        const Step step = process(sink);
        // Rule A (Decided 24): a non-blank unterminated line is the start of
        // something cut, unless it completed or extended a frame.
        cut = !blank(ln) && !(log_.kept && log_.kept_at == ln.end);
        if (cut) {
            log_.cut = true;
        }
        return step;
    }

    Step finish(Sink& sink, bool& dropped_tail) override {
        log_.close(sink);
        dropped_tail = log_.open || log_.cut;
        return Step::consumed;
    }

    void save(Cursor& cursor) const override {
        cursor.state = static_cast<std::uint32_t>(phase_);
        std::vector<U64> w;
        w.reserve(kLogWords + kLayoutWords);
        w.push_back(log_.count);
        w.push_back(log_.open ? 1 : 0);
        w.push_back(log_.open_start);
        w.push_back(log_.open_line);
        w.push_back(log_.pending ? 1 : 0);
        w.push_back(log_.held.span.start);
        w.push_back(log_.held.span.end);
        w.push_back(log_.held.first_line);
        w.push_back(log_.cut ? 1 : 0);
        if (phase_ == Phase::active) {
            layout_save(w);
        }
        cursor.scratch = std::move(w);
    }

    void load(const Cursor& cursor) override {
        const auto reject = [](const char* why) {
            throw FormatError(std::string("scan: the cursor is not a state of this layout: ") + why);
        };
        if (cursor.state > static_cast<std::uint32_t>(Phase::none)) {
            reject("the phase is not one of sniff, active, none");
        }
        const Phase phase = static_cast<Phase>(cursor.state);
        const std::vector<U64>& w = cursor.scratch;
        if (w.size() < kLogWords) {
            reject("the machine words are missing");
        }
        LayoutMachine fresh(row_);
        fresh.phase_ = phase;
        const auto flag = [&](U64 v) {
            if (v > 1) {
                reject("a flag is not 0 or 1");
            }
            return v == 1;
        };
        fresh.log_.count = w[0];
        fresh.log_.open = flag(w[1]);
        fresh.log_.open_start = w[2];
        fresh.log_.open_line = w[3];
        fresh.log_.pending = flag(w[4]);
        fresh.log_.held.span = Span{w[5], w[6]};
        fresh.log_.held.first_line = w[7];
        fresh.log_.cut = flag(w[8]);
        if (fresh.log_.count > Sink::kMaxFrames || cursor.frames > fresh.log_.count) {
            reject("the frame count is out of range");
        }
        if (fresh.log_.open) {
            if (fresh.log_.count == 0 || fresh.log_.open_line < 1 || fresh.log_.open_line >= cursor.line ||
                fresh.log_.open_start >= cursor.offset) {
                reject("the open frame starts on a line that is not consumed");
            }
        }
        if (fresh.log_.pending) {
            if (fresh.log_.count == 0 || fresh.log_.held.first_line < 1 ||
                fresh.log_.held.first_line >= cursor.line || fresh.log_.held.span.end > cursor.offset ||
                fresh.log_.held.span.start >= fresh.log_.held.span.end) {
                reject("the pending frame is not a consumed frame");
            }
        }
        if (phase != Phase::active) {
            if (w.size() != kLogWords) {
                reject("a machine that is not active has layout words");
            }
            for (const U64 v : w) {
                if (v != 0) {
                    reject("a machine that is not active has state");
                }
            }
        } else {
            fresh.layout_load(w, kLogWords);
        }
        // Only the machine's own state moves: the log's per-call fields stay reset.
        log_ = fresh.log_;
        phase_ = fresh.phase_;
        row_ = fresh.row_;
        dump_ = fresh.dump_;
        xyz_ = fresh.xyz_;
        xdat_ = fresh.xdat_;
    }

private:
    static constexpr std::size_t kLogWords = 9;
    static constexpr std::size_t kLayoutWords = 13;

    Verdict wanted() const noexcept {
        switch (row_) {
            case Row::lammps_dump:
                return Verdict::lammps_dump;
            case Row::extxyz:
                return Verdict::extxyz;
            case Row::xdatcar:
                return Verdict::xdatcar;
        }
        return Verdict::none;
    }

    /// One step: the sniffing phase, then the layout's own states.
    Step process(Sink& sink) {
        if (phase_ == Phase::none) {
            return Step::consumed;
        }
        if (phase_ == Phase::sniff) {
            Window w;
            bool at_end = false;
            if (!gather(sink, kSniffLookahead, w, at_end)) {
                return Step::held;
            }
            const Verdict verdict = sniff_first(w, at_end, Reader::scanner);
            if (verdict == Verdict::skip) {
                return Step::consumed;
            }
            if (verdict != wanted()) {
                phase_ = Phase::none;
                return Step::consumed;
            }
            // The decided line is read by the layout's machine at once.
            phase_ = Phase::active;
        }
        Window w;
        bool at_end = false;
        const std::size_t lookahead = row_ == Row::xdatcar ? kXdatcarLookahead : 0;
        if (!gather(sink, lookahead, w, at_end)) {
            return Step::held;
        }
        switch (row_) {
            case Row::lammps_dump:
                dump_step(w[0], sink);
                break;
            case Row::extxyz:
                xyz_step(w[0], sink);
                break;
            case Row::xdatcar:
                xdat_step(w, at_end, sink);
                break;
        }
        return Step::consumed;
    }

    void layout_save(std::vector<U64>& w) const {
        switch (row_) {
            case Row::lammps_dump:
                w.push_back(dump_.kind);
                w.push_back(dump_.has_step ? 1 : 0);
                w.push_back(std::bit_cast<U64>(dump_.step));
                w.push_back(dump_.has_count ? 1 : 0);
                w.push_back(dump_.count);
                w.push_back(dump_.box);
                w.push_back(dump_.seen_num ? 1 : 0);
                w.push_back(dump_.seen_box ? 1 : 0);
                w.push_back(dump_.seen_atoms ? 1 : 0);
                w.push_back(dump_.columns);
                w.push_back(dump_.rows);
                w.push_back(dump_.has_short ? 1 : 0);
                w.push_back(dump_.short_fields);
                break;
            case Row::extxyz:
                w.push_back(xyz_.kind);
                w.push_back(xyz_.has_tail ? 1 : 0);
                w.push_back(xyz_.tail);
                w.push_back(xyz_.declared);
                w.push_back(xyz_.columns);
                w.push_back(xyz_.row);
                w.push_back(xyz_.has_short ? 1 : 0);
                w.push_back(xyz_.short_fields);
                break;
            case Row::xdatcar:
                w.push_back(xdat_.kind);
                w.push_back(xdat_.left);
                w.push_back(xdat_.h_start);
                w.push_back(xdat_.h_end);
                w.push_back(xdat_.h_atoms);
                w.push_back(xdat_.row);
                w.push_back(xdat_.has_short ? 1 : 0);
                w.push_back(xdat_.short_fields);
                break;
        }
    }

    void layout_load(const std::vector<U64>& w, std::size_t at) {
        const auto reject = [](const char* why) {
            throw FormatError(std::string("scan: the cursor is not a state of this layout: ") + why);
        };
        const auto take = [&](std::size_t n) {
            if (at + n > w.size()) {
                reject("the layout words are missing");
            }
            const std::size_t first = at;
            at += n;
            return first;
        };
        const auto flag = [&](U64 v) {
            if (v > 1) {
                reject("a flag is not 0 or 1");
            }
            return v == 1;
        };
        switch (row_) {
            case Row::lammps_dump: {
                const std::size_t b = take(kLayoutWords);
                if (w.size() != b + kLayoutWords) {
                    reject("the dump words do not fill the state");
                }
                DumpState d;
                d.kind = w[b];
                d.has_step = flag(w[b + 1]);
                const double step = std::bit_cast<double>(w[b + 2]);
                // Infinity is a TIMESTEP past the double range (as JS Number gives it).
                if (std::isnan(step) || step < 0 || (std::isfinite(step) && std::floor(step) != step)) {
                    reject("the dump's timestep is not a count");
                }
                d.step = step;
                d.has_count = flag(w[b + 3]);
                d.count = w[b + 4];
                d.box = w[b + 5];
                d.seen_num = flag(w[b + 6]);
                d.seen_box = flag(w[b + 7]);
                d.seen_atoms = flag(w[b + 8]);
                d.columns = w[b + 9];
                d.rows = w[b + 10];
                d.has_short = flag(w[b + 11]);
                d.short_fields = w[b + 12];
                if (d.kind > kDumpAtoms || d.box > 3 || (d.kind == kDumpAtoms && !(d.seen_atoms && d.has_count))) {
                    reject("the dump state is not one of its states");
                }
                dump_ = d;
                break;
            }
            case Row::extxyz: {
                const std::size_t b = take(8);
                if (w.size() != b + 8) {
                    reject("the extxyz words do not fill the state");
                }
                XyzState x;
                x.kind = w[b];
                x.has_tail = flag(w[b + 1]);
                x.tail = w[b + 2];
                x.declared = w[b + 3];
                x.columns = w[b + 4];
                x.row = w[b + 5];
                x.has_short = flag(w[b + 6]);
                x.short_fields = w[b + 7];
                if (x.kind > kXyzBadprops || (x.has_tail && x.tail > 3)) {
                    reject("the extxyz state is not one of its states");
                }
                xyz_ = x;
                break;
            }
            case Row::xdatcar: {
                const std::size_t b = take(8);
                if (w.size() != b + 8) {
                    reject("the XDATCAR words do not fill the state");
                }
                XdatState x;
                x.kind = w[b];
                x.left = w[b + 1];
                x.h_start = w[b + 2];
                x.h_end = w[b + 3];
                x.h_atoms = w[b + 4];
                x.row = w[b + 5];
                x.has_short = flag(w[b + 6]);
                x.short_fields = w[b + 7];
                if (x.kind > kXdatTailcut) {
                    reject("the XDATCAR state is not one of its states");
                }
                xdat_ = x;
                break;
            }
        }
    }

    // -- LAMMPS dump (README, "Machine: LAMMPS dump"; dump.ts) ------------------

    bool dump_seen(std::string_view name) const noexcept {
        if (name == "NUMBER OF ATOMS") {
            return dump_.seen_num;
        }
        if (name == "BOX BOUNDS") {
            return dump_.seen_box;
        }
        return name == "ATOMS" && dump_.seen_atoms;
    }

    bool dump_complete() const noexcept {
        return dump_.has_step && dump_.has_count && dump_.box == 3 && dump_.seen_atoms &&
               dump_.rows == dump_.count;
    }

    /// Emits the frame if its last line has just completed it (settle).
    void dump_settle(const Line& ln, Sink& sink) {
        if (log_.open && dump_complete() && log_.keeps(ln)) {
            FrameRef extra;
            extra.has_timestep = true;
            extra.timestep = dump_.step;
            log_.finish(sink, ln.end, extra, false);
        }
    }

    void dump_step(const Line& ln, Sink& sink) {
        switch (dump_.kind) {
            case kDumpSkip:
                if (item_line(ln)) {
                    dump_block(ln, sink);
                }
                return;
            case kDumpTs:
                dump_timestep(ln, sink);
                return;
            case kDumpNum:
                dump_count(ln, sink);
                return;
            case kDumpBox:
                dump_box(ln, sink);
                return;
            case kDumpAtoms:
                if (item_line(ln)) {
                    dump_block(ln, sink);
                } else {
                    dump_row(ln, sink);
                }
                return;
        }
    }

    /// An ITEM: line that opens a block (outside a TIMESTEP, NUMBER OF ATOMS or
    /// BOX BOUNDS body, which reject one).
    void dump_block(const Line& ln, Sink& sink) {
        if (!ln.terminated) {
            dump_unterminated_block(ln, sink);
            return;
        }
        const DumpBlock h = dump_header(ln);
        if (h.name == "TIMESTEP") {
            const bool starts = !log_.open || dump_.has_step || dump_.seen_atoms;
            if (starts) {
                log_.begin(sink, ln);
                dump_ = DumpState{};
            }
            dump_.kind = kDumpTs;
            return;
        }
        if (h.name == "TIME" || h.name == "UNITS") {
            const bool starts = !log_.open || dump_.seen_atoms;
            if (starts) {
                log_.begin(sink, ln);
                dump_ = DumpState{};
            }
            dump_.kind = kDumpSkip;
            return;
        }
        const bool once = h.name == "NUMBER OF ATOMS" || h.name == "BOX BOUNDS" || h.name == "ATOMS";
        if (!log_.open || !once) {
            dump_.kind = kDumpSkip;
            return;
        }
        if (dump_seen(h.name)) {
            frame_fault(log_.count, " has a second ITEM: " + std::string(h.name) + " block");
        }
        if (h.name == "NUMBER OF ATOMS") {
            dump_.seen_num = true;
            dump_.kind = kDumpNum;
            return;
        }
        if (h.name == "BOX BOUNDS") {
            dump_.seen_box = true;
            dump_.kind = kDumpBox;
            return;
        }
        dump_.seen_atoms = true;
        if (!dump_.has_count) {
            frame_fault(log_.count, " has an ITEM: ATOMS block before its ITEM: NUMBER OF ATOMS");
        }
        dump_.columns = h.columns;
        dump_.rows = 0;
        dump_.has_short = false;
        dump_.kind = kDumpAtoms;
        dump_settle(ln, sink);
    }

    /// An unterminated ITEM: line (T1): it begins a frame when it is an opener or
    /// the start of one (the frame then stays cut), and completes an ATOMS block
    /// only as the first frame (settle).
    void dump_unterminated_block(const Line& ln, Sink& sink) {
        const std::string_view rest = item_rest(ln);
        for (const std::string_view opener : {std::string_view("TIMESTEP"), std::string_view("TIME"),
                                              std::string_view("UNITS")}) {
            if (is_prefix_of(rest, opener)) {
                if (log_.open) {
                    dump_.kind = kDumpSkip;
                    return;
                }
                log_.begin(sink, ln);
                dump_ = DumpState{};
                return;
            }
        }
        const DumpBlock h = dump_header(ln);
        if (!log_.open || h.name != "ATOMS" || !dump_.has_count || dump_.seen_atoms) {
            dump_.kind = kDumpSkip;
            return;
        }
        dump_.seen_atoms = true;
        dump_.columns = h.columns;
        dump_.rows = 0;
        dump_.has_short = false;
        dump_.kind = kDumpAtoms;
        dump_settle(ln, sink);
    }

    void dump_timestep(const Line& ln, Sink& sink) {
        if (blank(ln) || !ln.terminated) {
            return;
        }
        const std::string_view t = trim(ln.text);
        if (item_line(ln) || !all_digits(t)) {
            frame_fault(log_.count, " has an ITEM: TIMESTEP block with no number");
        }
        dump_.has_step = true;
        dump_.step = digits_to_double(t);
        dump_settle(ln, sink);
        dump_.kind = kDumpSkip;
    }

    void dump_count(const Line& ln, Sink& sink) {
        if (blank(ln) || !ln.terminated) {
            return;
        }
        const std::string_view t = trim(ln.text);
        if (item_line(ln) || !all_digits(t)) {
            frame_fault(log_.count, " has an ITEM: NUMBER OF ATOMS block with no count");
        }
        dump_.has_count = true;
        dump_.count = to_u64(t);
        dump_settle(ln, sink);
        dump_.kind = kDumpSkip;
    }

    void dump_box(const Line& ln, Sink& sink) {
        if (blank(ln)) {
            return;
        }
        if (item_line(ln) && !ln.terminated) {
            return;
        }
        if (item_line(ln)) {
            frame_fault(log_.count, " has a BOX BOUNDS block with " + std::to_string(dump_.box) +
                                        " lines, but it needs 3");
        }
        ++dump_.box;
        dump_settle(ln, sink);
        dump_.kind = dump_.box == 3 ? kDumpSkip : kDumpBox;
    }

    void dump_row(const Line& ln, Sink& sink) {
        if (blank(ln)) {
            return;
        }
        if (!ln.terminated) {
            dump_unterminated_row(ln, sink);
            return;
        }
        if (dump_.has_short) {
            frame_fault(log_.count, " has a row with " + std::to_string(dump_.short_fields) +
                                        " fields, but its ITEM: ATOMS names " + std::to_string(dump_.columns) +
                                        " columns");
        }
        if (dump_.has_count && dump_.rows == dump_.count) {
            frame_fault(log_.count, " has more atom rows than its ITEM: NUMBER OF ATOMS declares");
        }
        const U64 f = field_count(ln.text);
        if (f > dump_.columns) {
            frame_fault(log_.count, " has a row with " + std::to_string(f) +
                                        " fields, but its ITEM: ATOMS names " + std::to_string(dump_.columns) +
                                        " columns");
        }
        if (f < dump_.columns) {
            dump_.has_short = true;
            dump_.short_fields = f;
            return;
        }
        ++dump_.rows;
        dump_settle(ln, sink);
    }

    /// An unterminated row (T1) is the frame's last row only with every column
    /// and the frame kept; any other leaves the frame open, and it is dropped.
    void dump_unterminated_row(const Line& ln, Sink& sink) {
        const bool last = dump_.has_count && dump_.rows + 1 == dump_.count;
        if (!last || dump_.has_short || field_count(ln.text) != dump_.columns) {
            return;
        }
        ++dump_.rows;
        dump_settle(ln, sink);
    }

    // -- extended XYZ (README, "Machine: extended XYZ"; extxyz.ts) ---------------

    void xyz_step(const Line& ln, Sink& sink) {
        switch (xyz_.kind) {
            case kXyzCount:
                xyz_count(ln, sink);
                return;
            case kXyzComment:
                xyz_comment(ln, sink);
                return;
            case kXyzRows:
                xyz_rows(ln, sink);
                return;
            case kXyzTailcut:
                xyz_tailcut(ln, sink);
                return;
            case kXyzBadprops:
                xyz_badprops(ln);
                return;
        }
    }

    void xyz_count(const Line& ln, Sink& sink) {
        // S2: a VEC line after a complete frame belongs to it (at most three).
        if (xyz_.has_tail && xyz_.tail < 3 && vec_line(ln)) {
            if (!log_.keeps(ln)) {
                log_.drop_pending();
                xyz_.has_tail = false;
                return;
            }
            log_.extend(ln.end);
            ++xyz_.tail;
            return;
        }
        // T1 rule B: an unterminated VEC prefix may continue the pending frame.
        if (xyz_.has_tail && xyz_.tail < 3 && !ln.terminated && vec_prefix(ln)) {
            if (!log_.keeps(ln)) {
                log_.drop_pending();
                xyz_.has_tail = false;
            }
            return;
        }
        log_.flush(sink);
        xyz_.has_tail = false;
        if (blank(ln)) {
            return;
        }
        if (count_line(ln)) {
            log_.begin(sink, ln);
            xyz_.kind = kXyzComment;
            xyz_.declared = to_u64(trim(ln.text));
            return;
        }
        if (!ln.terminated) {
            log_.cut_tail();
            return;
        }
        frame_fault(log_.count + 1, " should start with an atom count");
    }

    void xyz_comment(const Line& ln, Sink& sink) {
        const std::optional<U64> columns = extxyz_columns(ln.text);
        if (!columns) {
            xyz_.kind = kXyzBadprops;
            return;
        }
        if (xyz_.declared == 0) {
            if (log_.keeps(ln)) {
                log_.finish(sink, ln.end, FrameRef{}, true);
            }
            xyz_.kind = kXyzCount;
            xyz_.has_tail = true;
            xyz_.tail = 0;
            return;
        }
        xyz_.kind = kXyzRows;
        xyz_.columns = *columns;
        xyz_.row = 0;
        xyz_.has_short = false;
    }

    /// Any line after a comment with unreadable Properties (h). An unterminated
    /// line decides nothing (T1); at the end the frame is a cut tail.
    void xyz_badprops(const Line& ln) {
        if (!ln.terminated) {
            return;
        }
        frame_fault(log_.count, "'s Properties cannot be read");
    }

    void xyz_unterminated_row(const Line& ln, Sink& sink) {
        const bool last = xyz_.row + 1 == xyz_.declared;
        if (last && !xyz_.has_short && field_count(ln.text) >= xyz_.columns && log_.keeps(ln)) {
            log_.finish(sink, ln.end, FrameRef{}, true);
            xyz_.kind = kXyzCount;
            xyz_.has_tail = true;
            xyz_.tail = 0;
        }
    }

    void xyz_rows(const Line& ln, Sink& sink) {
        if (blank(ln)) {
            return;
        }
        if (!ln.terminated) {
            xyz_unterminated_row(ln, sink);
            return;
        }
        // A bare integer with fewer fields than the columns ends the frame here (R-f').
        if (count_line(ln) && xyz_.columns > 1) {
            frame_fault(log_.count, " is cut short, but only the last frame may be");
        }
        if (xyz_.has_short) {
            frame_fault(log_.count, " has a row with " + std::to_string(xyz_.short_fields) +
                                        " fields, but its comment line names " + std::to_string(xyz_.columns) +
                                        " columns");
        }
        const U64 f = field_count(ln.text);
        const U64 row = xyz_.row + 1;
        if (f < xyz_.columns) {
            if (row == xyz_.declared) {
                xyz_.kind = kXyzTailcut;
                return;
            }
            xyz_.row = row;
            xyz_.has_short = true;
            xyz_.short_fields = f;
            return;
        }
        xyz_.row = row;
        if (row == xyz_.declared) {
            log_.finish(sink, ln.end, FrameRef{}, true);
            xyz_.kind = kXyzCount;
            xyz_.has_tail = true;
            xyz_.tail = 0;
            return;
        }
        xyz_.has_short = false;
    }

    void xyz_tailcut(const Line& ln, Sink& /*sink*/) {
        if (blank(ln) || !ln.terminated) {
            return;
        }
        if (count_line(ln)) {
            frame_fault(log_.count, " is cut short, but only the last frame may be");
        }
        frame_fault(log_.count + 1, " should start with an atom count");
    }

    // -- XDATCAR (README, "Machine: XDATCAR"; xdatcar.ts) -----------------------

    /// A header starts at the window's first line (START): begins the frame.
    bool xdat_head_at(const Window& w, bool at_end, Sink& sink) {
        const HeaderMatch m = match_header(w, at_end, Reader::scanner);
        if (m.kind != HeaderMatch::Kind::yes) {
            return false;
        }
        const Line& ln = w[0];
        log_.begin(sink, ln);
        xdat_.kind = kXdatHeader;
        xdat_.left = m.config_at - 1;
        xdat_.h_start = ln.start;
        xdat_.h_end = m.end;
        xdat_.h_atoms = m.atoms;
        return true;
    }

    /// The configuration line of a frame: its rows start after it. A frame with no
    /// atoms is complete at this line, as the extended XYZ comment (n = 0) and the
    /// dump's ATOMS line (n = 0) complete theirs. The spec's XDATCAR table has no such
    /// row: the TypeScript reference would take a first row of such a frame as its
    /// last row (see the report).
    void xdat_start_rows(const Line& ln, Sink& sink) {
        xdat_.kind = kXdatRows;
        xdat_.row = 0;
        xdat_.has_short = false;
        if (xdat_.h_atoms == 0 && log_.keeps(ln)) {
            log_.finish(sink, ln.end, xdat_header_ref(), false);
            xdat_.kind = kXdatAfter;
        }
    }

    FrameRef xdat_header_ref() const {
        FrameRef extra;
        extra.has_header = true;
        extra.header = Span{xdat_.h_start, xdat_.h_end};
        return extra;
    }

    void xdat_step(const Window& w, bool at_end, Sink& sink) {
        switch (xdat_.kind) {
            case kXdatStart:
                xdat_head_at(w, at_end, sink);
                return;
            case kXdatHeader:
                if (xdat_.left > 0) {
                    --xdat_.left;
                } else {
                    xdat_start_rows(w[0], sink);
                }
                return;
            case kXdatRows:
                xdat_rows(w, at_end, sink);
                return;
            case kXdatAfter:
                xdat_after(w, at_end, sink);
                return;
            case kXdatTailcut:
                return;
        }
    }

    void xdat_unterminated_row(const Line& ln, Sink& sink) {
        if (blank(ln)) {
            return;
        }
        const bool last = xdat_.row + 1 == xdat_.h_atoms;
        if (last && !xdat_.has_short && field_count(ln.text) >= 3 && log_.keeps(ln)) {
            log_.finish(sink, ln.end, xdat_header_ref(), false);
            xdat_.kind = kXdatAfter;
            return;
        }
        xdat_.kind = kXdatTailcut;
    }

    void xdat_rows(const Window& w, bool at_end, Sink& sink) {
        const Line& ln = w[0];
        // Decided 6 and 25: a whole header or a whole configuration line where rows are expected is
        // the cut-middle error. A header prefix, or a configuration-line prefix, that runs to the end
        // of the file is the cut tail: the incomplete frame is dropped (droppedTail), no error.
        const HeaderMatch::Kind kind = match_header(w, at_end, Reader::scanner).kind;
        if (kind == HeaderMatch::Kind::yes || (ln.terminated && configuration_line(ln))) {
            frame_fault(log_.count, " is cut short, but only the last frame may be");
        }
        // Decided 25: a header prefix, or an unterminated configuration line (whole or cut short), runs to
        // the end of the file: it is never an atom row, and the incomplete frame is dropped.
        if (kind == HeaderMatch::Kind::prefix || (!ln.terminated && may_be_configuration(ln))) {
            xdat_.kind = kXdatTailcut;
            return;
        }
        if (!ln.terminated) {
            xdat_unterminated_row(ln, sink);
            return;
        }
        if (blank(ln)) {
            return;
        }
        if (xdat_.has_short) {
            frame_fault(log_.count, " has a row with " + std::to_string(xdat_.short_fields) +
                                        " fields, but each row has 3 fields");
        }
        const U64 f = field_count(ln.text);
        if (f < 3) {
            xdat_.has_short = true;
            xdat_.short_fields = f;
            return;
        }
        const U64 row = xdat_.row + 1;
        if (row < xdat_.h_atoms) {
            xdat_.row = row;
            return;
        }
        log_.finish(sink, ln.end, xdat_header_ref(), false);
        xdat_.kind = kXdatAfter;
    }

    void xdat_after(const Window& w, bool at_end, Sink& sink) {
        const Line& ln = w[0];
        if (xdat_head_at(w, at_end, sink)) {
            return;
        }
        if (configuration_line(ln)) {
            log_.begin(sink, ln);
            xdat_start_rows(ln, sink);
            return;
        }
        if (match_header(w, at_end, Reader::scanner).kind == HeaderMatch::Kind::prefix) {
            log_.begin(sink, ln);
            xdat_.kind = kXdatTailcut;
            return;
        }
        if (blank(ln)) {
            return;
        }
        // T1, Decided 26: a line that begins no header is the clipped start of a frame when it is
        // unterminated, or when it is the input's last line (no lookahead): it begins a cut frame.
        // A surplus row with another line after it is the error.
        const bool last_line = at_end && w.size == 1;
        if (!ln.terminated || last_line) {
            log_.begin(sink, ln);
            xdat_.kind = kXdatTailcut;
            return;
        }
        frame_fault(log_.count, " has more atom rows than its counts line gives (" +
                                    std::to_string(xdat_.h_atoms) + ")");
    }

    Phase phase_{Phase::sniff};
    Row row_;
    FrameLog log_;
    DumpState dump_;
    XyzState xyz_;
    XdatState xdat_;
};

}  // namespace

std::unique_ptr<Machine> make_row_machine(Row row) { return std::make_unique<LayoutMachine>(row); }

}  // namespace detail

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

namespace {

/// The Line record of line `k` of `index` (a scan-rule index of a text).
detail::Line index_line(const util::LineIndex& index, std::size_t k, bool final) {
    detail::Line ln;
    ln.text = index[k];
    ln.start = index.begin(k);
    ln.end = index.next(k);
    ln.number = k + 1;
    ln.terminated = !(final && index.unterminated_last() && k + 1 == index.size());
    return ln;
}

}  // namespace

std::string_view sniff(std::string_view bytes, bool final) {
    constexpr std::string_view kBom = "\xEF\xBB\xBF";
    if (bytes.size() >= kBom.size() && bytes.substr(0, kBom.size()) == kBom) {
        bytes.remove_prefix(kBom.size());
    } else if (!final && bytes.size() < kBom.size() && kBom.substr(0, bytes.size()) == bytes) {
        return "undecided";  // a BOM may be complete in the next push
    }
    const util::LineIndex index(bytes, util::LineRule::scan, final);
    const std::size_t n = index.size();
    // The window of the first non-blank line: it and 8 lines after it, and the
    // line past them, which only the final push can lack (the driver's rule).
    constexpr std::size_t kNeed = detail::kSniffLookahead + 1;
    for (std::size_t i = 0;; ++i) {
        if (i + kNeed >= n && !final) {
            return "undecided";
        }
        if (i >= n) {
            return "none";
        }
        detail::Window w;
        for (std::size_t k = i; k < n && k < i + detail::kMaxWindow; ++k) {
            w.lines[w.size++] = index_line(index, k, final);
        }
        const bool at_end = final && i + kNeed >= n;
        switch (detail::sniff_first(w, at_end, detail::Reader::sniff)) {
            case detail::Verdict::skip:
                continue;
            case detail::Verdict::lammps_dump:
                return "lammps-dump";
            case detail::Verdict::extxyz:
                return "extxyz";
            case detail::Verdict::xdatcar:
                return "xdatcar";
            case detail::Verdict::none:
                return "none";
        }
    }
}

std::string frame_text(std::string_view bytes, const FrameRef& ref, std::string_view format) {
    const std::uint32_t id = detail::format_id(format);
    if (id < 2 || id > 4) {
        throw FormatError("scan: frame_text: unknown format '" + std::string(format) + "'");
    }
    const auto row = static_cast<detail::Row>(id - 2);
    if (ref.span.start > ref.span.end || ref.span.end > bytes.size()) {
        throw FormatError("scan: frame_text: the frame lies outside the input");
    }
    const std::string_view span = bytes.substr(ref.span.start, ref.span.end - ref.span.start);
    switch (row) {
        case detail::Row::lammps_dump:
            if (!ref.has_timestep || ref.has_header) {
                throw FormatError("scan: frame_text: the ref is not a lammps-dump frame");
            }
            return detail::frame_lines(span, [](std::size_t) { return false; });
        case detail::Row::extxyz:
            if (ref.has_timestep || ref.has_header) {
                throw FormatError("scan: frame_text: the ref is not an extxyz frame");
            }
            // The comment line (index 1) is kept even when blank.
            return detail::frame_lines(span, [](std::size_t index) { return index == 1; });
        case detail::Row::xdatcar: {
            if (!ref.has_header || ref.has_timestep) {
                throw FormatError("scan: frame_text: the ref is not an xdatcar frame");
            }
            const Span& h = ref.header;
            if (h.start > h.end || h.end > bytes.size() || h.start > ref.span.start) {
                throw FormatError("scan: frame_text: the header lies outside the frame's input");
            }
            // A variable-cell frame's header is its first part, so its body starts after it.
            const bool variable = h.start == ref.span.start;
            const std::uint64_t body_at = variable ? h.end : ref.span.start;
            if (body_at > ref.span.end) {
                throw FormatError("scan: frame_text: the header is longer than the frame");
            }
            const std::string_view header = bytes.substr(h.start, h.end - h.start);
            const std::string_view body = bytes.substr(body_at, ref.span.end - body_at);
            // The header keeps its title (line 0) even when blank; its other blank lines
            // are dropped, as the spec's canonical text has it.
            std::string out;
            detail::frame_lines_into(out, header, [](std::size_t index) { return index == 0; });
            detail::frame_lines_into(out, body, [](std::size_t) { return false; });
            return out;
        }
    }
    throw FormatError("scan: frame_text: unknown layout");
}

}  // namespace fastatoms::io::scan
