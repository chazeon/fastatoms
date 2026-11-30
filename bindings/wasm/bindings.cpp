// SPDX-License-Identifier: MIT
/// \file bindings.cpp
/// \brief Embind layer behind the `fastatoms` npm package.
///
/// Conventions, mirrored by js/src/index.ts:
///  - Arrays are copies, never views into wasm memory: positions, cell and
///    doubles come back as Float64Array, numbers and neighbour indices as
///    Int32Array, string arrays as string[]. Integer per-atom arrays (LAMMPS
///    type/id, image flags) are converted to Float64Array because embind has
///    no BigInt64Array mapping.
///  - Options cross as JSON text and are parsed into fastatoms::Value.
///  - Every entry point that can fail catches the C++ exception and records
///    its message (take_error). Nothing throws into JS from C++; the TS layer
///    checks take_error() after each call and throws the Error itself.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "fastatoms/core/atoms.hpp"
#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/value.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/io/scan.hpp"
#ifdef FASTATOMS_WITH_NEIGHBORS
#  include "fastatoms/core/neighbor_batch.hpp"
#  include "fastatoms/core/neighbor_list.hpp"
#endif
#ifdef FASTATOMS_WITH_SYMMETRY
#  include "fastatoms/symmetry/spacegroup.hpp"
#  include "fastatoms/symmetry/standardize.hpp"
#endif

namespace fa = fastatoms;
using emscripten::class_;
using emscripten::function;
using emscripten::typed_memory_view;
using emscripten::val;

namespace {

// ---------------------------------------------------------------------------
// Errors: C++ exceptions -> message, raised as a JS Error by the TS layer
//
// A JS exception must never be thrown from inside a C++ catch block: the
// unwinder state (__cxa_end_catch, the exception object) is left behind and
// later calls trap. So an entry point catches, copies the message into
// g_last_error, and returns normally with a placeholder. The TS wrapper
// (js/src/module.ts, `native`) calls take_error() right after the call and
// throws there, once the native frame has unwound.
// ---------------------------------------------------------------------------

std::string g_last_error;
std::uint32_t g_last_error_frame = 0;  ///< the frame a scanner error names, 0 for none
std::uint64_t g_last_error_line = 0;   ///< the 1-based line a scanner error was decided on, 0 for none

void record_error(const char* what) {
    g_last_error = (what != nullptr && *what != '\0') ? what : "unknown error";
    g_last_error_frame = 0;
    g_last_error_line = 0;
}

void record_scan_error(const std::string& text, std::uint32_t frame, std::uint64_t line) {
    g_last_error = text.empty() ? "scan error" : text;
    g_last_error_frame = frame;
    g_last_error_line = line;
}

/// Run `body`. On a C++ exception, record its message and return a default
/// value; the caller must check take_error() before using the result.
template <typename F>
auto guarded(F&& body) -> std::invoke_result_t<F&> {
    using R = std::invoke_result_t<F&>;
    if constexpr (std::is_void_v<R>) {
        try {
            body();
        } catch (const std::exception& e) {
            record_error(e.what());
        } catch (...) {
            record_error(nullptr);
        }
    } else {
        try {
            return body();
        } catch (const std::exception& e) {
            record_error(e.what());
        } catch (...) {
            record_error(nullptr);
        }
        return R{};
    }
}

/// The message of the last failed entry point, or "" when none failed since
/// the previous call. Clears the record.
std::string take_error() {
    std::string out;
    out.swap(g_last_error);
    return out;
}

/// The frame named by the last scanner error, 0 when none. Clears it. Call it
/// after take_error(): the message is taken first, the frame second.
std::uint32_t take_error_frame() {
    const std::uint32_t frame = g_last_error_frame;
    g_last_error_frame = 0;
    return frame;
}

/// The 1-based line the last scanner error was decided on, 0 when none or when
/// no line decides it. Clears it. Call it after take_error(), like take_error_frame().
/// A double, not uint64_t: embind hands a 64-bit integer to JS as a BigInt.
double take_error_line() {
    const std::uint64_t line = g_last_error_line;
    g_last_error_line = 0;
    return static_cast<double>(line);
}

// ---------------------------------------------------------------------------
// JSON <-> fa::Value (objects, arrays, strings, numbers, bools, null)
// ---------------------------------------------------------------------------

class JsonReader {
public:
    explicit JsonReader(std::string_view text) : s_(text) {}

    fa::Value document() {
        fa::Value v = value(0);
        skip_ws();
        if (p_ != s_.size()) {
            fail("trailing characters");
        }
        return v;
    }

private:
    static constexpr int kMaxDepth = 64;

    [[noreturn]] void fail(const std::string& what) const {
        throw fa::InputError("invalid options JSON: " + what + " at offset " + std::to_string(p_));
    }

    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) {
            ++p_;
        }
    }

    char peek() const { return p_ < s_.size() ? s_[p_] : '\0'; }

    void expect(char c) {
        skip_ws();
        if (peek() != c) {
            fail(std::string("expected '") + c + "'");
        }
        ++p_;
    }

    bool literal(std::string_view word) {
        if (s_.substr(p_, word.size()) == word) {
            p_ += word.size();
            return true;
        }
        return false;
    }

    fa::Value value(int depth) {
        if (depth > kMaxDepth) {
            fail("nesting too deep");
        }
        skip_ws();
        const char c = peek();
        if (c == '{') {
            return object(depth);
        }
        if (c == '[') {
            return array(depth);
        }
        if (c == '"') {
            return fa::Value(string());
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return number();
        }
        if (literal("true")) {
            return fa::Value(true);
        }
        if (literal("false")) {
            return fa::Value(false);
        }
        if (literal("null")) {
            return fa::Value();
        }
        fail("unexpected character");
    }

    fa::Value object(int depth) {
        expect('{');
        fa::Value::Map map;
        skip_ws();
        if (peek() == '}') {
            ++p_;
            return fa::Value(std::move(map));
        }
        for (;;) {
            skip_ws();
            if (peek() != '"') {
                fail("object key must be a string");
            }
            std::string key = string();
            expect(':');
            map.emplace_back(std::move(key), value(depth + 1));
            skip_ws();
            if (peek() == ',') {
                ++p_;
                continue;
            }
            expect('}');
            return fa::Value(std::move(map));
        }
    }

    fa::Value array(int depth) {
        expect('[');
        fa::Value::List list;
        skip_ws();
        if (peek() == ']') {
            ++p_;
            return fa::Value(std::move(list));
        }
        for (;;) {
            list.push_back(value(depth + 1));
            skip_ws();
            if (peek() == ',') {
                ++p_;
                continue;
            }
            expect(']');
            return fa::Value(std::move(list));
        }
    }

    fa::Value number() {
        const std::size_t start = p_;
        bool floating = false;
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == '.' || c == 'e' || c == 'E') {
                floating = true;
            } else if (!(c == '-' || c == '+' || (c >= '0' && c <= '9'))) {
                break;
            }
            ++p_;
        }
        const std::string token(s_.substr(start, p_ - start));
        char* end = nullptr;
        if (!floating) {
            errno = 0;
            const long long n = std::strtoll(token.c_str(), &end, 10);
            if (end == token.c_str() + token.size() && errno == 0) {
                return fa::Value(static_cast<std::int64_t>(n));
            }
        }
        const double d = std::strtod(token.c_str(), &end);
        if (token.empty() || end != token.c_str() + token.size()) {
            fail("malformed number");
        }
        return fa::Value(d);
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::uint32_t hex4() {
        if (p_ + 4 > s_.size()) {
            fail("truncated \\u escape");
        }
        std::uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[p_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') {
                cp |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                cp |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                cp |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("bad hex digit in \\u escape");
            }
        }
        return cp;
    }

    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            if (p_ >= s_.size()) {
                fail("unterminated string");
            }
            const char c = s_[p_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= s_.size()) {
                fail("unterminated escape");
            }
            const char e = s_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && s_.substr(p_, 2) == "\\u") {
                        p_ += 2;
                        const std::uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    fail("bad escape");
            }
        }
    }

    std::string_view s_;
    std::size_t p_{0};
};

fa::Value parse_options(const std::string& json) {
    if (json.find_first_not_of(" \t\r\n") == std::string::npos) {
        return fa::Value();
    }
    return JsonReader(json).document();
}

void json_escape(std::string& out, std::string_view s) {
    out.push_back('"');
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
}

void json_write(std::string& out, const fa::Value& v) {
    switch (v.type()) {
        case fa::Value::Type::Null:
            out += "null";
            break;
        case fa::Value::Type::Bool:
            out += v.as_bool() ? "true" : "false";
            break;
        case fa::Value::Type::Int:
            out += std::to_string(v.as_int());
            break;
        case fa::Value::Type::Float: {
            const double d = v.as_double();
            if (!std::isfinite(d)) {
                out += "null";  // JSON has no NaN or Infinity
            } else {
                // Shortest of 15..17 significant digits that reads back exactly.
                char buf[32];
                for (int precision = 15; precision <= 17; ++precision) {
                    std::snprintf(buf, sizeof buf, "%.*g", precision, d);
                    if (std::strtod(buf, nullptr) == d) {
                        break;
                    }
                }
                out += buf;
            }
            break;
        }
        case fa::Value::Type::String:
            json_escape(out, v.as_string());
            break;
        case fa::Value::Type::List: {
            out.push_back('[');
            bool first = true;
            for (const auto& item : v.as_list()) {
                if (!first) {
                    out.push_back(',');
                }
                first = false;
                json_write(out, item);
            }
            out.push_back(']');
            break;
        }
        case fa::Value::Type::Map: {
            out.push_back('{');
            bool first = true;
            for (const auto& [key, item] : v.as_map()) {
                if (!first) {
                    out.push_back(',');
                }
                first = false;
                json_escape(out, key);
                out.push_back(':');
                json_write(out, item);
            }
            out.push_back('}');
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Typed-array and JS array helpers
// ---------------------------------------------------------------------------

/// Copy `n` doubles out of wasm memory into a fresh Float64Array.
val float64_copy(const double* data, std::size_t n) {
    val out = val::global("Float64Array").new_(n);
    if (n > 0) {
        out.call<void>("set", typed_memory_view(n, data));
    }
    return out;
}

/// Copy `n` int32 values into a fresh Int32Array.
val int32_copy(const std::int32_t* data, std::size_t n) {
    val out = val::global("Int32Array").new_(n);
    if (n > 0) {
        out.call<void>("set", typed_memory_view(n, data));
    }
    return out;
}

val uint32_copy(const std::uint32_t* data, std::size_t n) {
    val out = val::global("Uint32Array").new_(n);
    if (n > 0) {
        out.call<void>("set", typed_memory_view(n, data));
    }
    return out;
}

/// A JS array or typed array to copy into the heap, prepared before anything
/// is allocated.
///
/// A typed array may be a view into this module's own memory (for example a
/// subarray of HEAPU8). An allocation that grows the memory detaches such a
/// view, so it is read by its heap address, which stays valid across growth.
/// A heap view of another element size is copied out of the heap first.
struct Source {
    val arr;
    std::uintptr_t heap_address{0};
    bool on_heap{false};
};

template <typename T>
Source prepare_source(const val& arr) {
    Source src{arr};
    const val buffer = arr["buffer"];
    if (buffer.isUndefined() || !buffer.strictlyEquals(val::module_property("HEAP8")["buffer"])) {
        return src;
    }
    if (arr["BYTES_PER_ELEMENT"].as<std::size_t>() == sizeof(T)) {
        src.on_heap = true;
        src.heap_address = arr["byteOffset"].as<std::uintptr_t>();
    } else {
        src.arr = arr.call<val>("slice");
    }
    return src;
}

/// Copies `n` elements into `dest`, allocated after `prepare_source`.
template <typename T>
void copy_in(const Source& src, T* dest, std::size_t n) {
    if (n == 0) {
        return;
    }
    if (src.on_heap) {
        std::memcpy(dest, reinterpret_cast<const void*>(src.heap_address), n * sizeof(T));
    } else {
        // The view on `dest` is taken after the allocation, so it is live.
        val(typed_memory_view(n, dest)).call<void>("set", src.arr);
    }
}

/// A fresh Uint8Array holding a copy of `bytes`.
val bytes_copy(const std::string& bytes) {
    val out = val::global("Uint8Array").new_(bytes.size());
    if (!bytes.empty()) {
        out.call<void>("set", typed_memory_view(bytes.size(),
                                                reinterpret_cast<const unsigned char*>(bytes.data())));
    }
    return out;
}

val string_list(const std::vector<std::string>& items) {
    val out = val::array();
    for (const auto& s : items) {
        out.call<void>("push", s);
    }
    return out;
}

std::size_t js_length(const val& arr) {
    return arr.isUndefined() || arr.isNull() ? 0 : arr["length"].as<std::size_t>();
}

std::vector<double> doubles_from(const val& arr) {
    const std::size_t n = js_length(arr);
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = arr[i].as<double>();
    }
    return out;
}

std::vector<int> ints_from(const val& arr) {
    const std::size_t n = js_length(arr);
    std::vector<int> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = arr[i].as<int>();
    }
    return out;
}

std::vector<std::size_t> indices_from(const val& arr) {
    const std::size_t n = js_length(arr);
    std::vector<std::size_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double d = arr[i].as<double>();
        if (!(d >= 0.0) || d != std::floor(d)) {
            throw std::invalid_argument("subset: indices must be non-negative integers");
        }
        out[i] = static_cast<std::size_t>(d);
    }
    return out;
}

std::vector<std::string> strings_from(const val& arr) {
    const std::size_t n = js_length(arr);
    std::vector<std::string> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = arr[i].as<std::string>();
    }
    return out;
}

std::array<bool, 3> pbc_from(const val& arr) {
    if (arr.isUndefined() || arr.isNull()) {
        return {false, false, false};
    }
    if (js_length(arr) != 3) {
        throw std::invalid_argument("pbc must have exactly 3 entries");
    }
    return {arr[0].as<bool>(), arr[1].as<bool>(), arr[2].as<bool>()};
}

fa::Mat3 cell_from(const val& arr) {
    const auto m = doubles_from(arr);
    if (m.size() != 9) {
        throw std::invalid_argument("cell must have 9 entries (row-major, rows are lattice vectors)");
    }
    fa::Mat3 out;
    for (std::size_t k = 0; k < 9; ++k) {
        out.m[k] = m[k];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Atoms
// ---------------------------------------------------------------------------

std::size_t atoms_length(const fa::Atoms& a) { return a.size(); }

val get_numbers(const fa::Atoms& a) { return int32_copy(a.numbers().data(), a.size()); }

val get_positions(const fa::Atoms& a) { return float64_copy(a.positions().data(), 3 * a.size()); }

val get_cell(const fa::Atoms& a) { return float64_copy(a.cell().matrix().m.data(), 9); }

val get_pbc(const fa::Atoms& a) {
    val out = val::array();
    for (const bool flag : a.pbc()) {
        out.call<void>("push", val(flag));
    }
    return out;
}

void set_positions_js(fa::Atoms& a, const val& positions) {
    guarded([&] { a.set_positions(doubles_from(positions)); });
}

void set_cell_js(fa::Atoms& a, const val& cell, bool scale_atoms) {
    guarded([&] { a.set_cell(cell_from(cell), scale_atoms); });
}

void set_pbc_js(fa::Atoms& a, const val& pbc) {
    guarded([&] { a.set_pbc(pbc_from(pbc)); });
}

val get_scaled_positions(const fa::Atoms& a, bool wrap) {
    return guarded([&] {
        const auto s = a.scaled_positions(wrap);
        return float64_copy(s.data(), s.size());
    });
}

val get_symbols(const fa::Atoms& a) { return string_list(a.symbols()); }

val get_labels(const fa::Atoms& a) { return string_list(a.labels()); }

/// Named per-atom array. Double and integer arrays are returned as Float64Array
/// (integers converted); string arrays as string[]. The built-in optional
/// arrays (masses, momenta, charges, tags) come first, then double, integer
/// and string arrays.
val get_array(const fa::Atoms& a, const std::string& name) {
    return guarded([&]() -> val {
        if (name == "masses" && a.has_masses()) {
            const auto m = a.masses();
            return float64_copy(m.data(), m.size());
        }
        if (name == "momenta" && a.has_momenta()) {
            const auto p = a.momenta();
            return float64_copy(p.data(), p.size());
        }
        if (name == "charges" && a.has_charges()) {
            const auto q = a.charges();
            return float64_copy(q.data(), q.size());
        }
        if (name == "tags" && a.has_tags()) {
            const auto t = a.tags();
            std::vector<double> converted(t.begin(), t.end());
            return float64_copy(converted.data(), converted.size());
        }
        if (a.has_array(name)) {
            const auto& arr = a.array(name);
            return float64_copy(arr.data.data(), arr.data.size());
        }
        if (a.has_int_array(name)) {
            const auto& arr = a.int_array(name);
            std::vector<double> converted(arr.data.begin(), arr.data.end());
            return float64_copy(converted.data(), converted.size());
        }
        if (a.has_string_array(name)) {
            return string_list(a.string_array(name));
        }
        throw std::out_of_range("no per-atom array named '" + name + "'");
    });
}

/// [{name, kind: "float" | "int" | "string", ncols}] for every per-atom array.
val array_names(const fa::Atoms& a) {
    val out = val::array();
    auto add = [&out](const std::string& name, const char* kind, std::size_t ncols) {
        val item = val::object();
        item.set("name", name);
        item.set("kind", std::string(kind));
        item.set("ncols", static_cast<double>(ncols));
        out.call<void>("push", item);
    };
    if (a.has_masses()) {
        add("masses", "float", 1);
    }
    if (a.has_momenta()) {
        add("momenta", "float", 3);
    }
    if (a.has_charges()) {
        add("charges", "float", 1);
    }
    if (a.has_tags()) {
        add("tags", "int", 1);
    }
    for (const auto& name : a.array_names()) {
        add(name, "float", a.array(name).ncols);
    }
    for (const auto& name : a.int_array_names()) {
        add(name, "int", a.int_array(name).ncols);
    }
    for (const auto& name : a.string_array_names()) {
        add(name, "string", 1);
    }
    return out;
}

std::string info_json(const fa::Atoms& a) {
    std::string out;
    json_write(out, a.info());
    return out;
}

fa::Atoms repeat_js(const fa::Atoms& a, int nx, int ny, int nz) {
    return guarded([&] { return a.repeat(nx, ny, nz); });
}

fa::Atoms subset_js(const fa::Atoms& a, const val& indices) {
    return guarded([&] { return a.subset(indices_from(indices)); });
}

void wrap_js(fa::Atoms& a) {
    guarded([&] { a.wrap(); });
}

fa::Atoms copy_js(const fa::Atoms& a) { return a; }

double volume_js(const fa::Atoms& a) { return a.volume(); }

// ---------------------------------------------------------------------------
// Module functions
// ---------------------------------------------------------------------------

val frames_to_js(std::vector<fa::Atoms> frames) {
    val out = val::array();
    for (auto& frame : frames) {
        out.call<void>("push", val(std::move(frame)));
    }
    return out;
}

val read_all_js(const std::string& text, const std::string& format, const std::string& options) {
    return guarded([&] { return frames_to_js(fa::io::read_all(text, format, parse_options(options))); });
}

fa::Atoms read_js(const std::string& text, const std::string& format, const std::string& options) {
    return guarded([&] { return fa::io::read(text, format, parse_options(options)); });
}

/// The bytes of a Uint8Array, copied once into a heap buffer this side owns
/// (freed on return, also on error). No UTF-16 string is made on either side.
std::string bytes_in(const val& bytes) {
    const Source src = prepare_source<unsigned char>(bytes);
    const std::size_t n = js_length(bytes);
    std::string buffer(n, '\0');
    copy_in(src, reinterpret_cast<unsigned char*>(buffer.data()), n);
    return buffer;
}

val read_all_bytes_js(const val& bytes, const std::string& format, const std::string& options) {
    return guarded([&] {
        const std::string text = bytes_in(bytes);
        return frames_to_js(fa::io::read_all(text, format, parse_options(options)));
    });
}

fa::Atoms read_bytes_js(const val& bytes, const std::string& format, const std::string& options) {
    return guarded([&] {
        const std::string text = bytes_in(bytes);
        return fa::io::read(text, format, parse_options(options));
    });
}

std::string write_js(const fa::Atoms& atoms, const std::string& format, const std::string& options) {
    return guarded([&] { return fa::io::write(atoms, format, parse_options(options)); });
}

std::string guess_format_js(const std::string& name, const std::string& head, bool final) {
    return guarded([&] { return fa::io::guess_format(name, head, final); });
}

/// Several frames as one text. `frames` is a JS array of Atoms handles; each
/// is copied into a std::vector before the call, so no JS code runs while the
/// C++ side is reading them.
std::string write_all_js(const val& frames, const std::string& format, const std::string& options) {
    return guarded([&] {
        const std::size_t n = js_length(frames);
        std::vector<fa::Atoms> list;
        list.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            list.push_back(frames[i].as<fa::Atoms>());
        }
        return fa::io::write_all(list, format, parse_options(options));
    });
}

bool can_write_frames_js(const std::string& format) { return fa::io::can_write_frames(format); }

val available_formats_js() { return string_list(fa::io::available_formats()); }

bool can_write_js(const std::string& format) { return fa::io::can_write(format); }

fa::Atoms from_arrays_js(const val& numbers, const val& positions, const val& cell, const val& pbc) {
    return guarded([&]() -> fa::Atoms {
        fa::Cell c;
        if (!cell.isUndefined() && !cell.isNull()) {
            c = fa::Cell(cell_from(cell), pbc_from(pbc));
        } else {
            c.set_pbc(pbc_from(pbc));
        }
        auto pos = doubles_from(positions);
        const bool by_symbol = js_length(numbers) > 0 && numbers[0].typeOf().as<std::string>() == "string";
        if (by_symbol) {
            return fa::Atoms(strings_from(numbers), std::move(pos), c);
        }
        return fa::Atoms(ints_from(numbers), std::move(pos), c);
    });
}

#ifdef FASTATOMS_WITH_NEIGHBORS
/// Neighbour pairs as an object holding only the requested keys
/// (letters of `quantities`, e.g. "ijSdD").
val neighbor_list_js(const fa::Atoms& atoms, double cutoff, bool full, const std::string& quantities) {
    return guarded([&] {
        fa::NeighborOptions options;
        options.cutoff = cutoff;
        options.full = full;
        options.sorted = true;
        const fa::NeighborPairs pairs = fa::neighbor_pairs(atoms, options);
        const std::size_t n = pairs.size();
        val out = val::object();
        for (const char q : quantities) {
            switch (q) {
                case 'i': out.set("i", int32_copy(pairs.i.data(), n)); break;
                case 'j': out.set("j", int32_copy(pairs.j.data(), n)); break;
                case 'S': out.set("S", int32_copy(pairs.S.data(), 3 * n)); break;
                case 'd': out.set("d", float64_copy(pairs.d.data(), n)); break;
                case 'D': out.set("D", float64_copy(pairs.D.data(), 3 * n)); break;
                default:
                    throw std::invalid_argument(std::string("unknown neighbour quantity '") + q +
                                                "' (use letters from i, j, S, d, D)");
            }
        }
        return out;
    });
}

/// Batched neighbour pairs (fastatoms/core/neighbor_batch.hpp). `kinds` is an
/// Int32Array of N, `pairKinds` an Int32Array of 2 per kind pair, `cutoffs` a
/// Float64Array of one per kind pair, `positions` a Float64Array of
/// n_frames * N * 3 and `cells` one of n_frames * 9, `skin` the Verlet skin.
/// Returns { offsets (Uint32Array, n_frames + 1), i, j, S (3 per pair), d,
/// rebuilds }.
val neighbor_batch_js(const val& kinds, const val& pbc, const val& pair_kinds, const val& cutoffs,
                      const val& positions, const val& cells, std::size_t n_frames, double skin) {
    return guarded([&] {
        const std::size_t n = js_length(kinds);
        const std::size_t np = js_length(cutoffs);
        if (js_length(pair_kinds) != 2 * np) {
            throw std::invalid_argument("neighborListBatch: pairKinds must hold 2 entries per cutoff");
        }
        if (js_length(positions) != 3 * n * n_frames) {
            throw std::invalid_argument("neighborListBatch: positions must hold n_frames * N * 3 values");
        }
        if (js_length(cells) != 9 * n_frames) {
            throw std::invalid_argument("neighborListBatch: cells must hold n_frames * 9 values");
        }
        // Every source is prepared before the first allocation, which could
        // grow the memory and detach a later input that is a heap view.
        const Source kind_src = prepare_source<std::int32_t>(kinds);
        const Source pair_src = prepare_source<std::int32_t>(pair_kinds);
        const Source cutoff_src = prepare_source<double>(cutoffs);
        const Source pos_src = prepare_source<double>(positions);
        const Source cell_src = prepare_source<double>(cells);
        std::vector<std::int32_t> kind_v(n);
        copy_in(kind_src, kind_v.data(), n);
        std::vector<std::int32_t> pair_v(2 * np);
        copy_in(pair_src, pair_v.data(), 2 * np);
        std::vector<double> cutoff_v(np);
        copy_in(cutoff_src, cutoff_v.data(), np);
        std::vector<double> pos_v(3 * n * n_frames);
        copy_in(pos_src, pos_v.data(), 3 * n * n_frames);
        std::vector<double> cell_v(9 * n_frames);
        copy_in(cell_src, cell_v.data(), 9 * n_frames);

        std::vector<fa::KindPair> pairs(np);
        for (std::size_t p = 0; p < np; ++p) {
            pairs[p] = {pair_v[2 * p], pair_v[2 * p + 1], cutoff_v[p]};
        }
        const fa::NeighborBatch batch = fa::neighbor_pairs_batch(kind_v, pbc_from(pbc), pairs,
                                                                 pos_v.data(), cell_v.data(), n_frames,
                                                                 skin);
        std::vector<std::uint32_t> offsets(batch.offsets.begin(), batch.offsets.end());
        const std::size_t m = batch.size();
        val out = val::object();
        out.set("offsets", uint32_copy(offsets.data(), offsets.size()));
        out.set("i", int32_copy(batch.i.data(), m));
        out.set("j", int32_copy(batch.j.data(), m));
        out.set("S", int32_copy(batch.S.data(), 3 * m));
        out.set("d", float64_copy(batch.d.data(), m));
        out.set("rebuilds", static_cast<double>(batch.rebuilds));
        return out;
    });
}

/// The atoms neighbor_list refuses per atom (fastatoms/core/neighbor_list.hpp),
/// as an Int32Array of sorted indices. Removing them lets neighborList run.
val far_atoms_js(const fa::Atoms& atoms, double cutoff) {
    return guarded([&] {
        const std::vector<std::size_t> far = fa::far_atoms(atoms.positions_data(), atoms.size(),
                                                           atoms.cell().matrix(), atoms.pbc(), cutoff);
        std::vector<std::int32_t> idx(far.begin(), far.end());
        return int32_copy(idx.data(), idx.size());
    });
}

/// The atoms neighbor_pairs_batch refuses per atom, frame by frame (the same
/// arguments as neighbor_batch_js, without the skin). Returns { offsets
/// (Uint32Array, n_frames + 1), indices (Int32Array, sorted within a frame) }.
val far_atoms_batch_js(const val& kinds, const val& pbc, const val& pair_kinds, const val& cutoffs,
                       const val& positions, const val& cells, std::size_t n_frames) {
    return guarded([&] {
        const std::size_t n = js_length(kinds);
        const std::size_t np = js_length(cutoffs);
        if (js_length(pair_kinds) != 2 * np) {
            throw std::invalid_argument("farAtomsBatch: pairKinds must hold 2 entries per cutoff");
        }
        if (js_length(positions) != 3 * n * n_frames) {
            throw std::invalid_argument("farAtomsBatch: positions must hold n_frames * N * 3 values");
        }
        if (js_length(cells) != 9 * n_frames) {
            throw std::invalid_argument("farAtomsBatch: cells must hold n_frames * 9 values");
        }
        const Source kind_src = prepare_source<std::int32_t>(kinds);
        const Source pair_src = prepare_source<std::int32_t>(pair_kinds);
        const Source cutoff_src = prepare_source<double>(cutoffs);
        const Source pos_src = prepare_source<double>(positions);
        const Source cell_src = prepare_source<double>(cells);
        std::vector<std::int32_t> kind_v(n);
        copy_in(kind_src, kind_v.data(), n);
        std::vector<std::int32_t> pair_v(2 * np);
        copy_in(pair_src, pair_v.data(), 2 * np);
        std::vector<double> cutoff_v(np);
        copy_in(cutoff_src, cutoff_v.data(), np);
        std::vector<double> pos_v(3 * n * n_frames);
        copy_in(pos_src, pos_v.data(), 3 * n * n_frames);
        std::vector<double> cell_v(9 * n_frames);
        copy_in(cell_src, cell_v.data(), 9 * n_frames);

        std::vector<fa::KindPair> pairs(np);
        for (std::size_t p = 0; p < np; ++p) {
            pairs[p] = {pair_v[2 * p], pair_v[2 * p + 1], cutoff_v[p]};
        }
        const fa::FarAtomsBatch batch =
            fa::far_atoms_batch(kind_v, pbc_from(pbc), pairs, pos_v.data(), cell_v.data(), n_frames);
        std::vector<std::uint32_t> offsets(batch.offsets.begin(), batch.offsets.end());
        val out = val::object();
        out.set("offsets", uint32_copy(offsets.data(), offsets.size()));
        out.set("indices", int32_copy(batch.indices.data(), batch.indices.size()));
        return out;
    });
}
#endif

// ---------------------------------------------------------------------------
// Symmetry (spglib). Compiled only with FASTATOMS_WITH_SYMMETRY; hasSymmetry()
// is always bound so JS can tell the two builds apart.
// ---------------------------------------------------------------------------

bool has_symmetry_js() {
#ifdef FASTATOMS_WITH_SYMMETRY
    return true;
#else
    return false;
#endif
}

#ifdef FASTATOMS_WITH_SYMMETRY
namespace sym = fa::symmetry;

val flat_vec3_copy(const std::vector<fa::Vec3>& points) {
    std::vector<double> flat;
    flat.reserve(3 * points.size());
    for (const auto& p : points) {
        flat.push_back(p.x);
        flat.push_back(p.y);
        flat.push_back(p.z);
    }
    return float64_copy(flat.data(), flat.size());
}

/// Dataset as a plain object with camelCase fields. Per-atom arrays are one
/// entry per input atom; lattices are row-major 3x3 with rows as vectors.
val dataset_js(const fa::Atoms& atoms, double symprec, double angle_tolerance, bool use_labels) {
    return guarded([&]() -> val {
        const sym::SymmetryDataset d =
            sym::get_symmetry_dataset(atoms, symprec, angle_tolerance, use_labels);

        std::vector<std::int32_t> rotations;
        rotations.reserve(9 * d.rotations.size());
        for (const auto& r : d.rotations) {
            for (const auto& row : r) {
                for (const int v : row) {
                    rotations.push_back(v);
                }
            }
        }

        std::vector<std::string> wyckoffs;
        wyckoffs.reserve(d.wyckoffs.size());
        for (const char c : d.wyckoffs) {
            wyckoffs.emplace_back(1, c);
        }

        val out = val::object();
        out.set("number", d.number);
        out.set("international", d.international);
        out.set("hall", d.hall);
        out.set("hallNumber", d.hall_number);
        out.set("choice", d.choice);
        out.set("pointgroup", d.pointgroup.symbol);
        out.set("rotations", int32_copy(rotations.data(), rotations.size()));
        out.set("translations", flat_vec3_copy(d.translations));
        out.set("wyckoffs", string_list(wyckoffs));
        out.set("siteSymmetrySymbols", string_list(d.site_symmetry_symbols));
        out.set("equivalentAtoms", int32_copy(d.equivalent_atoms.data(), d.equivalent_atoms.size()));
        out.set("crystallographicOrbits",
                int32_copy(d.crystallographic_orbits.data(), d.crystallographic_orbits.size()));
        out.set("stdLattice", float64_copy(d.std_lattice.m.data(), 9));
        out.set("stdTypes", int32_copy(d.std_types.data(), d.std_types.size()));
        out.set("stdPositions", flat_vec3_copy(d.std_positions));
        out.set("transformationMatrix", float64_copy(d.transformation_matrix.m.data(), 9));
        out.set("originShift", float64_copy(&d.origin_shift.x, 3));
        out.set("primitiveLattice", float64_copy(d.primitive_lattice.m.data(), 9));
        out.set("mappingToPrimitive",
                int32_copy(d.mapping_to_primitive.data(), d.mapping_to_primitive.size()));
        out.set("stdMappingToPrimitive",
                int32_copy(d.std_mapping_to_primitive.data(), d.std_mapping_to_primitive.size()));
        return out;
    });
}

fa::Atoms standardize_js(const fa::Atoms& atoms, bool to_primitive, bool no_idealize, double symprec,
                         double angle_tolerance, bool use_labels) {
    return guarded([&] {
        return sym::standardize_cell(atoms, to_primitive, no_idealize, symprec, angle_tolerance,
                                     use_labels);
    });
}

fa::Atoms find_primitive_js(const fa::Atoms& atoms, double symprec, double angle_tolerance,
                            bool use_labels) {
    return guarded([&] {
        return sym::find_primitive(atoms, symprec, angle_tolerance, use_labels);
    });
}

fa::Atoms niggli_reduce_js(const fa::Atoms& atoms, double symprec) {
    return guarded([&] { return sym::niggli_reduce(atoms, symprec); });
}
#endif

// ---------------------------------------------------------------------------
// Frame scanner (io::scan). JS pushes bytes and gets the frame refs back as one
// Float64Array, seven numbers per frame:
//   [number, start, end, timestep | NaN, header start | -1, header end | -1, first line]
// Offsets are byte offsets from the start of the input (a BOM included).
// ---------------------------------------------------------------------------

/// The input bytes of a push. It grows by doubling, and its new storage is not
/// zero-filled: a std::vector resize would fill it on every growth.
class InputBuffer {
public:
    /// Storage for at least `n` bytes. Growing it may grow the wasm memory.
    unsigned char* reserve(std::size_t n) {
        if (n > capacity_) {
            const std::size_t next = std::max(n, 2 * capacity_);
            data_.reset(new unsigned char[next]);  // default-initialised: not zero-filled
            capacity_ = next;
        }
        return data_.get();
    }

    [[nodiscard]] const unsigned char* data() const noexcept { return data_.get(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

private:
    std::unique_ptr<unsigned char[]> data_;
    std::size_t capacity_{0};
};

/// A scanner for JS. The constructor does not throw: a failed start records
/// its error, and the TS layer raises it right after the `new`. A scanner
/// that did not start fails every call.
class JsScanner {
public:
    JsScanner(std::string format, const val& cursor) {
        guarded([&] {
            if (cursor.isUndefined() || cursor.isNull()) {
                stream_ = std::make_unique<fa::io::scan::Stream>(format);
                return;
            }
            const std::string bytes = bytes_in(cursor);
            fa::io::scan::Cursor resume;
            fa::io::scan::ScanError err;
            if (!fa::io::scan::Cursor::from_bytes(bytes, resume, err)) {
                throw fa::io::FormatError("scan: " + err.text);
            }
            stream_ = std::make_unique<fa::io::scan::Stream>(format, &resume);
        });
    }

    /// Heap address of an input buffer of at least `n` bytes. Growing it may
    /// grow the wasm memory, so JS fetches its heap view after this call.
    std::uintptr_t input_buffer(std::size_t n) {
        return guarded([&]() -> std::uintptr_t {
            return reinterpret_cast<std::uintptr_t>(input_.reserve(n));
        });
    }

    /// Pushes the first `n` bytes of the input buffer (written by JS).
    val push_input(std::size_t n, bool final) {
        return guarded([&]() -> val {
            if (n > input_.capacity()) {
                throw std::invalid_argument("scan: push length is larger than the input buffer");
            }
            return push_view(std::string_view(reinterpret_cast<const char*>(input_.data()), n), final);
        });
    }

    /// Pushes a Uint8Array. A view on the wasm heap is read by address, so it is
    /// safe when the input buffer grows (prepare_source / copy_in). A view over
    /// the scanner's own input buffer is refused: refilling the buffer would
    /// overwrite the bytes being read, so the caller pushes a copy.
    val push_bytes(const val& chunk, bool final) {
        return guarded([&]() -> val {
            const Source src = prepare_source<unsigned char>(chunk);
            const std::size_t n = js_length(chunk);
            if (src.on_heap && n > 0) {
                const std::uintptr_t own = reinterpret_cast<std::uintptr_t>(input_.data());
                const std::uintptr_t begin = src.heap_address;
                if (begin < own + input_.capacity() && own < begin + n) {
                    throw std::invalid_argument(
                        "scan: pushBytes was given a view on the scanner's own input buffer; push a copy");
                }
            }
            copy_in(src, input_.reserve(n), n);
            return push_view(std::string_view(reinterpret_cast<const char*>(input_.data()), n), final);
        });
    }

    /// The outcome of the final push: { droppedTail, frames }.
    val end() {
        return guarded([&]() -> val {
            if (!stream_) {
                throw std::logic_error("scan: the scanner did not start");
            }
            const fa::io::scan::ScanEnd outcome = stream_->end();
            val out = val::object();
            out.set("droppedTail", outcome.dropped_tail);
            out.set("frames", static_cast<double>(outcome.frames));
            return out;
        });
    }

    val get_cursor() {
        return guarded([&]() -> val {
            if (!stream_) {
                throw std::logic_error("scan: the scanner did not start");
            }
            return bytes_copy(stream_->cursor().to_bytes());
        });
    }

private:
    val push_view(std::string_view bytes, bool final) {
        if (!stream_) {
            record_error("scan: the scanner did not start");
            return val();
        }
        std::vector<fa::io::scan::FrameRef> refs;
        fa::io::scan::ScanError err;
        if (!stream_->push(bytes, final, refs, err)) {
            record_scan_error(err.text, err.frame, err.line);
            return float64_copy(nullptr, 0);
        }
        constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> flat;
        flat.reserve(7 * refs.size());
        for (const fa::io::scan::FrameRef& r : refs) {
            flat.push_back(static_cast<double>(r.number));
            flat.push_back(static_cast<double>(r.span.start));
            flat.push_back(static_cast<double>(r.span.end));
            flat.push_back(r.has_timestep ? static_cast<double>(r.timestep) : kNaN);
            flat.push_back(r.has_header ? static_cast<double>(r.header.start) : -1.0);
            flat.push_back(r.has_header ? static_cast<double>(r.header.end) : -1.0);
            flat.push_back(static_cast<double>(r.first_line));
        }
        return float64_copy(flat.data(), flat.size());
    }

    std::unique_ptr<fa::io::scan::Stream> stream_;
    InputBuffer input_;
};

/// The layout of the input from its first bytes (io::scan::sniff): "lammps-dump",
/// "extxyz", "xdatcar", "undecided" or "none".
std::string sniff_js(const val& bytes, bool final) {
    return guarded([&] {
        const std::string text = bytes_in(bytes);
        return std::string(fa::io::scan::sniff(text, final));
    });
}

/// An integer of a ref row (an offset, a count or a line): an integer in [0, 2^53].
/// Anything else is refused before the cast, where NaN, a negative value or a value
/// out of range would be undefined behaviour.
std::uint64_t row_integer(double v, const char* what) {
    if (!(v >= 0 && v <= 9007199254740992.0) || std::floor(v) != v) {
        throw std::invalid_argument(std::string("scan: frame_text: ") + what +
                                    " must be an integer in [0, 2**53]");
    }
    return static_cast<std::uint64_t>(v);
}

/// A ref from its seven numbers, as a push gives them (see JsScanner::push). Every value is
/// checked first.
fa::io::scan::FrameRef frame_ref_from_row(const std::array<double, 7>& row) {
    fa::io::scan::FrameRef r;
    const std::uint64_t number = row_integer(row[0], "the frame number");
    if (number > 0xFFFFFFFFull) {
        throw std::invalid_argument("scan: frame_text: the frame number is more than 32 bits");
    }
    r.number = static_cast<std::uint32_t>(number);
    r.span = fa::io::scan::Span{row_integer(row[1], "the frame start"), row_integer(row[2], "the frame end")};
    if (!std::isnan(row[3])) {
        r.has_timestep = true;
        r.timestep = row[3];
    }
    if (row[4] != -1.0) {
        r.has_header = true;
        r.header = fa::io::scan::Span{row_integer(row[4], "the header start"), row_integer(row[5], "the header end")};
    }
    r.first_line = row_integer(row[6], "the first line");
    return r;
}

/// The bytes of two JS arrays, one after the other. Both sources are prepared before the
/// string is allocated, and the copy follows: an allocation may grow the heap, and a view of
/// the heap must be read by its address, not through a view taken before it (see
/// prepare_source). Callers take every slice before this call.
std::string bytes_of_two(const val& first, const val& second) {
    const Source a = prepare_source<unsigned char>(first);
    const Source b = prepare_source<unsigned char>(second);
    const std::size_t na = js_length(first);
    const std::size_t nb = js_length(second);
    std::string buffer(na + nb, '\0');
    copy_in(a, reinterpret_cast<unsigned char*>(buffer.data()), na);
    copy_in(b, reinterpret_cast<unsigned char*>(buffer.data()) + na, nb);
    return buffer;
}

/// The canonical text of one frame (io::scan::frame_text). `ref` is seven numbers, as
/// a push gives them (see JsScanner::push). Only the frame's bytes and its header's are
/// copied out of `bytes`, so a frame costs its own size, not the input's.
std::string frame_text_js(const val& bytes, const val& ref, const std::string& format) {
    return guarded([&] {
        // The ref is read into a fixed array: nothing is allocated on the heap before the
        // slices of `bytes` are taken.
        if (js_length(ref) != 7) {
            throw std::invalid_argument("scan: frame_text: a ref is seven numbers");
        }
        std::array<double, 7> row{};
        for (std::size_t i = 0; i < row.size(); ++i) {
            row[i] = ref[i].as<double>();
        }
        const fa::io::scan::FrameRef r = frame_ref_from_row(row);
        const fa::io::scan::Span s = r.span;
        const fa::io::scan::Span h = r.header;
        const std::uint64_t n = js_length(bytes);
        if (r.has_header && h.start <= h.end && h.end <= s.start && s.start <= s.end && s.end <= n) {
            // The header lies before the frame: the two pieces are sliced, and then copied one
            // after the other, and the offsets are moved to match.
            fa::io::scan::FrameRef moved = r;
            moved.header = fa::io::scan::Span{0, h.end - h.start};
            moved.span = fa::io::scan::Span{h.end - h.start, h.end - h.start + (s.end - s.start)};
            const val head = bytes.call<val>("slice", static_cast<double>(h.start), static_cast<double>(h.end));
            const val frame = bytes.call<val>("slice", static_cast<double>(s.start), static_cast<double>(s.end));
            return fa::io::scan::frame_text(bytes_of_two(head, frame), moved, format);
        }
        // Otherwise one piece covers both ranges, and the offsets are moved to its start.
        std::uint64_t lo = std::min(s.start, s.end);
        std::uint64_t hi = std::max(s.start, s.end);
        if (r.has_header) {
            lo = std::min({lo, h.start, h.end});
            hi = std::max({hi, h.start, h.end});
        }
        if (hi > n) {
            // Outside the input: the whole input is checked, as frame_text checks it.
            return fa::io::scan::frame_text(bytes_in(bytes), r, format);
        }
        fa::io::scan::FrameRef moved = r;
        moved.span = fa::io::scan::Span{s.start - lo, s.end - lo};
        if (r.has_header) {
            moved.header = fa::io::scan::Span{h.start - lo, h.end - lo};
        }
        const val part = bytes.call<val>("slice", static_cast<double>(lo), static_cast<double>(hi));
        return fa::io::scan::frame_text(bytes_of_two(part, part.call<val>("slice", 0.0, 0.0)), moved, format);
    });
}

}  // namespace

EMSCRIPTEN_BINDINGS(fastatoms) {
    class_<fa::Atoms>("Atoms")
        .property("length", &atoms_length)
        .function("getNumbers", &get_numbers)
        .function("getPositions", &get_positions)
        .function("setPositions", &set_positions_js)
        .function("getCell", &get_cell)
        .function("setCell", &set_cell_js)
        .function("getPbc", &get_pbc)
        .function("setPbc", &set_pbc_js)
        .function("getScaledPositions", &get_scaled_positions)
        .function("getSymbols", &get_symbols)
        .function("getLabels", &get_labels)
        .function("getArray", &get_array)
        .function("arrayNames", &array_names)
        .function("getInfoJSON", &info_json)
        .function("repeat", &repeat_js)
        .function("subset", &subset_js)
        .function("wrap", &wrap_js)
        .function("copy", &copy_js)
        .function("volume", &volume_js);

    function("readAll", &read_all_js);
    function("read", &read_js);
    function("readAllBytes", &read_all_bytes_js);
    function("readBytes", &read_bytes_js);
    function("write", &write_js);
    function("guessFormat", &guess_format_js);
    function("availableFormats", &available_formats_js);
    function("canWrite", &can_write_js);
    function("canWriteFrames", &can_write_frames_js);
    function("writeAll", &write_all_js);
    function("takeError", &take_error);
    function("takeErrorFrame", &take_error_frame);
    function("takeErrorLine", &take_error_line);
    class_<JsScanner>("Scanner")
        .constructor<std::string, val>()
        .function("inputBuffer", &JsScanner::input_buffer)
        .function("pushInput", &JsScanner::push_input)
        .function("pushBytes", &JsScanner::push_bytes)
        .function("end", &JsScanner::end)
        .function("getCursor", &JsScanner::get_cursor);
    function("sniff", &sniff_js);
    function("frameText", &frame_text_js);
    function("fromArrays", &from_arrays_js);
#ifdef FASTATOMS_WITH_NEIGHBORS
    function("neighborList", &neighbor_list_js);
    function("neighborListBatch", &neighbor_batch_js);
    function("farAtoms", &far_atoms_js);
    function("farAtomsBatch", &far_atoms_batch_js);
#endif
    function("hasSymmetry", &has_symmetry_js);
#ifdef FASTATOMS_WITH_SYMMETRY
    function("getSymmetryDataset", &dataset_js);
    function("standardizeCell", &standardize_js);
    function("findPrimitive", &find_primitive_js);
    function("niggliReduce", &niggli_reduce_js);
#endif
}
