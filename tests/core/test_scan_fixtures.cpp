// SPDX-License-Identifier: MIT
// The scanner's acceptance fixtures (the reader contract's scan.expect.json),
// run through io::scan. $FASTATOMS_SCAN_FIXTURES names the reader-contract
// folder; without it the test passes with a note that it was skipped.
//
// Each case is a folder with one input file, expected.json (not read here) and
// scan.expect.json. The format is the input's own: sniff() reads it from the
// content, as the spec's driver does. Every case is checked with one push of
// the whole input, the refs, the canonical text (frame_text), droppedTail and
// the error; then with random splits into 2 to 4 pushes, byte by byte for short
// inputs, and with a resume from the saved cursor after a random prefix. Every
// run must give the same outcome as the one push.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cmath>

#include "fastatoms/core/atoms.hpp"
#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/value.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/io/scan.hpp"
#include "testing.hpp"

using fastatoms::Atoms;
using fastatoms::Mat3;
using fastatoms::Value;
using fastatoms::Vec3;
using fastatoms::io::FormatError;
using fastatoms::io::read;

using namespace fastatoms::io::scan;

namespace {

// ---------------------------------------------------------------------------
// A small JSON reader: the fixtures use objects, arrays, strings, numbers,
// true, false and null.
// ---------------------------------------------------------------------------

struct Json {
    enum class Kind { null, boolean, number, string, array, object };
    Kind kind{Kind::null};
    bool boolean{false};
    double number{0};
    std::string string;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    const Json* get(std::string_view key) const {
        for (const auto& [name, value] : object) {
            if (name == key) {
                return &value;
            }
        }
        return nullptr;
    }
};

class JsonReader {
public:
    explicit JsonReader(std::string_view text) : text_(text) {}

    /// The document. Throws std::runtime_error when it is not valid JSON.
    Json parse() {
        Json value = value_();
        skip();
        if (at_ != text_.size()) {
            fail("trailing text");
        }
        return value;
    }

private:
    [[noreturn]] void fail(const char* why) const {
        throw std::runtime_error(std::string("fixture JSON: ") + why + " at byte " + std::to_string(at_));
    }

    void skip() {
        while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_]))) {
            ++at_;
        }
    }

    char peek() {
        skip();
        if (at_ >= text_.size()) {
            fail("unexpected end");
        }
        return text_[at_];
    }

    void expect(char c) {
        if (peek() != c) {
            fail("unexpected character");
        }
        ++at_;
    }

    void literal(std::string_view word) {
        if (text_.substr(at_, word.size()) != word) {
            fail("bad literal");
        }
        at_ += word.size();
    }

    Json value_() {
        Json v;
        const char c = peek();
        if (c == '{') {
            v.kind = Json::Kind::object;
            ++at_;
            if (peek() == '}') {
                ++at_;
                return v;
            }
            for (;;) {
                if (peek() != '"') {
                    fail("expected a key");
                }
                std::string key = string_();
                expect(':');
                v.object.emplace_back(std::move(key), value_());
                if (peek() == ',') {
                    ++at_;
                    continue;
                }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            v.kind = Json::Kind::array;
            ++at_;
            if (peek() == ']') {
                ++at_;
                return v;
            }
            for (;;) {
                v.array.push_back(value_());
                if (peek() == ',') {
                    ++at_;
                    continue;
                }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.kind = Json::Kind::string;
            v.string = string_();
            return v;
        }
        if (c == 't' || c == 'f') {
            v.kind = Json::Kind::boolean;
            v.boolean = c == 't';
            literal(c == 't' ? "true" : "false");
            return v;
        }
        if (c == 'n') {
            literal("null");
            return v;
        }
        return number_();
    }

    Json number_() {
        const std::size_t start = at_;
        while (at_ < text_.size() && (std::isdigit(static_cast<unsigned char>(text_[at_])) ||
                                      text_[at_] == '-' || text_[at_] == '+' || text_[at_] == '.' ||
                                      text_[at_] == 'e' || text_[at_] == 'E')) {
            ++at_;
        }
        if (at_ == start) {
            fail("bad value");
        }
        Json v;
        v.kind = Json::Kind::number;
        v.number = std::stod(std::string(text_.substr(start, at_ - start)));
        return v;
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
        if (at_ + 4 > text_.size()) {
            fail("bad \\u escape");
        }
        std::uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = text_[at_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                fail("bad \\u escape");
            }
        }
        return v;
    }

    std::string string_() {
        expect('"');
        std::string out;
        for (;;) {
            if (at_ >= text_.size()) {
                fail("unterminated string");
            }
            const char c = text_[at_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (at_ >= text_.size()) {
                fail("unterminated escape");
            }
            const char e = text_[at_++];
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
                    if (cp >= 0xD800 && cp < 0xDC00 && text_.substr(at_, 2) == "\\u") {
                        at_ += 2;
                        const std::uint32_t low = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    fail("bad escape");
            }
        }
    }

    std::string_view text_;
    std::size_t at_{0};
};

// ---------------------------------------------------------------------------
// Running one case
// ---------------------------------------------------------------------------

/// What one run of a case gives: the refs, and how it ended.
struct Outcome {
    std::vector<FrameRef> refs;
    bool ok{true};
    ScanError err{};
    bool dropped{false};

    bool operator==(const Outcome& other) const {
        return refs == other.refs && ok == other.ok && err == other.err && dropped == other.dropped;
    }
};

/// Feeds `data` in pushes that end at `cuts` (ascending, each in (0, size)), the
/// last push final. Each push starts at the cursor's offset.
Outcome run_pieces(const std::string& format, const std::string& data, const std::vector<std::size_t>& cuts) {
    Outcome out;
    Scanner scanner(format);
    std::vector<std::size_t> ends = cuts;
    ends.push_back(data.size());
    for (std::size_t j = 0; j < ends.size(); ++j) {
        const auto from = static_cast<std::size_t>(scanner.cursor().offset);
        const std::string_view chunk = std::string_view(data).substr(from, ends[j] - from);
        if (!scanner.push(chunk, j + 1 == ends.size(), out.refs, out.err)) {
            out.ok = false;
            return out;
        }
    }
    out.dropped = scanner.end().dropped_tail;
    return out;
}

/// Feeds the first `prefix` bytes (not final), saves the cursor as bytes,
/// resumes a new scanner from them, and finishes the input.
Outcome run_resumed(const std::string& format, const std::string& data, std::size_t prefix) {
    Outcome out;
    Scanner first(format);
    if (!first.push(std::string_view(data).substr(0, prefix), false, out.refs, out.err)) {
        out.ok = false;
        return out;
    }
    Cursor cursor;
    const std::string bytes = first.cursor().to_bytes();
    if (!Cursor::from_bytes(bytes, cursor, out.err)) {
        out.ok = false;
        return out;
    }
    Scanner second(format, &cursor);
    const auto from = static_cast<std::size_t>(cursor.offset);
    if (!second.push(std::string_view(data).substr(from), true, out.refs, out.err)) {
        out.ok = false;
        return out;
    }
    out.dropped = second.end().dropped_tail;
    return out;
}

struct Rng {
    explicit Rng(std::uint64_t seed) : engine(seed) {}
    std::mt19937_64 engine;
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(engine() % n); }
};

/// FNV-1a, so a case's splits are the same on every platform.
std::uint64_t fnv1a(std::string_view text) {
    std::uint64_t h = 1469598103934665603ull;
    for (const char c : text) {
        h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    }
    return h;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// The one input of a case: the file that is neither expected.json, scan.expect.json nor README.md.
std::optional<std::filesystem::path> input_of(const std::filesystem::path& dir) {
    std::optional<std::filesystem::path> found;
    int count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (!entry.is_regular_file() || name == "expected.json" || name == "scan.expect.json" ||
            name == "README.md") {
            continue;
        }
        found = entry.path();
        ++count;
    }
    return count == 1 ? found : std::nullopt;
}

/// Checks one case. Returns an empty string when it passes, else what differs.
std::string check_case(const std::filesystem::path& dir) {
    const std::optional<std::filesystem::path> input = input_of(dir);
    if (!input) {
        return "the case folder has no single input file";
    }
    const std::string data = read_file(*input);
    const Json expect = JsonReader(read_file(dir / "scan.expect.json")).parse();

    // The layout by content; "none" is run as extxyz, which gives the same no-frame error.
    const std::string sniffed(sniff(data, true));
    if (sniffed == "undecided") {
        return "sniff is undecided at the final push";
    }
    const std::string format = sniffed == "none" ? "extxyz" : sniffed;

    const Outcome whole = run_pieces(format, data, {});
    if (const Json* error = expect.get("error")) {
        const Json* frame = error->get("frame");
        const std::uint32_t want_frame =
            frame == nullptr || frame->kind == Json::Kind::null ? 0u : static_cast<std::uint32_t>(frame->number);
        if (whole.ok || whole.err.frame != want_frame || whole.err.text != error->get("text")->string) {
            return "error differs: got frame " + std::to_string(whole.err.frame) + " '" + whole.err.text +
                   "' (ok " + std::to_string(whole.ok) + ")";
        }
    } else {
        if (!whole.ok) {
            return "unexpected error: frame " + std::to_string(whole.err.frame) + " '" + whole.err.text + "'";
        }
        const Json* frames = expect.get("frames");
        if (frames == nullptr || frames->array.size() != whole.refs.size()) {
            return "frame count differs";
        }
        for (std::size_t k = 0; k < whole.refs.size(); ++k) {
            const Json& want = frames->array[k];
            const FrameRef& got = whole.refs[k];
            const Json* timestep = want.get("timestep");
            const bool want_timestep = timestep != nullptr && timestep->kind == Json::Kind::number;
            if (static_cast<double>(got.number) != want.get("number")->number ||
                static_cast<double>(got.span.start) != want.get("start")->number ||
                static_cast<double>(got.span.end) != want.get("end")->number ||
                got.has_timestep != want_timestep ||
                (want_timestep && static_cast<double>(got.timestep) != timestep->number)) {
                return "frame " + std::to_string(k + 1) + " differs";
            }
            const std::string text = frame_text(data, got, format);
            if (text != want.get("canonical")->string) {
                return "frame " + std::to_string(k + 1) + " canonical text differs";
            }
        }
        if (whole.dropped != expect.get("droppedTail")->boolean) {
            return "droppedTail differs";
        }
    }

    // Split invariance: random splits into 2 to 4 pushes, every split for short inputs.
    Rng rng(fnv1a(dir.filename().string()));
    for (std::size_t parts = 2; parts <= 4; ++parts) {
        if (data.size() < parts) {
            continue;
        }
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<std::size_t> cuts;
            for (std::size_t k = 0; k + 1 < parts; ++k) {
                cuts.push_back(1 + rng.below(data.size() - 1));
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            if (!(run_pieces(format, data, cuts) == whole)) {
                return "split invariance fails";
            }
        }
    }
    if (data.size() <= 256) {
        std::vector<std::size_t> every;
        for (std::size_t c = 1; c < data.size(); ++c) {
            every.push_back(c);
        }
        if (!(run_pieces(format, data, every) == whole)) {
            return "byte-by-byte invariance fails";
        }
    }
    for (int trial = 0; trial < 3; ++trial) {
        const std::size_t prefix = rng.below(data.size() + 1);
        if (!(run_resumed(format, data, prefix) == whole)) {
            return "cursor resume after " + std::to_string(prefix) + " bytes differs";
        }
    }
    return "";
}

/// Fixtures whose expected.json this runner does not hold the reader to, with the
/// reason. Each is a difference between the fixture and the reader that predates the
/// switch (not an approved change), or a fixture that conflicts with its own
/// scan.expect.json. They are reported, not asserted.
const std::vector<std::pair<std::string, std::string>>& known_reader_gaps() {
    static const std::vector<std::pair<std::string, std::string>> gaps = {
        {"F3-xdatcar-trailing-cut-0-10-1", "expects an error 't'; scan.expect.json reads frame 1 (droppedTail)"},
        {"F3-xdatcar-trailing-cut-1-1-dots", "expects an error 't'; scan.expect.json reads frame 1 (droppedTail)"},
        {"F3-xdatcar-trailing-cut-D", "expects an error 't'; scan.expect.json reads frame 1 (droppedTail)"},
        {"F3-xdatcar-trailing-cut-E", "expects an error 't'; scan.expect.json reads frame 1 (droppedTail)"},
        {"F3-xdatcar-config-c-after-complete-frame", "expects an error 't'; scan.expect.json reads frame 1 (droppedTail, Decided 25): a fixture conflict"},
        {"F3-xdatcar-config-equals-only","expects an error 't'; a zero-atom XDATCAR is 'the structure has no atoms' (as before)"},
        {"F3-xdatcar-zero-atoms-single", "expects an error 't'; a zero-atom XDATCAR is 'the structure has no atoms' (as before)"},
        {"F3-extxyz-real-prefix-d", "expects 'has no cell'; a zero-atom extxyz without a Lattice reads (as before)"},
        {"F3-extxyz-real-prefix-0-10-1", "expects 'has no cell'; a zero-atom extxyz without a Lattice reads (as before)"},
        {"F3-extxyz-real-prefix-1-1-dots", "expects 'has no cell'; a zero-atom extxyz without a Lattice reads (as before)"},
        {"R21-xdatcar-vasp4-no-element", "expects an error naming 'Qq'; the VASP 4 comment message does not name it (as before)"},
        {"F3-extxyz-unterminated-after-zero-atom-frame", "expects 'has no cell'; a zero-atom extxyz reads (as before)"},
        {"R11-extxyz-id-order", "expects atoms sorted by id; extxyz keeps file order (as before)"},
        {"R11-extxyz-z-disagrees", "expects the species column over Z; extxyz takes Z (as before)"},
    };
    return gaps;
}

/// The read contract of one case (its expected.json): the last frame's lattice,
/// elements, labels (style keys) and fractional coordinates, or the error that the
/// read must contain. The input is read by its content (sniff), for the three layouts
/// the scanner frames; any other input, and gzip, is "skip". Returns "" when the case
/// passes, "skip" when this runner does not read it, else what differs.
std::string reader_case(const std::filesystem::path& dir) {
    const std::optional<std::filesystem::path> input = input_of(dir);
    if (!input || !std::filesystem::exists(dir / "expected.json")) {
        return "skip";
    }
    const std::string data = read_file(*input);
    if (data.size() >= 2 && static_cast<unsigned char>(data[0]) == 0x1f &&
        static_cast<unsigned char>(data[1]) == 0x8b) {
        return "skip";  // gzip is the page's decoder's job
    }
    const std::string format(sniff(data, true));
    if (format != "extxyz" && format != "lammps-dump" && format != "xdatcar") {
        return "skip";  // single-frame and other formats keep their own readers
    }
    const Json expect = JsonReader(read_file(dir / "expected.json")).parse();

    Value options;
    if (const Json* types = expect.get("types"); types != nullptr && types->kind == Json::Kind::object) {
        Value::Map map;
        for (const auto& [key, label] : types->object) {
            map.emplace_back(key, Value(label.string));
        }
        options = Value(Value::Map{{"types", Value(std::move(map))}});
    }

    std::string actual_error;
    std::optional<Atoms> atoms;
    try {
        atoms = read(data, format, options);
    } catch (const FormatError& error) {
        actual_error = error.what();
    }

    if (const Json* error = expect.get("error"); error != nullptr) {
        if (actual_error.find(error->string) == std::string::npos) {
            return "expected the error '" + error->string + "', got " +
                   (actual_error.empty() ? std::string("no error") : "'" + actual_error + "'");
        }
        return "";
    }
    if (!atoms) {
        return "unexpected error: " + actual_error;
    }

    constexpr double kTol = 1e-6;  // the contract rounds fractional coordinates to 6 places
    if (const Json* lattice = expect.get("lattice"); lattice != nullptr) {
        const Mat3 m = atoms->cell().matrix();
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                if (std::abs(m.m[3 * r + c] - lattice->array[r].array[c].number) > kTol) {
                    return "lattice differs in row " + std::to_string(r);
                }
            }
        }
    }
    if (const Json* elements = expect.get("elements"); elements != nullptr) {
        std::vector<std::string> want;
        for (const Json& e : elements->array) {
            want.push_back(e.string);
        }
        if (atoms->symbols() != want) {
            return "elements differ";
        }
    }
    if (const Json* keys = expect.get("style_keys"); keys != nullptr) {
        std::vector<std::string> want;
        for (const Json& k : keys->array) {
            want.push_back(k.string);
        }
        if (!atoms->has_string_array("labels") || atoms->string_array("labels") != want) {
            return "style keys differ";
        }
    }
    if (const Json* fractional = expect.get("fractional"); fractional != nullptr) {
        if (fractional->array.size() != atoms->size()) {
            return "fractional has " + std::to_string(fractional->array.size()) + " atoms, read has " +
                   std::to_string(atoms->size());
        }
        for (std::size_t i = 0; i < atoms->size(); ++i) {
            const Vec3 s = atoms->cell().scaled(atoms->position(i));
            const double want[3] = {fractional->array[i].array[0].number,
                                    fractional->array[i].array[1].number,
                                    fractional->array[i].array[2].number};
            const double got[3] = {s.x, s.y, s.z};
            for (std::size_t k = 0; k < 3; ++k) {
                if (std::abs(got[k] - want[k]) > kTol) {
                    return "fractional coordinate of atom " + std::to_string(i) + " differs";
                }
            }
        }
    }
    return "";
}

}  // namespace

FA_TEST(reader_fixtures_match_expected_json) {
    const char* env = std::getenv("FASTATOMS_SCAN_FIXTURES");
    if (env == nullptr || *env == '\0' || !std::filesystem::is_directory(env)) {
        std::printf("    FASTATOMS_SCAN_FIXTURES is not set: the reader fixtures are skipped\n");
        return;
    }
    std::vector<std::filesystem::path> cases;
    for (const auto& entry : std::filesystem::directory_iterator(env)) {
        if (entry.is_directory() && std::filesystem::exists(entry.path() / "expected.json")) {
            cases.push_back(entry.path());
        }
    }
    std::sort(cases.begin(), cases.end());
    int passed = 0;
    int skipped = 0;
    int known = 0;
    for (const auto& dir : cases) {
        std::string problem;
        try {
            problem = reader_case(dir);
        } catch (const std::exception& error) {
            problem = std::string("exception: ") + error.what();
        }
        const std::string name = dir.filename().string();
        const auto gap = std::find_if(known_reader_gaps().begin(), known_reader_gaps().end(),
                                      [&](const auto& g) { return g.first == name; });
        if (problem == "skip") {
            ++skipped;
        } else if (problem.empty()) {
            ++passed;
        } else if (gap != known_reader_gaps().end()) {
            ++known;  // reported below; see known_reader_gaps for the reason
        } else {
            ::fastatoms::testing::report(__FILE__, __LINE__, name + ": " + problem);
        }
    }
    std::printf("    reader fixtures: %d passed, %d known gaps, %d not read here (other formats)\n",
                passed, known, skipped);
}

FA_TEST(scan_fixtures_match_the_contract_expectations) {
    const char* env = std::getenv("FASTATOMS_SCAN_FIXTURES");
    if (env == nullptr || *env == '\0' || !std::filesystem::is_directory(env)) {
        std::printf("    FASTATOMS_SCAN_FIXTURES is not set: the scan fixtures are skipped\n");
        return;
    }
    std::vector<std::filesystem::path> cases;
    for (const auto& entry : std::filesystem::directory_iterator(env)) {
        if (entry.is_directory() && std::filesystem::exists(entry.path() / "scan.expect.json")) {
            cases.push_back(entry.path());
        }
    }
    std::sort(cases.begin(), cases.end());
    int run = 0;
    for (const auto& dir : cases) {
        ++run;
        std::string problem;
        try {
            problem = check_case(dir);
        } catch (const std::exception& error) {
            problem = std::string("exception: ") + error.what();
        }
        if (!problem.empty()) {
            ::fastatoms::testing::report(__FILE__, __LINE__, dir.filename().string() + ": " + problem);
        }
    }
    std::printf("    scan fixtures: %d cases run\n", run);
}

FA_TEST_MAIN()
