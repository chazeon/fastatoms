// SPDX-License-Identifier: MIT
// Plumbing of the frame scanner, exercised through the test machine
// "lines-test" (a frame ends at a line "---"). The format machines are tested
// with their own formats.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "fastatoms/io/format.hpp"
#include "fastatoms/io/scan.hpp"
#ifdef FASTATOMS_WITH_XYZ
#  include "fastatoms/io/xyz.hpp"
#endif
#ifdef FASTATOMS_WITH_LAMMPS
#  include "fastatoms/io/lammps.hpp"
#endif
#ifdef FASTATOMS_WITH_VASP
#  include "fastatoms/io/vasp.hpp"
#endif
#include "testing.hpp"

using namespace fastatoms::io::scan;

namespace {

/// The outcome of feeding one input: every ref, and how the run ended.
struct Outcome {
    std::vector<FrameRef> refs;
    bool ok{true};
    ScanError err{};

    bool operator==(const Outcome& other) const {
        return refs == other.refs && ok == other.ok && err == other.err;
    }
};

/// Feeds `input` in pushes that end at `cuts` (ascending, each in (0, size)),
/// the last push final. Each push starts at the cursor's offset, so the bytes
/// the scanner held back are fed again, as a caller must.
Outcome run_split(const std::string& input, const std::vector<std::size_t>& cuts,
                  std::string_view format = "lines-test", ScanOptions options = {}) {
    Outcome out;
    Scanner scanner(format, options);
    std::vector<std::size_t> ends = cuts;
    ends.push_back(input.size());
    for (std::size_t j = 0; j < ends.size(); ++j) {
        const std::size_t from = static_cast<std::size_t>(scanner.cursor().offset);
        const std::string_view chunk = std::string_view(input).substr(from, ends[j] - from);
        if (!scanner.push(chunk, j + 1 == ends.size(), out.refs, out.err)) {
            out.ok = false;
            return out;
        }
    }
    return out;
}

Outcome run_whole(const std::string& input, std::string_view format = "lines-test",
                  ScanOptions options = {}) {
    return run_split(input, {}, format, options);
}

/// Feeds `prefix` (not final), keeps the cursor as bytes, restores it and
/// finishes the input from its offset. Returns the refs of both halves.
Outcome run_resumed(const std::string& input, std::size_t prefix) {
    Outcome out;
    Scanner first("lines-test");
    if (!first.push(std::string_view(input).substr(0, prefix), false, out.refs, out.err)) {
        out.ok = false;
        return out;
    }
    Cursor cursor;
    const std::string bytes = first.cursor().to_bytes();
    if (!Cursor::from_bytes(bytes, cursor, out.err)) {
        out.ok = false;
        return out;
    }
    Scanner second("lines-test", {}, &cursor);
    const std::size_t from = static_cast<std::size_t>(cursor.offset);
    if (!second.push(std::string_view(input).substr(from), true, out.refs, out.err)) {
        out.ok = false;
    }
    return out;
}

/// xorshift64, so the random inputs are the same on every platform.
struct Rng {
    std::uint64_t state;
    std::uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }
};

/// Random text: lines of a small alphabet, mostly well formed ("---" only
/// closes an open frame), with CR, CRLF and LF endings, sometimes a BOM,
/// sometimes no final terminator, and now and then a bad line.
std::string random_input(Rng& rng) {
    static const char* const kLines[] = {"a", "b c", "x", ""};
    static const char* const kEnds[] = {"\n", "\r\n", "\r"};
    std::string text;
    if (rng.below(4) == 0) {
        text += "\xEF\xBB\xBF";
    }
    const std::size_t count = 1 + rng.below(12);
    bool open = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (open && rng.below(3) == 0) {
            text += "---";
            open = false;
        } else if (rng.below(25) == 0) {
            text += "!bad";
            open = true;
        } else {
            text += kLines[rng.below(4)];
            open = true;
        }
        if (i + 1 < count || rng.below(3) != 0) {
            text += kEnds[rng.below(3)];
        }
    }
    return text;
}

/// Every split point set of `parts - 1` cuts when the input is short, and a
/// sample of them when it is long.
std::vector<std::vector<std::size_t>> split_plans(std::size_t size, std::size_t parts, Rng& rng) {
    std::vector<std::vector<std::size_t>> plans;
    if (parts == 1) {
        plans.push_back({});
        return plans;
    }
    if (size <= 24) {
        std::vector<std::size_t> cuts(parts - 1, 0);
        // Exhaustive over ascending cut sets.
        const auto walk = [&](auto&& self, std::size_t k, std::size_t from) -> void {
            if (k == parts - 1) {
                plans.push_back(cuts);
                return;
            }
            for (std::size_t c = from; c < size; ++c) {
                cuts[k] = c;
                self(self, k + 1, c + 1);
            }
        };
        walk(walk, 0, 1);
        return plans;
    }
    for (std::size_t s = 0; s < 60; ++s) {
        std::vector<std::size_t> cuts;
        for (std::size_t k = 0; k + 1 < parts; ++k) {
            cuts.push_back(1 + rng.below(size - 1));
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        plans.push_back(cuts);
    }
    return plans;
}

}  // namespace

FA_TEST(scan_one_push_gives_frame_spans_and_lines) {
    const Outcome out = run_whole("a\n---\nb\n---\n");
    FA_CHECK(out.ok);
    FA_CHECK(out.refs.size() == 2);
    if (out.refs.size() == 2) {
        FA_CHECK(out.refs[0].number == 1);
        FA_CHECK((out.refs[0].span == Span{0, 6}));
        FA_CHECK(out.refs[0].first_line == 1);
        FA_CHECK(!out.refs[0].has_timestep);
        FA_CHECK(!out.refs[0].has_header);
        FA_CHECK(out.refs[1].number == 2);
        FA_CHECK((out.refs[1].span == Span{6, 12}));
        FA_CHECK(out.refs[1].first_line == 3);
    }
}

FA_TEST(scan_split_invariance_for_every_split_into_up_to_four_chunks) {
    Rng rng{0x9E3779B97F4A7C15ull};
    for (int trial = 0; trial < 150; ++trial) {
        const std::string input = random_input(rng);
        const Outcome whole = run_whole(input);
        for (std::size_t parts = 2; parts <= 4; ++parts) {
            for (const auto& cuts : split_plans(input.size(), parts, rng)) {
                const Outcome split = run_split(input, cuts);
                FA_CHECK(split == whole);
                if (!(split == whole)) {
                    std::printf("    input %zu bytes, %zu cuts\n", input.size(), cuts.size());
                    return;
                }
            }
        }
    }
}

FA_TEST(scan_byte_by_byte_equals_one_push) {
    Rng rng{42};
    for (int trial = 0; trial < 100; ++trial) {
        const std::string input = random_input(rng);
        std::vector<std::size_t> every;
        for (std::size_t c = 1; c < input.size(); ++c) {
            every.push_back(c);
        }
        FA_CHECK(run_split(input, every) == run_whole(input));
    }
}

FA_TEST(scan_resume_from_serialised_cursor_after_any_prefix) {
    Rng rng{7};
    for (int trial = 0; trial < 120; ++trial) {
        const std::string input = random_input(rng);
        const Outcome whole = run_whole(input);
        for (std::size_t prefix = 0; prefix <= input.size(); ++prefix) {
            const Outcome resumed = run_resumed(input, prefix);
            if (!(resumed == whole)) {
                FA_CHECK(resumed == whole);
                std::printf("    trial %d, prefix %zu\n", trial, prefix);
                return;
            }
        }
    }
}

FA_TEST(scan_pending_cr_waits_for_the_lf_in_the_next_push) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\r", false, out.refs, out.err));
    FA_CHECK(scanner.cursor().offset == 0);  // the CR may be the first byte of a CRLF
    FA_CHECK(out.refs.empty());
    // The caller feeds the held bytes again, in front of the next ones.
    FA_CHECK(scanner.push("a\r\n---\n", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    if (out.refs.size() == 1) {
        FA_CHECK((out.refs[0].span == Span{0, 7}));
    }
    FA_CHECK(scanner.cursor().offset == 7);
}

FA_TEST(scan_lone_cr_ends_a_line) {
    const Outcome out = run_whole("a\r---\rb\r---\r");
    FA_CHECK(out.ok);
    FA_CHECK(out.refs.size() == 2);
    if (out.refs.size() == 2) {
        FA_CHECK((out.refs[0].span == Span{0, 6}));
        FA_CHECK((out.refs[1].span == Span{6, 12}));
        FA_CHECK(out.refs[1].first_line == 3);
    }
}

FA_TEST(scan_final_counts_an_unterminated_last_line) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---", false, out.refs, out.err));
    FA_CHECK(out.refs.empty());
    FA_CHECK(scanner.cursor().offset == 2);  // "---" is not complete yet
    FA_CHECK(scanner.push("---", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    if (out.refs.size() == 1) {
        FA_CHECK((out.refs[0].span == Span{0, 5}));
    }
}

FA_TEST(scan_final_with_an_open_frame_is_an_error) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(!scanner.push("a\nb\n", true, out.refs, out.err));
    FA_CHECK(out.err.frame == 1);
    FA_CHECK(out.err.text.find("cut short") != std::string::npos);
    FA_CHECK(out.refs.empty());
}

FA_TEST(scan_error_names_the_frame_and_is_sticky) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(!scanner.push("a\n---\nb\n!x\n---\n", false, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);  // the frame before the error is kept
    FA_CHECK(out.err.frame == 2);
    FA_CHECK(scanner.failed());
    ScanError again;
    FA_CHECK(!scanner.push("---\n", true, out.refs, again));
    FA_CHECK(again == out.err);
    FA_CHECK(out.refs.size() == 1);
}

FA_TEST(scan_a_closing_line_with_no_frame_is_an_error_in_frame_one) {
    const Outcome out = run_whole("---\n");
    FA_CHECK(!out.ok);
    FA_CHECK(out.err.frame == 1);
}

FA_TEST(scan_max_frame_bytes_is_an_error_naming_the_frame) {
    ScanOptions options;
    options.max_frame_bytes = 6;
    const Outcome out = run_whole("a\n---\nbbbbbb\n---\n", "lines-test", options);
    FA_CHECK(!out.ok);
    FA_CHECK(out.err.frame == 2);
    FA_CHECK(out.refs.size() == 1);  // the first frame, six bytes, fits
}

FA_TEST(scan_bom_is_skipped_and_its_bytes_count) {
    const Outcome out = run_whole("\xEF\xBB\xBF" "a\n---\n");
    FA_CHECK(out.ok);
    FA_CHECK(out.refs.size() == 1);
    if (out.refs.size() == 1) {
        FA_CHECK((out.refs[0].span == Span{3, 9}));
    }
    // A BOM split across pushes is still one BOM.
    const std::string input = "\xEF\xBB\xBF" "a\n---\n";
    FA_CHECK(run_split(input, {1, 2}) == out);
    FA_CHECK(run_split(input, {2}) == out);
}

FA_TEST(scan_a_partial_bom_at_final_is_text) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("\xEF\xBB", false, out.refs, out.err));
    FA_CHECK(scanner.cursor().offset == 0);
    // Final: the two bytes are an unterminated line of text, so a frame opens and is cut.
    FA_CHECK(!scanner.push("\xEF\xBB", true, out.refs, out.err));
    FA_CHECK(out.err.frame == 1);
}

FA_TEST(scan_unknown_format_throws) {
    FA_CHECK_THROWS(Scanner("no-such-format"), fastatoms::io::FormatError);
}

FA_TEST(scan_cursor_of_another_format_or_version_throws) {
    Cursor cursor;
    cursor.format = 99;
    FA_CHECK_THROWS(Scanner("lines-test", {}, &cursor), fastatoms::io::FormatError);
    Cursor newer;
    newer.format = 1;
    newer.version = 2;
    FA_CHECK_THROWS(Scanner("lines-test", {}, &newer), fastatoms::io::FormatError);
}

FA_TEST(scan_cursor_bytes_have_a_fixed_layout_and_round_trip) {
    Cursor c;
    c.format = 1;
    c.state = 1;
    c.flags = 0;
    c.frames = 0x0102030405ull;
    c.offset = 0x1122334455667788ull;
    c.line = 9;
    c.scratch = {10, 11, 12, 13};
    const std::string bytes = c.to_bytes();
    FA_CHECK(bytes.size() == Cursor::kBytes);
    FA_CHECK(bytes.size() == 72);
    // Little endian: version 1 first, the offset's low byte at byte 24.
    FA_CHECK(static_cast<unsigned char>(bytes[0]) == 1);
    FA_CHECK(static_cast<unsigned char>(bytes[24]) == 0x88);
    FA_CHECK(static_cast<unsigned char>(bytes[31]) == 0x11);
    Cursor back;
    ScanError err;
    FA_CHECK(Cursor::from_bytes(bytes, back, err));
    FA_CHECK(back == c);
}

FA_TEST(scan_cursor_from_bytes_rejects_bad_version_and_size) {
    Cursor c;
    c.format = 1;
    std::string bytes = c.to_bytes();
    Cursor out;
    ScanError err;

    std::string newer = bytes;
    newer[0] = 2;
    FA_CHECK(!Cursor::from_bytes(newer, out, err));
    FA_CHECK(err.frame == 0);
    FA_CHECK(err.text.find("version") != std::string::npos);

    FA_CHECK(!Cursor::from_bytes(bytes.substr(0, 71), out, err));
    FA_CHECK(err.text.find("71 bytes") != std::string::npos);
    FA_CHECK(!Cursor::from_bytes(bytes + "x", out, err));
}

FA_TEST(scan_stream_holds_the_unconsumed_bytes) {
    Stream stream("lines-test");
    std::vector<FrameRef> refs;
    ScanError err;
    FA_CHECK(stream.push("a\r", false, refs, err));
    FA_CHECK(stream.pending() == "a\r");
    // "a\r\n" is a complete line now; "--" waits for the rest of the marker.
    FA_CHECK(stream.push("\n--", false, refs, err));
    FA_CHECK(stream.pending() == "--");
    FA_CHECK(stream.cursor().offset == 3);
    FA_CHECK(refs.empty());
    FA_CHECK(stream.push("-\n", true, refs, err));
    FA_CHECK(refs.size() == 1);
    FA_CHECK(stream.pending().empty());
    FA_CHECK(stream.cursor().offset == 7);
}

FA_TEST(scan_stream_matches_the_scanner_on_split_input) {
    Rng rng{99};
    for (int trial = 0; trial < 60; ++trial) {
        const std::string input = random_input(rng);
        const Outcome whole = run_whole(input);
        Stream stream("lines-test");
        Outcome out;
        std::size_t at = 0;
        while (at < input.size()) {
            const std::size_t n = 1 + rng.below(5);
            const std::size_t end = std::min(input.size(), at + n);
            const bool final = end == input.size();
            const std::string_view chunk = std::string_view(input).substr(at, end - at);
            if (!stream.push(chunk, final, out.refs, out.err)) {
                out.ok = false;
                break;
            }
            at = end;
        }
        if (input.empty()) {
            out.ok = stream.push("", true, out.refs, out.err);
        }
        if (out.ok != whole.ok || out.refs != whole.refs || (!out.ok && out.err != whole.err)) {
            FA_CHECK(out == whole);
            return;
        }
    }
}

// The frame readers take one frame each. A span that holds more is an error, so
// a caller that hands over the wrong span finds out.

#ifdef FASTATOMS_WITH_XYZ
FA_TEST(frame_reader_xyz_holds_exactly_one_frame) {
    using fastatoms::io::FormatError;
    const std::string one = "1\nc\nH 0 0 0\n";
    FA_CHECK(fastatoms::io::read_xyz_frame(one, {}, {}, 1).size() == 1);
    // Blank lines after the frame are not a frame.
    FA_CHECK(fastatoms::io::read_xyz_frame(one + "\n  \n", {}, {}, 1).size() == 1);
    FA_CHECK_THROWS(fastatoms::io::read_xyz_frame(one + one, {}, {}, 1), FormatError);
    FA_CHECK_THROWS(fastatoms::io::read_xyz_frame(one + "junk\n", {}, {}, 1), FormatError);
}
#endif

#ifdef FASTATOMS_WITH_LAMMPS
namespace {
const char* const kDumpFrame =
    "ITEM: TIMESTEP\n5\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
    "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";
}  // namespace

FA_TEST(frame_reader_lammps_rejects_a_second_timestep) {
    using fastatoms::io::FormatError;
    const std::string frame = kDumpFrame;
    FA_CHECK(fastatoms::io::read_lammps_dump_frame(frame, {}, {}, 1).size() == 1);
    FA_CHECK_THROWS(fastatoms::io::read_lammps_dump_frame(frame + frame, {}, {}, 1), FormatError);
    FA_CHECK_THROWS(fastatoms::io::read_lammps_dump_frame(frame + "ITEM: TIMESTEP\n6\n", {}, {}, 1),
                    FormatError);
    // A frame must start with its TIMESTEP line.
    FA_CHECK_THROWS(fastatoms::io::read_lammps_dump_frame("\n" + frame, {}, {}, 1), FormatError);
}

FA_TEST(frame_reader_lammps_strips_a_bom_at_the_file_start_only) {
    using fastatoms::io::FormatError;
    const std::string bom = std::string("\xEF\xBB\xBF") + kDumpFrame;
    // At the start of the file the BOM is not part of the first line, as in read_lammps_dump.
    FA_CHECK(fastatoms::io::read_lammps_dump_frame(bom, {}, {}, 1).size() == 1);
    const auto info = fastatoms::io::read_lammps_dump_frame(bom, {}, {}, 1).info();  // a copy
    FA_CHECK(info.find("timestep") != nullptr);
    // Mid-file, a BOM is not stripped, so the line is not a TIMESTEP line.
    FA_CHECK_THROWS(fastatoms::io::read_lammps_dump_frame(bom, {}, {}, 7), FormatError);
}
#endif

#ifdef FASTATOMS_WITH_VASP
FA_TEST(frame_reader_xdatcar_holds_exactly_one_frame) {
    using fastatoms::io::FormatError;
    const std::string frame =
        "title\n1.0\n10 0 0\n0 10 0\n0 0 10\nH\n1\nDirect configuration= 1\n0 0 0\n";
    FA_CHECK(fastatoms::io::read_xdatcar_frame(frame, {}, {}, 1).size() == 1);
    FA_CHECK(fastatoms::io::read_xdatcar_frame(frame + "\n", {}, {}, 1).size() == 1);
    FA_CHECK_THROWS(fastatoms::io::read_xdatcar_frame(frame + frame, {}, {}, 1), FormatError);
    FA_CHECK_THROWS(fastatoms::io::read_xdatcar_frame(frame + "0.5 0.5 0.5\n", {}, {}, 1),
                    FormatError);
}
#endif

FA_TEST_MAIN()
