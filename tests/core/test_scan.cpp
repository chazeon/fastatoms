// SPDX-License-Identifier: MIT
// The frame scanner. The plumbing is exercised through the test machine
// "lines-test" (a frame ends at a line "---"), built with
// FASTATOMS_SCAN_TEST_FORMAT. The frame readers take one frame each and are
// tested at the end.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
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
using fastatoms::io::FormatError;

#ifdef FASTATOMS_SCAN_TEST_FORMAT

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
Outcome run_split(const std::string& input, const std::vector<std::size_t>& cuts) {
    Outcome out;
    Scanner scanner("lines-test");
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

Outcome run_whole(const std::string& input) { return run_split(input, {}); }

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
    Scanner second("lines-test", &cursor);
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
    static const char* const kLines[] = {"a", "b c", "x", "", "..."};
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
            text += kLines[rng.below(5)];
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

/// A valid cursor for the test machine, with the given fields.
Cursor forged(std::uint64_t frames, std::uint64_t offset, std::uint64_t line) {
    Cursor c;
    c.format = 1;
    c.frames = frames;
    c.offset = offset;
    c.line = line;
    c.scratch = {0, 0, 0, 0};
    return c;
}

}  // namespace

FA_TEST(scan_one_push_gives_frame_spans_lines_and_first_lines) {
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

// The input is indexed in windows (scan.cpp kWindowBytes, 64 KiB): a push larger than a window, and a
// line longer than one, must give the refs of the same input fed in small pushes.
FA_TEST(scan_one_push_larger_than_a_window_equals_small_pushes) {
    std::string input;
    for (int frame = 0; frame < 40; ++frame) {
        for (int k = 0; k < 49; ++k) {
            input += "row " + std::to_string(frame) + " " + std::to_string(k) + " " +
                     std::string(static_cast<std::size_t>(k % 80), 'v') + "\n";
        }
        if (frame == 20) {
            input += std::string(200000, 'L') + "\n";  // one line longer than a window
        }
        input += "---\n";
    }
    FA_CHECK(input.size() > 3 * 65536);
    const Outcome whole = run_whole(input);
    FA_CHECK(whole.ok);
    FA_CHECK(whole.refs.size() == 40);
    std::vector<std::size_t> cuts;
    for (std::size_t at = 1000; at < input.size(); at += 1000) {
        cuts.push_back(at);
    }
    const Outcome split = run_split(input, cuts);
    FA_CHECK(split == whole);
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

FA_TEST(scan_unterminated_last_line_completes_the_only_frame) {
    // T1: a file whose only frame ends on an unterminated line is read.
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    if (out.refs.size() == 1) {
        FA_CHECK((out.refs[0].span == Span{0, 5}));  // no terminator: the span ends at the text
        FA_CHECK(out.refs[0].number == 1);
    }
    FA_CHECK((scanner.end() == ScanEnd{false, 1}));  // nothing was cut
}

FA_TEST(scan_unterminated_last_line_cuts_a_later_frame) {
    // T1: "---" with no newline does not close the second frame: it is cut and dropped.
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---\nb\n---", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    if (out.refs.size() == 1) {
        FA_CHECK((out.refs[0].span == Span{0, 6}));
    }
    FA_CHECK((scanner.end() == ScanEnd{true, 1}));

    // The same frame with its newline is complete, and nothing is dropped.
    Outcome full;
    Scanner terminated("lines-test");
    FA_CHECK(terminated.push("a\n---\nb\n---\n", true, full.refs, full.err));
    FA_CHECK(full.refs.size() == 2);
    FA_CHECK((terminated.end() == ScanEnd{false, 2}));
}

FA_TEST(scan_unterminated_line_never_decides_anything) {
    // "!bad" is an error when it has its newline; unterminated it is only a cut line.
    Outcome out;
    Scanner after_frame("lines-test");
    FA_CHECK(after_frame.push("a\n---\n!bad", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    FA_CHECK((after_frame.end() == ScanEnd{true, 1}));

    Outcome open;
    Scanner in_frame("lines-test");
    FA_CHECK(!in_frame.push("a\n!bad", true, open.refs, open.err));
    FA_CHECK(open.err.frame == 0);  // no frame completes: the input has none
    FA_CHECK(open.err.text.find("no complete frame") != std::string::npos);

    Outcome bare;
    Scanner none("lines-test");
    FA_CHECK(!none.push("!bad", true, bare.refs, bare.err));
    FA_CHECK(bare.err.text.find("no complete frame") != std::string::npos);
}

FA_TEST(scan_held_line_is_not_consumed_and_is_fed_again) {
    // "..." is held until the line after it is in the window.
    const std::string input = "a\n...\nb\n---\n";
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push(std::string_view(input).substr(0, 7), false, out.refs, out.err));
    FA_CHECK(out.refs.empty());
    FA_CHECK(scanner.cursor().offset == 2);  // the first byte of the held line
    FA_CHECK(scanner.cursor().line == 2);
    FA_CHECK(scanner.push(std::string_view(input).substr(2), true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    if (out.refs.size() == 1) {
        FA_CHECK((out.refs[0].span == Span{0, 12}));
        FA_CHECK(out.refs[0].first_line == 1);
    }
}

FA_TEST(scan_held_line_at_the_final_push_is_decided_by_the_end) {
    // With no line after it, "..." is decided at the final push as an ordinary line.
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---\n...\n", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    FA_CHECK((scanner.end() == ScanEnd{true, 1}));  // the "..." frame never closes
    FA_CHECK(!scanner.failed());
}

FA_TEST(scan_final_drops_an_open_frame_and_end_reports_it) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---\nb\nc\n", true, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);
    const ScanEnd end = scanner.end();
    FA_CHECK(end.dropped_tail);
    FA_CHECK(end.frames == 1);
    FA_CHECK(!scanner.failed());

    Scanner clean("lines-test");
    FA_CHECK(clean.push("a\n---\n", true, out.refs, out.err));
    FA_CHECK((clean.end() == ScanEnd{false, 1}));  // nothing was cut: no dropped tail
}

FA_TEST(scan_end_before_the_final_push_is_an_error) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK_THROWS(scanner.end(), FormatError);
    FA_CHECK(scanner.push("a\n---\n", false, out.refs, out.err));
    FA_CHECK_THROWS(scanner.end(), FormatError);
}

FA_TEST(scan_final_with_no_complete_frame_is_an_error_naming_no_frame) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(!scanner.push("a\nb\n", true, out.refs, out.err));
    FA_CHECK(out.err.frame == 0);
    FA_CHECK(out.err.text.find("no complete frame") != std::string::npos);
    FA_CHECK(out.refs.empty());

    FA_CHECK(!run_whole("").ok);  // an empty input has no complete frame either
}

FA_TEST(scan_error_names_the_frame_and_is_sticky) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(!scanner.push("a\n---\nb\n!x\n---\n", false, out.refs, out.err));
    FA_CHECK(out.refs.size() == 1);  // the frame before the error is in `out`, to be discarded
    FA_CHECK(out.err.frame == 2);
    FA_CHECK(scanner.failed());
    ScanError again;
    FA_CHECK(!scanner.push("---\n", true, out.refs, again));
    FA_CHECK(again == out.err);
    FA_CHECK(out.refs.size() == 1);
}

FA_TEST(scan_error_rolls_the_cursor_back_to_before_the_failing_push) {
    Outcome good;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---\n", false, good.refs, good.err));
    const Cursor before = scanner.cursor();
    FA_CHECK(before.frames == 1);

    std::vector<FrameRef> refs;
    ScanError err;
    FA_CHECK(!scanner.push("b\n---\nc\n!x\n", false, refs, err));
    FA_CHECK(err.frame == 3);  // frame 2 closed in this push; "c" opens frame 3, which fails
    FA_CHECK(refs.size() == 1);  // the pushed frame 2 is in `refs`, to be discarded
    // The cursor is the one before the push: frames, offset and line do not count the refs.
    FA_CHECK(scanner.cursor().frames == before.frames);
    FA_CHECK(scanner.cursor().offset == before.offset);
    FA_CHECK(scanner.cursor().line == before.line);
    FA_CHECK(scanner.cursor().state == before.state);
    FA_CHECK(scanner.cursor().scratch == before.scratch);
    FA_CHECK((scanner.cursor().flags & Cursor::kFailed) != 0);
    FA_CHECK(scanner.failed());

    // Resuming from the last good cursor and feeding the same bytes repeats the error.
    Scanner resumed("lines-test", &before);
    std::vector<FrameRef> again_refs;
    ScanError again;
    FA_CHECK(!resumed.push("b\n---\nc\n!x\n", false, again_refs, again));
    FA_CHECK(again == err);
}

FA_TEST(scan_a_cursor_saved_after_an_error_repeats_it_or_refuses) {
    Outcome out;
    Scanner scanner("lines-test");
    FA_CHECK(scanner.push("a\n---\n", false, out.refs, out.err));
    FA_CHECK(!scanner.push("b\n!x\n", false, out.refs, out.err));
    const ScanError failure = out.err;
    const Cursor failed_cursor = scanner.cursor();
    FA_CHECK((failed_cursor.flags & Cursor::kFailed) != 0);

    // The same bytes, fed again, repeat the error.
    Scanner same("lines-test", &failed_cursor);
    FA_CHECK(same.failed());
    std::vector<FrameRef> refs;
    ScanError repeated;
    FA_CHECK(!same.push("b\n!x\n", false, refs, repeated));
    FA_CHECK(repeated == failure);

    // Other bytes do not get past the failed state: the scanner refuses them.
    Scanner other("lines-test", &failed_cursor);
    ScanError refused;
    FA_CHECK(!other.push("c\n---\n", true, refs, refused));
    FA_CHECK(refused.frame == 2);
    FA_CHECK(refused.text.find("do not repeat") != std::string::npos);
    FA_CHECK(other.cursor().offset == failed_cursor.offset);
    FA_CHECK(refs.empty());  // a refused push adds nothing to `out`
}

FA_TEST(scan_a_forged_cursor_is_rejected) {
    Cursor c = forged(0, 0, 1);
    Scanner valid("lines-test", &c);  // a fresh cursor is valid
    FA_CHECK(valid.cursor().line == 1);

    Cursor version = forged(0, 0, 1);
    version.version = Cursor::kVersion + 1;
    FA_CHECK_THROWS(Scanner("lines-test", &version), FormatError);

    Cursor wrong_format = forged(0, 0, 1);
    wrong_format.format = 0;
    FA_CHECK_THROWS(Scanner("lines-test", &wrong_format), FormatError);

    Cursor flags = forged(0, 0, 1);
    flags.flags = 8;
    FA_CHECK_THROWS(Scanner("lines-test", &flags), FormatError);

    Cursor finished_failed = forged(0, 0, 1);
    finished_failed.flags = Cursor::kFinished | Cursor::kFailed;
    FA_CHECK_THROWS(Scanner("lines-test", &finished_failed), FormatError);

    Cursor tail_without_final = forged(0, 0, 1);
    tail_without_final.flags = Cursor::kDroppedTail;
    FA_CHECK_THROWS(Scanner("lines-test", &tail_without_final), FormatError);

    Cursor line_zero = forged(0, 0, 0);
    FA_CHECK_THROWS(Scanner("lines-test", &line_zero), FormatError);

    Cursor bad_state = forged(0, 0, 1);
    bad_state.state = 2;
    FA_CHECK_THROWS(Scanner("lines-test", &bad_state), FormatError);

    Cursor closed_with_scratch = forged(0, 0, 1);
    closed_with_scratch.scratch[0] = 5;
    FA_CHECK_THROWS(Scanner("lines-test", &closed_with_scratch), FormatError);

    // An open frame that starts after the offset: start > end of the input.
    Cursor start_past_offset = forged(0, 5, 2);
    start_past_offset.state = 1;
    start_past_offset.scratch = {10, 1, 0, 0};
    FA_CHECK_THROWS(Scanner("lines-test", &start_past_offset), FormatError);

    // An open frame whose first line is not consumed yet.
    Cursor first_line_past_line = forged(0, 5, 2);
    first_line_past_line.state = 1;
    first_line_past_line.scratch = {0, 3, 0, 0};
    FA_CHECK_THROWS(Scanner("lines-test", &first_line_past_line), FormatError);

    Cursor first_line_zero = forged(0, 5, 2);
    first_line_zero.state = 1;
    first_line_zero.scratch = {0, 0, 0, 0};
    FA_CHECK_THROWS(Scanner("lines-test", &first_line_zero), FormatError);

    Cursor unused_scratch = forged(0, 5, 2);
    unused_scratch.state = 1;
    unused_scratch.scratch = {0, 1, 7, 0};
    FA_CHECK_THROWS(Scanner("lines-test", &unused_scratch), FormatError);

    Cursor finished_open = forged(0, 5, 2);
    finished_open.state = 1;
    finished_open.scratch = {0, 1, 0, 0};
    finished_open.flags = Cursor::kFinished;
    FA_CHECK_THROWS(Scanner("lines-test", &finished_open), FormatError);

    // A frame count past 32 bits: its numbers would wrap.
    Cursor too_many = forged(std::uint64_t{1} << 32, 0, 1);
    FA_CHECK_THROWS(Scanner("lines-test", &too_many), FormatError);

    // A valid open frame is accepted.
    Cursor open = forged(0, 6, 2);
    open.state = 1;
    open.scratch = {0, 1, 0, 0};
    Scanner accepted("lines-test", &open);
    FA_CHECK(accepted.cursor().state == 1);
}

FA_TEST(scan_a_forged_frame_count_cannot_wrap_the_frame_numbers) {
    // The last frame number is 2^32 - 1: one more frame is an error, not frame 0.
    Cursor last = forged(0xFFFFFFFEull, 0, 1);
    Scanner scanner("lines-test", &last);
    std::vector<FrameRef> refs;
    ScanError err;
    FA_CHECK(!scanner.push("a\n---\nb\n---\n", true, refs, err));
    FA_CHECK(refs.size() == 1);
    if (refs.size() == 1) {
        FA_CHECK(refs[0].number == 0xFFFFFFFFu);
    }
    FA_CHECK(err.frame == 0);
    FA_CHECK(err.text.find("32-bit") != std::string::npos);
}

FA_TEST(scan_a_long_line_in_one_byte_pushes_is_linear) {
    // A 1 MB line fed a byte at a time: the work must not grow with the square of its length.
    const std::string input = std::string(std::size_t{1} << 20, 'a') + "\n---\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Stream stream("lines-test");
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < input.size(); ++i) {
        const bool final = i + 1 == input.size();
        FA_CHECK(stream.push(std::string_view(input).substr(i, 1), final, refs, err));
    }
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    FA_CHECK(refs.size() == 1);
    FA_CHECK(elapsed < std::chrono::seconds(1));
    if (!(elapsed < std::chrono::seconds(1))) {
        std::printf("    1 MB line in 1-byte pushes took %lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                               elapsed).count()));
    }
}

FA_TEST(scan_a_16_mb_line_in_a_held_window_in_kilobyte_pushes_is_linear) {
    // "..." is held until the line after it is in the window, so the 16 MB line that follows it
    // is held with it, and it arrives a kilobyte at a time. The work is counted, not timed: the
    // scanner may index each byte a constant number of times, never once per push.
    const std::string line(std::size_t{16} << 20, 'a');
    const std::string tail = "\n---\n";
    const std::size_t total = 4 + line.size() + tail.size();
    Stream stream("lines-test");
    std::vector<FrameRef> refs;
    ScanError err;
    FA_CHECK(stream.push("...\n", false, refs, err));
    test_reset_scanned_bytes();
    for (std::size_t at = 0; at < line.size(); at += 1024) {
        FA_CHECK(stream.push(std::string_view(line).substr(at, 1024), false, refs, err));
    }
    FA_CHECK(stream.pending().size() == 4 + line.size());
    FA_CHECK(stream.push(tail, true, refs, err));
    const std::uint64_t scanned = test_scanned_bytes();
    FA_CHECK(refs.size() == 1);
    if (refs.size() == 1) {
        FA_CHECK(refs[0].span.end == total);
    }
    // One pass over the held window (the final push), and nothing more: a quadratic scan would
    // index about 128 GB here.
    FA_CHECK(scanned <= 2 * total);
    if (!(scanned <= 2 * total)) {
        std::printf("    16 MB held line: %llu bytes indexed for %zu bytes\n",
                    static_cast<unsigned long long>(scanned), total);
    }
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
    // Final: the two bytes are an unterminated line of text: no frame is complete.
    FA_CHECK(!scanner.push("\xEF\xBB", true, out.refs, out.err));
    FA_CHECK(out.err.frame == 0);
}

FA_TEST(scan_unknown_format_throws) {
    FA_CHECK_THROWS(Scanner("no-such-format"), FormatError);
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
    // The fixed 48-byte header, then 8 bytes per scratch word.
    FA_CHECK(bytes.size() == Cursor::kHeaderBytes + 8 * 4);
    FA_CHECK(bytes.size() == 80);
    // Little endian: version 3 first, the offset's low byte at byte 24.
    FA_CHECK(static_cast<unsigned char>(bytes[0]) == 3);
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
    newer[0] = 4;
    FA_CHECK(!Cursor::from_bytes(newer, out, err));
    FA_CHECK(err.frame == 0);
    FA_CHECK(err.text.find("version") != std::string::npos);
    std::string older = bytes;
    older[0] = 2;  // the version before the dump timestep word changed
    FA_CHECK(!Cursor::from_bytes(older, out, err));
    FA_CHECK(err.text.find("version") != std::string::npos);

    FA_CHECK(!Cursor::from_bytes(bytes.substr(0, 47), out, err));
    FA_CHECK(err.text.find("47 bytes") != std::string::npos);
    // A scratch count that does not match the bytes that follow it.
    std::string short_words = bytes;
    short_words[40] = 1;
    FA_CHECK(!Cursor::from_bytes(short_words, out, err));
    FA_CHECK(err.text.find("scratch words") != std::string::npos);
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

#endif  // FASTATOMS_SCAN_TEST_FORMAT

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

FA_TEST(frame_reader_xyz_rejects_an_empty_span) {
    FA_CHECK_THROWS(fastatoms::io::read_xyz_frame("", {}, {}, 1), FormatError);
}
#endif

#ifdef FASTATOMS_WITH_LAMMPS
namespace {
const char* const kDumpFrame =
    "ITEM: TIMESTEP\n5\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
    "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";

/// The message of the FormatError `call` throws, or "" when it does not throw.
template <typename Call>
std::string error_text(Call call) {
    try {
        call();
    } catch (const FormatError& e) {
        return e.what();
    }
    return "";
}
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

FA_TEST(frame_reader_lammps_reports_the_frame_fault_not_the_second_timestep) {
    // Frame 1 repeats NUMBER OF ATOMS (the fault), and frame 2 is valid. The span of
    // frame 1 runs into frame 2. The error is the fault, as the whole-file reader
    // at 123ee9d reports it: "repeated ITEM: NUMBER OF ATOMS in one frame", on the
    // second NUMBER line (line 5).
    const std::string bad =
        "ITEM: TIMESTEP\n5\nITEM: NUMBER OF ATOMS\n1\nITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    const std::string frame2 =
        "ITEM: TIMESTEP\n6\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    const std::string span_error =
        error_text([&] { (void)fastatoms::io::read_lammps_dump_frame(bad + frame2, {}, {}, 1); });
    FA_CHECK(span_error.find("repeated ITEM: NUMBER OF ATOMS in one frame") != std::string::npos);
    FA_CHECK(span_error.find("line 5") != std::string::npos);
    FA_CHECK(span_error.find("second ITEM: TIMESTEP") == std::string::npos);
    // The whole-file reader frames first, so its error is the scanner's framing text
    // (no line number); the span's error is the frame parse's, with its line.
    const std::string whole_error =
        error_text([&] { (void)fastatoms::io::read_lammps_dump(bad + frame2, {}); });
    FA_CHECK(whole_error.find("frame 1 has a second ITEM: NUMBER OF ATOMS block") !=
             std::string::npos);
}

FA_TEST(frame_reader_lammps_rejects_an_empty_span) {
    FA_CHECK_THROWS(fastatoms::io::read_lammps_dump_frame("", {}, {}, 1), FormatError);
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

FA_TEST(frame_reader_xdatcar_rejects_an_empty_span) {
    FA_CHECK_THROWS(fastatoms::io::read_xdatcar_frame("", {}, {}, 1), FormatError);
}
#endif

// The layouts: sniffing, the format names, and the canonical frame text.

FA_TEST(scan_sniff_names_the_layout_from_the_first_bytes) {
    FA_CHECK(sniff("ITEM: TIMESTEP\n0\n", true) == "lammps-dump");
    FA_CHECK(sniff("\xEF\xBB\xBFITEM: TIMESTEP\n0\n", true) == "lammps-dump");
    FA_CHECK(sniff("  \n\t\n", true) == "none");
    FA_CHECK(sniff("", true) == "none");
    FA_CHECK(sniff("1\nc\n", false) == "undecided");
    FA_CHECK(sniff("\xEF", false) == "undecided");  // a BOM may be complete in the next push
}

FA_TEST(scan_format_aliases_are_the_same_layouts) {
    const Cursor dump = Scanner("dump").cursor();
    FA_CHECK(dump.format == Scanner("lammps-dump").cursor().format);
    FA_CHECK(Scanner("vasp-xdatcar").cursor().format == Scanner("xdatcar").cursor().format);
    FA_CHECK(Scanner("extxyz").cursor().format != dump.format);
}

FA_TEST(scan_frame_text_is_the_canonical_text_of_a_dump_frame) {
    const std::string text =
        "ITEM: TIMESTEP\n4\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id x y z\n1 0 0 0\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("lammps-dump");
    FA_CHECK(scanner.push(text, true, refs, err));
    FA_CHECK(refs.size() == 1);
    if (refs.size() == 1) {
        FA_CHECK(frame_text(text, refs[0], "lammps-dump") == text);
    }
}

FA_TEST(scan_frame_text_drops_blank_lines_and_keeps_the_extxyz_comment) {
    // A blank line in a dump frame is dropped; the blank comment line of an extended XYZ frame is kept.
    const std::string dump =
        "ITEM: TIMESTEP\n0\n\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id x y z\n1 0 0 0\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner dump_scanner("lammps-dump");
    FA_CHECK(dump_scanner.push(dump, true, refs, err));
    if (refs.size() == 1) {
        FA_CHECK(frame_text(dump, refs[0], "lammps-dump") ==
                 "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
                 "ITEM: ATOMS id x y z\n1 0 0 0\n");
    }
    refs.clear();
    const std::string xyz = "1\n\nFe 0 0 0\n";
    Scanner xyz_scanner("extxyz");
    FA_CHECK(xyz_scanner.push(xyz, true, refs, err));
    if (refs.size() == 1) {
        FA_CHECK(frame_text(xyz, refs[0], "extxyz") == "1\n\nFe 0 0 0\n");
    }
}

FA_TEST(scan_frame_text_refuses_a_ref_of_another_layout) {
    const std::string text =
        "ITEM: TIMESTEP\n4\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id x y z\n1 0 0 0\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("lammps-dump");
    FA_CHECK(scanner.push(text, true, refs, err));
    if (refs.size() == 1) {
        FA_CHECK_THROWS(frame_text(text, refs[0], "extxyz"), FormatError);
    }
}

// Decided 24 (D') and the counts: the XDATCAR and extended XYZ edge cases.

FA_TEST(scan_xdatcar_a_whole_configuration_line_where_a_row_is_expected_is_a_cut) {
    // The frame has two atoms and one row before a configuration line: the frame is cut short, at
    // frame 1, when the line is whole (Decided 6, 25).
    const std::string head = "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n2\n";
    const std::string whole = head + "Direct configuration=     1\n0 0 0\nDirect configuration=     2\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("xdatcar");
    FA_CHECK(!scanner.push(whole, true, refs, err));
    FA_CHECK(refs.empty());
    FA_CHECK(err.frame == 1);
    FA_CHECK(err.text == "frame 1 is cut short, but only the last frame may be");

    // A configuration-line prefix that runs to the end ("Direct c") is the cut tail (Decided 25):
    // the incomplete frame is dropped, and no error is raised.
    const std::string complete = "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n1\nDirect configuration=     1\n0 0 0\n";
    const std::string cut = complete + head + "Direct configuration=     2\n0 0 0\nDirect c";
    std::vector<FrameRef> cut_refs;
    ScanError cut_err;
    Scanner cut_scanner("xdatcar");
    FA_CHECK(cut_scanner.push(cut, true, cut_refs, cut_err));
    FA_CHECK(cut_refs.size() == 1);
    FA_CHECK(cut_scanner.end().dropped_tail);
}

FA_TEST(scan_xdatcar_an_unterminated_configuration_line_in_rows_is_the_cut_tail) {
    // Decided 25: an unterminated configuration line where rows are expected runs to the end of the
    // file (whole or cut short): the incomplete frame is dropped, no error. Only a terminated whole
    // configuration line is the cut-middle error.
    const std::string head = "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n1\nDirect configuration=     1\n0 0 0\n";
    const std::string partial = head + "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n2\nDirect configuration=     2\n0 0 0\n";
    for (const std::string& tail : {std::string("Direct configuration=     2"), std::string("C "),
                                    std::string("Cartesian configuration=")}) {
        std::vector<FrameRef> refs;
        ScanError err;
        Scanner scanner("xdatcar");
        FA_CHECK(scanner.push(partial + tail, true, refs, err));
        FA_CHECK(refs.size() == 1);
        FA_CHECK(scanner.end().dropped_tail);
    }
    // The same whole line terminated is the cut-middle error.
    const std::string terminated = partial + "Direct configuration=     3\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("xdatcar");
    FA_CHECK(!scanner.push(terminated, true, refs, err));
    FA_CHECK(err.text == "frame 2 is cut short, but only the last frame may be");
}

FA_TEST(scan_xdatcar_a_whole_configuration_line_in_row_position_cuts_a_later_frame) {
    // Frame 1 is complete; frame 2 has one of its two rows, then a terminated whole configuration
    // line: the cut-middle error at frame 2 (Decided 25: only a terminated whole line is).
    const std::string input = "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n2\n"
                              "Direct configuration=     1\n0 0 0\n0 0 1\n"
                              "Direct configuration=     2\n0 0 0\nDirect configuration=     3\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("xdatcar");
    FA_CHECK(!scanner.push(input, true, refs, err));
    FA_CHECK(refs.size() == 1);
    FA_CHECK(err.frame == 2);
    FA_CHECK(err.text == "frame 2 is cut short, but only the last frame may be");
}

FA_TEST(scan_extxyz_a_count_past_2_64_never_completes_its_frame) {
    // 2^64 atoms saturate to 2^64 - 1: the frame never completes, so the input has no complete frame.
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("extxyz");
    FA_CHECK(!scanner.push("18446744073709551616\n\nFe 0 0 0\nFe 1 1 1\n", true, refs, err));
    FA_CHECK(refs.empty());
    FA_CHECK(err.text == "no complete frame");
}

FA_TEST(scan_xdatcar_a_species_count_sum_past_2_64_never_completes_its_frame) {
    // The counts sum to 2^64: it saturates, so the frame never completes. A wrapped sum would
    // be 0 atoms, and the frame would complete at its configuration line.
    const std::string input = "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe Fe\n18446744073709551615 1\n"
                              "Direct configuration=     1\n0 0 0\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("xdatcar");
    FA_CHECK(!scanner.push(input, true, refs, err));
    FA_CHECK(refs.empty());
    FA_CHECK(err.text == "no complete frame");
}

FA_TEST(scan_lammps_timestep_is_the_double_nearest_it_and_never_saturates) {
    // 2^63 is exact; 2^64 is past the 64-bit integers and still reports its nearest double.
    const auto dump = [](const std::string& step) {
        return "ITEM: TIMESTEP\n" + step + "\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n"
               "0 4\nITEM: ATOMS id x y z\n1 0 0 0\n";
    };
    const std::pair<std::string, double> cases[] = {
        {"9223372036854775808", 9.223372036854775808e18},
        {"18446744073709551616", 1.8446744073709551616e19},
        {"9007199254740993", 9007199254740992.0},  // 2^53 + 1 rounds to even
        {"123", 123.0},
        {std::string("1") + std::string(400, '0'), HUGE_VAL},  // past the double range: as JS does
    };
    for (const auto& [step, want] : cases) {
        std::vector<FrameRef> refs;
        ScanError err;
        Scanner scanner("lammps-dump");
        const std::string text = dump(step);
        FA_CHECK(scanner.push(text, true, refs, err));
        FA_CHECK(refs.size() == 1);
        if (refs.size() == 1) {
            FA_CHECK(refs[0].has_timestep);
            FA_CHECK(refs[0].timestep == want);
        }
    }
}

FA_TEST(scan_lammps_timestep_survives_a_resume_from_its_cursor) {
    // The TIMESTEP is saved in the cursor. Resumed inside the frame (one of its two atoms is
    // read), the frame keeps its exact value. The sniffing reads nine lines ahead, so the head
    // has ten.
    const std::string head = "ITEM: TIMESTEP\n9223372036854775808\nITEM: NUMBER OF ATOMS\n2\n"
                             "ITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\nITEM: ATOMS id x y z\n1 0 0 0\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner first("lammps-dump");
    FA_CHECK(first.push(head, false, refs, err));
    FA_CHECK(refs.empty());
    const Cursor cursor = first.cursor();
    FA_CHECK(cursor.offset == head.size());
    Scanner resumed("lammps-dump", &cursor);
    FA_CHECK(resumed.push(std::string_view("2 0 0 0\n"), true, refs, err));
    FA_CHECK(refs.size() == 1);
    if (refs.size() == 1) {
        FA_CHECK(refs[0].timestep == 9.223372036854775808e18);
    }
}

FA_TEST(scan_frame_text_refuses_a_span_past_the_input) {
    // A ref whose span ends past the input is refused, not read out of bounds.
    const std::string text = "ITEM: TIMESTEP\n4\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
                             "ITEM: ATOMS id x y z\n1 0 0 0\n";
    std::vector<FrameRef> refs;
    ScanError err;
    Scanner scanner("lammps-dump");
    FA_CHECK(scanner.push(text, true, refs, err));
    if (refs.size() == 1) {
        FrameRef bad = refs[0];
        bad.span.end = text.size() + 1;
        FA_CHECK_THROWS(frame_text(text, bad, "lammps-dump"), FormatError);
    }
}

// ---------------------------------------------------------------------------
// Canonical text: the blank lines of an XDATCAR header are dropped, except the
// title (line 0), which is kept even when blank (the spec's canonical text).
// ---------------------------------------------------------------------------

FA_TEST(scan_frame_text_drops_blank_xdatcar_header_lines_but_keeps_the_title) {
    // A blank species line at h+5 (VASP 4 shape after the drop), a blank title.
    const std::pair<std::string, std::string> cases[] = {
        {"\n1\n4 0 0\n0 4 0\n0 0 4\n\n0\nDirect configuration=\n",
         "\n1\n4 0 0\n0 4 0\n0 0 4\n0\nDirect configuration=\n"},
        {"t\n1\n4 0 0\n0 4 0\n0 0 4\n\n1\nDirect configuration=\n0.5 0.5 0.5\n",
         "t\n1\n4 0 0\n0 4 0\n0 0 4\n1\nDirect configuration=\n0.5 0.5 0.5\n"},
        {"\n1\n4 0 0\n0 4 0\n0 0 4\n\n1\nDirect configuration=\n0.5 0.5 0.5\n",
         "\n1\n4 0 0\n0 4 0\n0 0 4\n1\nDirect configuration=\n0.5 0.5 0.5\n"},
        // The owner's sample without its final LF: the only frame is read (T1), and its
        // canonical text still ends in one LF.
        {"\n1\n4 0 0\n0 4 0\n0 0 4\n\n0\nDirect configuration=",
         "\n1\n4 0 0\n0 4 0\n0 0 4\n0\nDirect configuration=\n"},
    };
    for (const auto& [input, canonical] : cases) {
        std::vector<FrameRef> refs;
        ScanError err;
        Scanner scanner("xdatcar");
        FA_CHECK(scanner.push(input, true, refs, err));
        FA_CHECK(refs.size() == 1);
        if (refs.size() == 1) {
            FA_CHECK(frame_text(input, refs[0], "xdatcar") == canonical);
        }
    }
}

// ---------------------------------------------------------------------------
// Window edges (ported from the audit's dt.cpp): the refs of a split input equal
// the refs of one push, with the splits on the 64 KiB window edges.
// ---------------------------------------------------------------------------

namespace {

struct Run {
    std::vector<FrameRef> refs;
    bool ok{true};
    ScanError err{};
    ScanEnd end{};
};

/// Feeds `input` to a scanner of `format` in pushes that end at `cuts`, the last push
/// final. Each push starts at the cursor's offset, so held bytes are fed again.
Run run_pieces(const char* format, const std::string& input, const std::vector<std::size_t>& cuts) {
    Run out;
    Scanner scanner(format);
    std::vector<std::size_t> ends = cuts;
    ends.push_back(input.size());
    for (std::size_t j = 0; j < ends.size(); ++j) {
        const auto from = static_cast<std::size_t>(scanner.cursor().offset);
        const std::string_view chunk = std::string_view(input).substr(from, ends[j] - from);
        if (!scanner.push(chunk, j + 1 == ends.size(), out.refs, out.err)) {
            out.ok = false;
            return out;
        }
    }
    out.end = scanner.end();
    return out;
}

bool same_run(const Run& a, const Run& b) {
    return a.ok == b.ok && a.refs == b.refs && a.err == b.err && a.end == b.end;
}

}  // namespace

FA_TEST(scan_cr_then_lf_split_across_the_64k_window_edge) {
    // "1\n", then a comment of 65533 bytes, then CR at byte 65535 and LF at 65536.
    const std::string text = "1\n" + std::string(65533, 'c') + "\r\n" + "Fe 0 0 0\n";
    const Run whole = run_pieces("extxyz", text, {});
    FA_CHECK(whole.ok);
    FA_CHECK(whole.refs.size() == 1);
    for (const std::vector<std::size_t>& cuts : {std::vector<std::size_t>{65535},
                                                 std::vector<std::size_t>{65536},
                                                 std::vector<std::size_t>{65537}}) {
        FA_CHECK(same_run(run_pieces("extxyz", text, cuts), whole));
    }
}

FA_TEST(scan_cr_only_and_crlf_over_64k_equal_split_pushes) {
    std::string cr;
    std::string crlf;
    for (int f = 0; f < 5000; ++f) {
        cr += "2\rc\rFe 0 0 0\rO 1 1 1\r";
        crlf += "2\r\nc\r\nFe 0 0 0\r\nO 1 1 1\r\n";
    }
    for (const std::string* text : {&cr, &crlf}) {
        const Run whole = run_pieces("extxyz", *text, {});
        FA_CHECK(whole.ok);
        FA_CHECK(whole.refs.size() == 5000);
        FA_CHECK(same_run(run_pieces("extxyz", *text, {65535, 65536, 65537}), whole));
        FA_CHECK(same_run(run_pieces("extxyz", *text, {65536, text->size() - 5}), whole));
    }
}

FA_TEST(scan_xdatcar_header_spanning_a_window_edge_equals_split_pushes) {
    // The title is long, so the header's scale, lattice and counts lines cross 65536.
    const std::string text = std::string(65520, 'T') + "\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\nFe O\n1 1\n" +
                             "Direct configuration=     1\n0.1 0.5 0.5\n0.5 0.5 0.5\n";
    const Run whole = run_pieces("xdatcar", text, {});
    FA_CHECK(whole.ok);
    FA_CHECK(whole.refs.size() == 1);
    for (const std::vector<std::size_t>& cuts : {std::vector<std::size_t>{65536},
                                                 std::vector<std::size_t>{65530},
                                                 std::vector<std::size_t>{65537}}) {
        FA_CHECK(same_run(run_pieces("xdatcar", text, cuts), whole));
    }
}

FA_TEST(scan_error_in_a_later_window_equals_split_pushes) {
    // Frames of 14 bytes until past 131072 bytes; the bad frame is the last one.
    std::string text;
    for (int f = 0; f < 12000; ++f) {
        text += "1\nc\nFe 0 0 0\n";
    }
    text += "2\nc\nFe 0 0 0\n1\nc\nO 1 1 1\n";
    const Run whole = run_pieces("extxyz", text, {});
    FA_CHECK(!whole.ok);
    FA_CHECK(whole.err.frame == 12001);
    // The error names the line that decided it: the bare "1" on line 36004 (3 lines a frame, then
    // "2", "c", "Fe 0 0 0" on 36001 to 36003).
    FA_CHECK(whole.err.line == 36004);
    FA_CHECK(same_run(run_pieces("extxyz", text, {65536, 131072}), whole));
    FA_CHECK(same_run(run_pieces("extxyz", text, {131071, text.size() - 3}), whole));
}

// Decided 27: a blank unterminated tail after complete frames changes nothing, whatever the split,
// and a tail that is not blank (or not at a line start) is still a line.
FA_TEST(scan_a_blank_unterminated_tail_is_no_line_under_any_split) {
    const std::string frame = "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n1\nDirect configuration=     1\n0 0 0\n";
    const std::string text = frame + "   \t ";
    const Run whole = run_pieces("xdatcar", text, {});
    FA_CHECK(whole.ok);
    FA_CHECK(whole.refs.size() == 1);
    FA_CHECK(!whole.end.dropped_tail);
    for (std::size_t cut = 1; cut < text.size(); ++cut) {
        FA_CHECK(same_run(run_pieces("xdatcar", text, {cut}), whole));
    }
    // The same tail after an open frame drops that frame: the frame is cut at the last line end.
    const std::string open =
        frame + "Fe\n1.0\n1 0 0\n0 1 0\n0 0 1\nFe\n2\nDirect configuration=     2\n0 0 0\n   ";
    const Run cut_run = run_pieces("xdatcar", open, {});
    FA_CHECK(cut_run.ok);
    FA_CHECK(cut_run.refs.size() == 1);
    FA_CHECK(cut_run.end.dropped_tail);
    // A non-blank unterminated tail is still a line (it cuts the frame the same way).
    const Run line_run = run_pieces("xdatcar", frame + "x", {});
    FA_CHECK(line_run.ok);
    FA_CHECK(line_run.refs.size() == 1);
    FA_CHECK(line_run.end.dropped_tail);
}

FA_TEST_MAIN()
