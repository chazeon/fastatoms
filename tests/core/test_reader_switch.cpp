// SPDX-License-Identifier: MIT
// The behaviour changes of the reader switch (the owner's list, items 1 to 19; item
// 15 is not a change). The multi-frame readers (extended XYZ, LAMMPS dump, XDATCAR)
// frame their input with the scanner and parse each frame. Each test names the item
// it checks, so a failure points at the approved change it belongs to.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "fastatoms/core/atoms.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/io/lammps.hpp"
#include "fastatoms/io/scan.hpp"
#include "fastatoms/io/vasp.hpp"
#include "fastatoms/io/xyz.hpp"
#include "fastatoms/util/text.hpp"
#include "testing.hpp"

using fastatoms::Atoms;
using fastatoms::Value;
using fastatoms::io::FormatError;
namespace util = fastatoms::util;
using namespace fastatoms::io;

namespace {

/// The message of the FormatError that `body` throws, or "" when it does not throw.
std::string error_text(const std::function<void()>& body) {
    try {
        body();
    } catch (const FormatError& error) {
        return error.what();
    }
    return {};
}

/// The refs of `text` in `layout`, from one final push of the scanner.
std::vector<scan::FrameRef> refs_of(std::string_view text, std::string_view layout) {
    scan::Scanner scanner{std::string(layout)};
    std::vector<scan::FrameRef> refs;
    scan::ScanError error;
    if (!scanner.push(text, true, refs, error)) {
        throw FormatError(error.text);
    }
    return refs;
}

/// Options with an "index" key, as `read` takes it.
Value index_options(std::int64_t index) {
    return Value(Value::Map{{"index", Value(index)}});
}

const char* kDumpFrame =
    "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
    "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";

/// A fixed-cell XDATCAR with one Fe atom per frame; `config` is the configuration line.
std::string xdatcar_one(const std::string& config) {
    return "title\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\nFe\n1\n" + config + "\n0.25 0.25 0.25\n";
}

}  // namespace

// Item 1: a lone CR is a line end (the scanner's line rule), in all three readers.
FA_TEST(item01_lone_cr_is_a_line_end) {
    const auto frames = read_all("2\rc\rFe 0 0 0\rO 1 1 1\r", "extxyz");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 2);
    FA_CHECK(frames[0].info()["comment"].as_string() == "c");

    std::string dump = kDumpFrame;
    for (char& c : dump) {
        if (c == '\n') {
            c = '\r';
        }
    }
    FA_CHECK(read_all(dump, "lammps-dump").size() == 1);

    std::string xdatcar = xdatcar_one("Direct configuration=     1");
    for (char& c : xdatcar) {
        if (c == '\n') {
            c = '\r';
        }
    }
    const auto xd = read_all(xdatcar, "xdatcar");
    FA_CHECK(xd.size() == 1);
    FA_CHECK(xd[0].size() == 1);
}

// Item 2: \v and \f are not field separators (S5). A value that holds one is not a
// number, so the frame is an error, not split into two fields.
FA_TEST(item02_vertical_tab_and_form_feed_are_not_separators) {
    FA_CHECK(!error_text([] { (void)read_all("2\nc\nFe 0 0 0\nO 1\v2 3 4\n", "extxyz"); }).empty());
    FA_CHECK(!error_text([] { (void)read_all("2\nc\nFe 0 0 0\nO 1\f2 3 4\n", "extxyz"); }).empty());
    // The same row with a space is two fields' worth of text, and reads.
    FA_CHECK(read_all("1\nc\nFe 0 0 0\n", "extxyz").size() == 1);

    // In a dump the column names keep a \v, so the row has one field too many.
    const std::string dump =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id\vtype x y z\n1 1 0 0 0\n";
    FA_CHECK(!error_text([&] { (void)read_all(dump, "lammps-dump"); }).empty());

    // In an XDATCAR row, \v leaves a 2-field row: the row is short, not three numbers.
    // It is followed by another row, so the error is the short row's, not a cut.
    const std::string xd =
        "title\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\nFe\n2\nDirect configuration=     1\n"
        "0.25\v0.25 0.25\n0.5 0.5 0.5\n";
    FA_CHECK(error_text([&] { (void)read_all(xd, "xdatcar"); }).find(
                 "frame 1 has a row with 2 fields, but each row has 3 fields") !=
             std::string::npos);
}

// Item 3: a UTF-8 BOM at the start of the input is skipped (extended XYZ used to
// error on it); the offsets still count it. A BOM at the start of another line is
// text, kept in that line's content.
FA_TEST(item03_bom_is_skipped_and_counted_in_offsets) {
    const std::string text = "\xEF\xBB\xBF" "1\nc\nFe 0 0 0\n";
    FA_CHECK(read_all(text, "extxyz").size() == 1);
    const auto refs = refs_of(text, "extxyz");
    FA_CHECK(refs.size() == 1);
    FA_CHECK(refs[0].span.start == 3);

    const auto frames = read_all("1\n\xEF\xBB\xBF" "c\nFe 0 0 0\n", "extxyz");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].info()["comment"].as_string() == "\xEF\xBB\xBF" "c");
}

// Item 4: a blank extended XYZ row is skipped: a blank line is never a row.
FA_TEST(item04_blank_extxyz_row_is_skipped) {
    const auto frames = read_all("2\nc\nFe 0 0 0\n\nO 1 1 1\n", "extxyz");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 2);
    FA_CHECK(frames[0].symbol(1) == "O");
}

// Item 5: a truncated last extended XYZ frame is dropped at the end of the input.
FA_TEST(item05_truncated_last_extxyz_frame_is_dropped) {
    const auto frames = read_all("1\nc\nFe 0 0 0\n2\nc\nO 1 1 1\n", "extxyz");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].symbol(0) == "Fe");
}

// Item 6: a count is digits only. "2 junk" is not a count, so it does not start a frame.
FA_TEST(item06_count_is_digits_only) {
    const std::string junk = "1\nc\nFe 0 0 0\n2 junk\nc\nFe 0 0 0\nO 1 1 1\n";
    FA_CHECK(error_text([&] { (void)read_all(junk, "extxyz"); }).find(
                 "frame 2 should start with an atom count") != std::string::npos);
    FA_CHECK(error_text([] { (void)read_all("+1\nc\nFe 0 0 0\n", "extxyz"); }).find(
                 "no complete frame") != std::string::npos);

    const std::string timestep =
        "ITEM: TIMESTEP\n0 junk\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n"
        "0 4\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(error_text([&] { (void)read_all(timestep, "lammps-dump"); }).find(
                 "ITEM: TIMESTEP block with no number") != std::string::npos);
    const std::string count =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2 junk\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n"
        "0 4\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(error_text([&] { (void)read_all(count, "lammps-dump"); }).find(
                 "NUMBER OF ATOMS block with no count") != std::string::npos);
}

// Item 7: a VEC line is VEC1, VEC2 or VEC3 (S2). VECTOR is not one, and a fourth
// VEC line is a line that starts no frame.
FA_TEST(item07_vec_lines_are_vec1_to_vec3_only) {
    const auto frames = read_all("1\nc\nFe 0 0 0\nVEC1 4 0 0\nVEC2 0 4 0\nVEC3 0 0 4\n", "extxyz");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].cell().matrix().m[0] == 4.0);
    FA_CHECK(frames[0].cell().matrix().m[8] == 4.0);

    FA_CHECK(error_text([] { (void)read_all("1\nc\nFe 0 0 0\nVECTOR 4 0 0\n", "extxyz"); }).find(
                 "frame 2 should start with an atom count") != std::string::npos);
    FA_CHECK(error_text([] {
                 (void)read_all("1\nc\nFe 0 0 0\nVEC1 4 0 0\nVEC2 0 4 0\nVEC3 0 0 4\nVEC1 1 0 0\n",
                                "extxyz");
             }).find("frame 2 should start with an atom count") != std::string::npos);
}

// Item 8: a short row waits for the row after it (or the cut). A short row followed
// by another row is an error; a short last row is a cut frame, not an error.
FA_TEST(item08_short_row_waits_for_the_next_row) {
    // Three atoms declared: the short row (2) is followed by a row, so it is the R-a error.
    FA_CHECK(error_text([] { (void)read_all("3\nc\nFe 0 0 0\nO 1 1\nO 1 1 1\nO 1 1 1\n", "extxyz"); })
                 .find("frame 1 has a row with 3 fields, but") != std::string::npos);
    FA_CHECK(error_text([] { (void)read_all("1\nc\nFe 0 0\n", "extxyz"); }).find(
                 "no complete frame") != std::string::npos);
}

// Item 9: "ITEM:ATOMS" with no space is the same block as "ITEM: ATOMS" (dumpHeader e).
FA_TEST(item09_item_colon_needs_no_space) {
    const std::string tight =
        "ITEM:TIMESTEP\n0\nITEM:NUMBER OF ATOMS\n1\nITEM:BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM:ATOMS id type x y z\n1 1 0 0 0\n";
    const auto frames = read_all(tight, "lammps-dump");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 1);
}

// Item 10: a row past NUMBER OF ATOMS is an error, not ignored.
FA_TEST(item10_extra_dump_rows_are_errors) {
    const std::string extra =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n2 1 1 1 1\n";
    FA_CHECK(error_text([&] { (void)read_all(extra, "lammps-dump"); }).find(
                 "more atom rows than its ITEM: NUMBER OF ATOMS declares") != std::string::npos);
}

// Item 11: an ITEM: line ends the ATOMS block (it is not a row), and in BOX BOUNDS
// it is an error before the third row.
FA_TEST(item11_item_lines_end_atoms_and_are_errors_in_box) {
    const std::string short_atoms =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\nITEM: TIMESTEP\n1\n";
    FA_CHECK(error_text([&] { (void)read_all(short_atoms, "lammps-dump"); }).find(
                 "is cut short, but only the last frame may be") != std::string::npos);
    const std::string box_two =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(error_text([&] { (void)read_all(box_two, "lammps-dump"); }).find(
                 "BOX BOUNDS block with 2 lines, but it needs 3") != std::string::npos);
}

// Item 12: a dump with no BOX BOUNDS at the end of the input is a cut frame: dropped.
FA_TEST(item12_dump_without_box_at_eof_is_dropped) {
    const std::string text =
        std::string(kDumpFrame) +
        "ITEM: TIMESTEP\n1\nITEM: NUMBER OF ATOMS\n1\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    const auto frames = read_all(text, "lammps-dump");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].info().find("truncated") != nullptr);
}

// Item 13: a dump frame ends at the line that completes it. The blocks after it
// (TIME, UNITS) are not in its span; TIME opens the next frame.
FA_TEST(item13_dump_frame_ends_at_its_last_line) {
    const std::string after = std::string(kDumpFrame) + "ITEM: TIME\n0.5\n";
    const auto refs = refs_of(after + kDumpFrame, "lammps-dump");
    FA_CHECK(refs.size() == 2);
    FA_CHECK(refs[0].span.end == std::string(kDumpFrame).size());
    FA_CHECK(refs[1].span.start == std::string(kDumpFrame).size());
    // A trailing TIME block with no frame after it is a cut frame at the end.
    FA_CHECK(read_all(after, "lammps-dump").size() == 1);
}

// Item 14: the configuration line is `Direct configuration=` or `Cartesian
// configuration=`, exactly: case as written, the '=' required.
FA_TEST(item14_configuration_line_is_exact) {
    FA_CHECK(read_all(xdatcar_one("Direct configuration=     1"), "xdatcar").size() == 1);
    FA_CHECK(read_all(xdatcar_one("Cartesian configuration=     1"), "xdatcar").size() == 1);
    FA_CHECK(read_all(xdatcar_one("Direct configuration="), "xdatcar").size() == 1);
    FA_CHECK(!error_text([] { (void)read_all(xdatcar_one("direct configuration=     1"), "xdatcar"); })
                  .empty());
    FA_CHECK(!error_text([] { (void)read_all(xdatcar_one("Direct configuration     1"), "xdatcar"); })
                  .empty());
    FA_CHECK(!error_text([] { (void)read_all(xdatcar_one("configuration=     1"), "xdatcar"); })
                  .empty());
}

// Item 15 (not a change, the owner kept it): Fortran D exponents stay accepted in the
// XDATCAR scale and lattice reals.
FA_TEST(item15_fortran_d_exponents_stay_accepted) {
    const std::string text =
        "title\n1.0D0\n 4.0D0 0 0\n 0 4.0 0\n 0 0 4.0\nFe\n1\nDirect configuration=     1\n"
        "0.25 0.25 0.25\n";
    const auto frames = read_all(text, "xdatcar");
    FA_CHECK(frames.size() == 1);
    FA_CHECK_CLOSE(frames[0].cell().matrix().m[0], 4.0, 1e-12);
}

// Item 16: a blank XDATCAR row is skipped, not an error.
FA_TEST(item16_blank_xdatcar_row_is_skipped) {
    const std::string text =
        "title\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\nFe\n2\nDirect configuration=     1\n0.1 0.5 0.5\n\n"
        "0.5 0.5 0.5\n";
    const auto frames = read_all(text, "xdatcar");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 2);
    FA_CHECK_CLOSE(frames[0].position(0).x, 0.4, 1e-12);
}

// Item 17: text after the last XDATCAR frame's rows is an error, not dropped.
FA_TEST(item17_trailing_junk_after_the_last_xdatcar_frame_is_an_error) {
    // Two surplus lines are the error (the spec's surplus row, U-A4-R-c-xdatcar-surplus-row).
    const std::string text = xdatcar_one("Direct configuration=     1") + "junk\nmore\n";
    FA_CHECK(error_text([&] { (void)read_all(text, "xdatcar"); }).find(
                 "frame 1 has more atom rows than its counts line gives (1)") != std::string::npos);
    // A single last line begins a cut frame, not an error (Decided 26): frame 1 is read, flagged.
    const auto frames = read_all(xdatcar_one("Direct configuration=     1") + "junk\n", "xdatcar");
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames.empty() || frames[0].info().find("truncated") != nullptr);
}

// Item 18: a blank XDATCAR title after a frame starts a header (R19a), so the frame
// after it is read.
FA_TEST(item18_blank_xdatcar_title_after_a_frame_is_a_header) {
    const std::string first = xdatcar_one("Direct configuration=     1");
    const std::string second = "\n" + first.substr(first.find('\n') + 1);
    const auto frames = read_all(first + second, "xdatcar");
    FA_CHECK(frames.size() == 2);
}

// Item 19: format by content reads the first non-blank line only (sniff), so a dump
// whose ITEM: TIMESTEP is not the first non-blank line is not detected as one.
FA_TEST(item19_content_sniff_reads_the_first_non_blank_line) {
    FA_CHECK(guess_format("", "ITEM: TIMESTEP\n0\n") == "lammps-dump");
    FA_CHECK(guess_format("", "\n  ITEM: TIMESTEP\n0\n") == "lammps-dump");
    FA_CHECK(guess_format("traj", "# c\nITEM: TIMESTEP\n0\n") != "lammps-dump");
    FA_CHECK(scan::sniff("# c\nITEM: TIMESTEP\n0\n", true) == "none");
    // An XDATCAR is found by its content too, with no name to say so.
    FA_CHECK(guess_format("", xdatcar_one("Direct configuration=     1")) == "xdatcar");
}

// Index and partial reads: `read` frames the whole input but parses only frame k, so
// a broken frame elsewhere does not stop the read of a good one.
FA_TEST(read_one_frame_parses_only_that_frame) {
    const std::string text = "1\nc\nQq 0 0 0\n1\nc\nFe 0 0 0\n";
    FA_CHECK(read(text, "extxyz", index_options(1)).symbol(0) == "Fe");
    FA_CHECK(read(text, "extxyz").symbol(0) == "Fe");
    FA_CHECK(!error_text([&] { (void)read(text, "extxyz", index_options(0)); }).empty());
    FA_CHECK(!error_text([&] { (void)read_all(text, "extxyz"); }).empty());

    const std::string dump = std::string(kDumpFrame) + kDumpFrame;
    FA_CHECK(read(dump, "lammps-dump", index_options(0)).size() == 1);
    FA_CHECK(!error_text([&] { (void)read(dump, "lammps-dump", index_options(2)); }).empty());

    const std::string xd = xdatcar_one("Direct configuration=     1") +
                           xdatcar_one("Direct configuration=     2");
    FA_CHECK(read(xd, "xdatcar", index_options(0)).size() == 1);
}

// The file's last newline removed (the file's last line is cut).
std::string without_final_lf(std::string text) {
    if (!text.empty() && text.back() == '\n') {
        text.pop_back();
    }
    return text;
}

std::string repo_data(const char* relative) {
    return util::read_text_file(std::string(FASTATOMS_TEST_DATA) + "/" + relative);
}

// A multi-frame file missing only its final newline drops its last frame (T1), and that
// is always flagged: info["truncated"] on the last kept frame, for all three formats.
FA_TEST(truncated_last_frame_is_always_flagged_for_all_three_layouts) {
    struct Case {
        const char* file;
        const char* format;
        Value options;
    };
    const Case cases[] = {
        {"xyz/multi.xyz", "extxyz", Value()},
        {"vasp/XDATCAR_fixed", "xdatcar", Value()},
        {"lammps/orthogonal_scaled.lammpstrj", "lammps-dump", Value()},
    };
    for (const Case& c : cases) {
        const std::string full = repo_data(c.file);
        const auto whole = read_all(full, c.format, c.options);
        FA_CHECK(whole.size() >= 2);
        if (whole.size() < 2) {
            continue;
        }
        FA_CHECK(whole.back().info().find("truncated") == nullptr);

        const std::string cut = without_final_lf(full);
        const auto kept = read_all(cut, c.format, c.options);
        FA_CHECK(kept.size() == whole.size() - 1);
        if (kept.size() + 1 == whole.size()) {
            FA_CHECK(kept.back().info().find("truncated") != nullptr);
            // Frame k of the cut file is the same frame as in the whole file.
            FA_CHECK(kept.back().size() == whole[kept.size() - 1].size());
        }
        // read() with the default index names the last kept frame, flagged too.
        const Atoms last = read(cut, c.format, c.options);
        FA_CHECK(last.info().find("truncated") != nullptr);
    }
}

// Item 4 (audit finding 3): XDATCAR header errors name file lines, not lines of the
// header's own text or of the frame.
FA_TEST(xdatcar_header_errors_name_file_lines) {
    // Frame 1 (fixed header, one atom, lines 1-9). Frame 2 has its own header at line 10.
    const std::string frame1 =
        "title\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\nFe\n1\nDirect configuration=     1\n0.25 0.25 0.25\n";
    const std::string frame2 = "t2\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\nQq\n1\nDirect configuration=     2\n"
                               "0.5 0.5 0.5\n";
    // Species Qq is on line 15 of the file (10 + 5).
    FA_CHECK(error_text([&] { (void)read_all(frame1 + frame2, "xdatcar"); }).find("line 15:") !=
             std::string::npos);
    // The same frame with the scale 0.0 is on line 11 (10 + 1).
    std::string scale = frame1 + frame2;
    scale.replace(scale.find("t2\n1.0\n"), 7, "t2\n0.0\n");
    FA_CHECK(error_text([&] { (void)read_all(scale, "xdatcar"); }).find("line 11:") !=
             std::string::npos);
    // Leading blank lines move the file lines: the title is line 3, so its species Qq is line 8.
    std::string leading = frame1;
    leading.replace(leading.find("Fe\n"), 3, "Qq\n");
    FA_CHECK(error_text([&] { (void)read_all("\n\n" + leading, "xdatcar"); }).find("line 8:") !=
             std::string::npos);
    // VASP 4 header with no species line: the error is on the title line, file-absolute.
    const std::string vasp4 =
        "\n\nQq\n1.0\n 4 0 0\n 0 4 0\n 0 0 4\n1\nDirect configuration=     1\n0.25 0.25 0.25\n";
    FA_CHECK(error_text([&] { (void)read_all(vasp4, "xdatcar"); }).find(
                 "vasp: line 3: VASP 4 file without a species line") != std::string::npos);
}

// Item 5 (audit finding 4): framing errors name the line that decided them.
FA_TEST(framing_errors_name_the_deciding_line) {
    // Frame 2 declares two atoms, has one, and the bare integer on line 7 ends it.
    const std::string extxyz = "1\nc\nFe 0 0 0\n2\nc\nFe 0 0 0\n1\nc\nO 1 1 1\n";
    FA_CHECK(error_text([&] { (void)read_all(extxyz, "extxyz"); }).find(
                 "xyz: line 7: frame 2 is cut short, but only the last frame may be") !=
             std::string::npos);
    // Nothing decides a file with no complete frame: the message names no line.
    FA_CHECK(error_text([] { (void)read_all("1\n", "extxyz"); }) == "xyz: no complete frame");

    // Frame 2 of the dump has one row of two, and the next TIMESTEP (line 21) decides it.
    const std::string dump = std::string(kDumpFrame) +
                             "ITEM: TIMESTEP\n1\nITEM: NUMBER OF ATOMS\n2\n"
                             "ITEM: BOX BOUNDS pp pp pp\n0 4\n0 4\n0 4\n"
                             "ITEM: ATOMS id type x y z\n1 1 0 0 0\nITEM: TIMESTEP\n2\n";
    FA_CHECK(error_text([&] { (void)read_all(dump, "lammps-dump"); }).find(
                 "LAMMPS dump: line 21: frame 2 is cut short") != std::string::npos);
}

// Plain XYZ (format "xyz") reads the same framing as extended XYZ, so a Properties=
// key sets the row width of its frames (audit finding 6, documented in xyz.hpp).
FA_TEST(plain_xyz_framing_follows_properties_widths) {
    // Properties= makes a row six fields wide, so a four-field row is cut (no frame).
    FA_CHECK(error_text([] {
                 (void)read_all("1\nProperties=species:S:1:pos:R:3:x:R:2\nFe 0 0 0\n", "xyz");
             }) == "xyz: no complete frame");
    FA_CHECK(read_all("1\nProperties=species:S:1:pos:R:3:x:R:2\nFe 0 0 0 1 2\n", "xyz").size() == 1);
}

// A blank species line at h+5 is no species line: the canonical text drops it, so the frame
// reads as VASP 4, with its elements from the title (as VASP 4 files do).
FA_TEST(xdatcar_blank_species_line_reads_as_vasp4) {
    const std::string text =
        "Fe\n1.0\n4.0 0.0 0.0\n0.0 4.0 0.0\n0.0 0.0 4.0\n\n1\nDirect configuration=     1\n0.5 0.5 0.5\n";
    const auto frames = read_all(text, "xdatcar");
    FA_CHECK(frames.size() == 1);
    if (frames.size() == 1) {
        FA_CHECK(frames[0].symbol(0) == "Fe");
        FA_CHECK(frames[0].string_array("labels") == std::vector<std::string>{"Fe"});
    }
    // A title that names no element is the VASP 4 unknown-element error.
    const std::string bad = "Qq\n1.0\n4.0 0.0 0.0\n0.0 4.0 0.0\n0.0 0.0 4.0\n\n1\n"
                            "Direct configuration=     1\n0.5 0.5 0.5\n";
    FA_CHECK(error_text([&] { (void)read_all(bad, "xdatcar"); }).find(
                 "VASP 4 file without a species line") != std::string::npos);
}

// A fixed-cell header is shared by every frame, so its errors name the same file line whichever
// frame is read: line 2 (the scale), or 4 after two leading blank lines; CRLF counts once per line.
FA_TEST(xdatcar_fixed_header_errors_name_the_same_line_for_every_frame) {
    const std::string header = "title\n0.0\n 4 0 0\n 0 4 0\n 0 0 4\nFe\n1\n";
    const std::string frame = "Direct configuration=     1\n0.25 0.25 0.25\n";
    const std::string three = header + frame + frame + frame;

    struct Case {
        const char* what;
        std::string text;
        const char* line;
    };
    auto crlf = [](std::string s) {
        std::string out;
        for (const char c : s) {
            if (c == '\n') {
                out += '\r';
            }
            out += c;
        }
        return out;
    };
    const Case cases[] = {
        {"plain", three, "line 2:"},
        {"two leading blanks", "\n\n" + three, "line 4:"},
        {"CRLF", crlf(three), "line 2:"},
        {"CRLF, two leading blanks", crlf("\n\n" + three), "line 4:"},
    };
    for (const Case& c : cases) {
        for (std::int64_t k = 0; k < 3; ++k) {
            const std::string message = error_text([&] { (void)read(c.text, "xdatcar", index_options(k)); });
            FA_CHECK(message.find(c.line) != std::string::npos);
        }
    }
}

// The truncated flag replaces a comment's own "truncated" key instead of adding a second one.
FA_TEST(truncated_flag_replaces_a_comment_key_of_the_same_name) {
    const auto frames = read_all("1\ntruncated=F\nH 0 0 0\n1\nc\nH 0 0", "extxyz");
    FA_CHECK(frames.size() == 1);
    if (frames.size() == 1) {
        std::size_t count = 0;
        for (const auto& item : frames[0].info().as_map()) {
            if (item.first == "truncated") {
                ++count;
                FA_CHECK(item.second.is_bool() && item.second.as_bool());
            }
        }
        FA_CHECK(count == 1);
    }
}

// Decided 27: a blank (spaces and tabs) unterminated last line is no line. XDATCAR_variable cut at
// these offsets ends in a blank tail inside the second frame's header: frame 1 is read, flagged.
FA_TEST(decided27_blank_unterminated_tail_keeps_the_complete_frame) {
    const std::string full = repo_data("vasp/XDATCAR_variable");
    for (const std::size_t n : {std::size_t(476), std::size_t(477), std::size_t(478),
                                std::size_t(540), std::size_t(541), std::size_t(542),
                                std::size_t(604), std::size_t(605), std::size_t(606)}) {
        const auto frames = read_all(full.substr(0, n), "xdatcar");
        FA_CHECK(frames.size() == 1);
        if (frames.size() == 1) {
            FA_CHECK(frames[0].info().find("truncated") != nullptr);
        }
    }
}

// Item 20: a one-frame POSCAR with no name is guessed from its content and read. Its
// species line may hold labels (VASP 5), elements, or nothing (VASP 4). Without a
// configuration= line it is not an XDATCAR, even when the head stops at its "Direct" line.
FA_TEST(item20_poscar_content_guess_and_read) {
    const std::string labels =
        "unique labels\n1.0\n  8.4 0.0 0.0\n  0.0 8.4 0.0\n  0.0 0.0 8.4\n"
        "Mg1 Mg2 Mg3 Mg4 O1 O2 O3 O4\n1 1 1 1 1 1 1 1\nDirect\n"
        "0.0 0.0 0.0\n0.5 0.0 0.0\n0.0 0.5 0.0\n0.0 0.0 0.5\n"
        "0.5 0.5 0.0\n0.5 0.0 0.5\n0.0 0.5 0.5\n0.5 0.5 0.5\n";
    FA_CHECK(guess_format("", labels) == "vasp");
    const Atoms a = read(labels, guess_format("", labels));
    FA_CHECK(a.size() == 8);
    FA_CHECK((a.string_array("labels") ==
              std::vector<std::string>{"Mg1", "Mg2", "Mg3", "Mg4", "O1", "O2", "O3", "O4"}));
    FA_CHECK(a.symbol(0) == "Mg" && a.symbol(7) == "O");

    // Element species, VASP 4 (no species line), Cartesian, Selective dynamics and CRLF.
    const std::string elements = "t\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nCartesian\n0 0 0\n2 2 2\n";
    FA_CHECK(read(elements, guess_format("", elements)).size() == 2);
    const std::string vasp4 = "t\n1.0\n4 0 0\n0 4 0\n0 0 4\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n";
    FA_CHECK(read(vasp4, guess_format("", vasp4)).size() == 2);
    const std::string selective = "t\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe_pv\n1\nSelective dynamics\nDirect\n"
                                  "0 0 0 T T T\n";
    FA_CHECK(read(selective, guess_format("", selective)).size() == 1);
    std::string crlf = labels;
    for (std::size_t at = crlf.find('\n'); at != std::string::npos; at = crlf.find('\n', at + 2)) {
        crlf.insert(at, "\r");
    }
    FA_CHECK(read(crlf, guess_format("", crlf)).size() == 8);

    // A head that stops at the "Direct" line is still a POSCAR, not an XDATCAR.
    const std::string head = labels.substr(0, labels.find("0.0 0.0 0.0"));
    FA_CHECK(guess_format("", head) == "vasp");
    // A blank title is an XDATCAR header's (the spec's blank-title rule), not a POSCAR's.
    FA_CHECK(guess_format("", "\n" + labels) != "vasp");

    // A real XDATCAR (with its configuration line) is still an XDATCAR.
    const std::string xd = xdatcar_one("Direct configuration=     1");
    FA_CHECK(guess_format("", xd) == "xdatcar");
    FA_CHECK(read(xd, guess_format("", xd)).size() == 1);
}

// Item 21: a head that is only a prefix of the input (guess_format's final = false).
// gemmy passes the first 4096 chars of a file: a POSCAR whose species line runs past
// that must not sniff as a cut XDATCAR, and a prefix of a real layout must still
// guess its own format.
FA_TEST(item21_prefix_heads_are_not_whole_inputs) {
    // A POSCAR with unique labels, 800 atoms: the species line is longer than 4096 chars.
    std::string species;
    std::string counts;
    std::string rows;
    for (int i = 0; i < 800; ++i) {
        species += "Mg" + std::to_string(i) + " ";
        counts += "1 ";
        rows += "0.0 0.0 0.0\n";
    }
    species.pop_back();
    counts.pop_back();
    const std::string poscar = "unique labels\n1.0\n 8 0 0\n 0 8 0\n 0 0 8\n" + species + "\n" + counts +
                               "\nDirect\n" + rows;
    FA_CHECK(poscar.size() > 4096);
    const std::string prefix = poscar.substr(0, 4096);
    // The head is cut inside the species line: no format, not an XDATCAR.
    FA_CHECK(guess_format("", prefix, false) == "");
    // The whole text is still a POSCAR.
    FA_CHECK(guess_format("", poscar) == "vasp");

    // A real XDATCAR cut inside its last row (more than 10 complete lines): still an XDATCAR.
    const std::string xd = xdatcar_one("Direct configuration=     1") +
                           "Direct configuration=     2\n0.1 0.1 0.1\n0.2 0.2 0.2\n0.3 0.3 0.3\n"
                           "Direct configuration=     3\n0.1 0.1 0.1\n0.2 0.2 0.2\n0.3 0.3 0.3\n";
    FA_CHECK(guess_format("", xd, false) == "xdatcar");
    FA_CHECK(guess_format("", xd.substr(0, xd.size() - 5), false) == "xdatcar");

    // Prefixes of a dump and of an extended XYZ still guess their formats.
    const std::string dump = std::string(kDumpFrame) + kDumpFrame;
    FA_CHECK(guess_format("", dump.substr(0, dump.size() - 7), false) == "lammps-dump");
    std::string xyz;
    for (int f = 0; f < 4; ++f) {
        xyz += "3\nc\nFe 0 0 0\nO 1 1 1\nH 2 2 2\n";
    }
    FA_CHECK(guess_format("", xyz.substr(0, xyz.size() - 6), false) == "extxyz");
    // The whole-input default is unchanged for the same text.
    FA_CHECK(guess_format("", xd, true) == "xdatcar");
}

// Item 22 (Decided 28): a complete (terminated) last line is never a configuration-line
// prefix. Only an unterminated last line is cut short, so a terminated bare "Direct" is a
// complete line: no XDATCAR evidence for sniff, and in the XDATCAR machine a row like any other.
FA_TEST(item22_terminated_configuration_word_is_a_complete_line) {
    const std::string head =
        "unique labels\n1.0\n  8.4 0.0 0.0\n  0.0 8.4 0.0\n  0.0 0.0 8.4\n"
        "Mg1 Mg2 Mg3 Mg4 O1 O2 O3 O4\n1 1 1 1 1 1 1 1\n";
    // A POSCAR head ending in a terminated "Direct" line is not an XDATCAR.
    FA_CHECK(scan::sniff(head + "Direct\n", true) != "xdatcar");
    // An unterminated "Direct", or "Direct conf", is still a cut configuration prefix.
    FA_CHECK(scan::sniff(head + "Direct", true) == "xdatcar");
    FA_CHECK(scan::sniff(head + "Direct conf", true) == "xdatcar");

    // XDATCAR rows followed by a terminated "Direct" or "Direct configuration" line: a
    // complete line with fewer than three fields, judged as a row. It is an error when a
    // row follows it, not a silent cut tail.
    const std::string frame = "title\n1.0\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\n";
    FA_CHECK(error_text([&] {
                 (void)read_all(frame + "Direct configuration=     1\n0.25 0.25 0.25\nDirect\n0.5 0.5 0.5\n",
                                "xdatcar");
             }).find("has a row with 1 fields") != std::string::npos);
    FA_CHECK(error_text([&] {
                 (void)read_all(frame + "Direct configuration=     1\n0.25 0.25 0.25\nDirect configuration\n0.5 0.5 0.5\n",
                                "xdatcar");
             }).find("has a row with 2 fields") != std::string::npos);
    // At the end of the input the open frame is cut, as before: its only frame is dropped, so
    // the input has no complete frame.
    FA_CHECK(error_text([&] {
                 (void)read_all(frame + "Direct configuration=     1\n0.25 0.25 0.25\nDirect\n", "xdatcar");
             }).find("no complete frame") != std::string::npos);
}

FA_TEST_MAIN()
