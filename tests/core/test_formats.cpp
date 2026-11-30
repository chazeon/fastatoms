// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastatoms/core/atoms.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/util/line_index.hpp"
#include "testing.hpp"

using namespace fastatoms;
using namespace fastatoms::io;

namespace {

bool have_format(const char* name) {
    const auto available = available_formats();
    return std::find(available.begin(), available.end(), name) != available.end();
}

}  // namespace

FA_TEST(guess_format_from_names) {
    const auto available = available_formats();
    const auto have = [&](const char* f) {
        return std::find(available.begin(), available.end(), f) != available.end();
    };
    if (have("vasp")) {
        FA_CHECK(guess_format("POSCAR") == "vasp");
        FA_CHECK(guess_format("run/CONTCAR") == "vasp");
        FA_CHECK(guess_format("POSCAR-001") == "vasp");
        FA_CHECK(guess_format("SPOSCAR") == "vasp");
        FA_CHECK(guess_format("Fe.vasp") == "vasp");
        FA_CHECK(guess_format("XDATCAR") == "xdatcar");
    }
    if (have("extxyz")) {
        FA_CHECK(guess_format("a.xyz") == "extxyz");
        FA_CHECK(guess_format("a.extxyz") == "extxyz");
    }
    if (have("cif")) {
        FA_CHECK(guess_format("NaCl.CIF") == "cif");
    }
    if (have("lammps-data")) {
        FA_CHECK(guess_format("in.data") == "lammps-data");
        FA_CHECK(guess_format("x.lmp") == "lammps-data");
        FA_CHECK(guess_format("traj.lammpstrj") == "lammps-dump");
        FA_CHECK(guess_format("", "ITEM: TIMESTEP\n0\n") == "lammps-dump");
    }
    FA_CHECK(guess_format("README.md").empty());
}

FA_TEST(guess_format_content_and_precedence) {
    const auto available = available_formats();
    const auto have = [&](const char* f) {
        return std::find(available.begin(), available.end(), f) != available.end();
    };
    const std::string dump = "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n";
    const std::string cif = "data_x\n_cell_length_a 5.0\n";
    const std::string xyz = "1\n\nH 0 0 0\n";
    // No name, no extension: an XYZ atom count followed by an atom row.
    if (have("extxyz")) {
        FA_CHECK(guess_format("", xyz) == "extxyz");
        FA_CHECK(guess_format("", "2\n# c\n  H 0 0 0 1\n") == "extxyz");
        // Content is sniffed by the scanner (the spec's "Format by content"): a count
        // line and a comment line make extended XYZ. Whether the rows parse is the
        // reader's business, not the guess's.
        FA_CHECK(guess_format("", "1\n\nQq 0 0 0\n") == "extxyz");
        FA_CHECK(guess_format("", "1\n\nH 0 x 0\n") == "extxyz");
        // A named file with an unknown extension is not sniffed, as in ASE.
        FA_CHECK(guess_format("notes.txt", xyz).empty());
        FA_CHECK(guess_format("traj.xyz", xyz) == "extxyz");
        FA_CHECK(guess_format("traj.xyz.gz", "") == "extxyz");
    }
    // Strong content signatures win over the extension.
    if (have("lammps-dump")) {
        FA_CHECK(guess_format("traj.xyz", dump) == "lammps-dump");
        FA_CHECK(guess_format("dump.1000", "") == "lammps-dump");
    }
    if (have("cif")) {
        FA_CHECK(guess_format("foo.txt", cif) == "cif");
        FA_CHECK(guess_format("", cif) == "cif");
    }
    // Special file names come before any content check.
    if (have("vasp")) {
        FA_CHECK(guess_format("POSCAR", dump) == "vasp");
        FA_CHECK(guess_format("POSCAR", "") == "vasp");
        FA_CHECK(guess_format("CONTCAR", xyz) == "vasp");
    }
    // A POSCAR head with no coordinate-mode line is not guessed as one, and a label
    // species line is a POSCAR species line (only the counts must be integers).
    if (have("vasp")) {
        const std::string lattice = "t\n1.0\n4 0 0\n0 4 0\n0 0 4\n";
        FA_CHECK(guess_format("", lattice + "Fe_pv O\n1 1\nDirect\n") == "vasp");
        FA_CHECK(guess_format("", lattice + "Fe_pv O\n1 1\n! comment\nDirect\n") == "");
        FA_CHECK(guess_format("", lattice + "Fe_pv O\n1 1 ! one each\nCartesian\n") == "vasp");
        FA_CHECK(guess_format("", lattice + "2\nSelective dynamics\nDirect\n") == "vasp");
    }
    // Input that matches nothing.
    FA_CHECK(guess_format("", "hello world\n").empty());
    FA_CHECK(guess_format("", "").empty());
}

FA_TEST(unknown_format_is_an_error) {
    FA_CHECK_THROWS(read_all("", "pdb"), FormatError);
    FA_CHECK(!can_write("pdb"));
}

FA_TEST(xyz_plain_and_extended_are_read_differently) {
    if (!have_format("xyz")) {
        return;
    }
    Atoms atoms(std::vector<int>{6}, {0.0, 0.0, 0.0});
    atoms.set_info(Value(Value::Map{{"comment", Value("step=1")}}));
    const std::string text = write(atoms, "xyz");
    // format "xyz" is plain: the comment survives verbatim and is not parsed.
    const Atoms plain = read(text, "xyz");
    FA_CHECK(plain.info()["comment"].as_string() == "step=1");
    FA_CHECK(plain.info().find("step") == nullptr);
    // format "extxyz" parses the same comment as key=value.
    const Atoms extended = read(text, "extxyz");
    FA_CHECK(extended.info().find("step") != nullptr);
    FA_CHECK(extended.info()["step"].as_int() == 1);
    // The guessed format for *.xyz is extxyz, as before.
    FA_CHECK(guess_format("run.xyz") == "extxyz");
}

FA_TEST(xyz_precision_option_is_range_checked) {
    if (!have_format("xyz")) {
        return;
    }
    Atoms atoms(std::vector<int>{6}, {1e-100, 0.0, 0.0});
    FA_CHECK_THROWS(write(atoms, "xyz", Value(Value::Map{{"precision", Value(100)}})),
                    FormatError);
    // A value that would wrap into range when narrowed is rejected too.
    FA_CHECK_THROWS(write(atoms, "extxyz",
                          Value(Value::Map{{"precision", Value(std::int64_t{4294967313})}})),
                    FormatError);
    FA_CHECK_THROWS(write(atoms, "extxyz", Value(Value::Map{{"precision", Value("6")}})),
                    FormatError);
    FA_CHECK(write(atoms, "extxyz", Value(Value::Map{{"precision", Value(17)}}))
                 .find("\nC 1e-100 0 0\n") != std::string::npos);
}

FA_TEST(index_option_of_the_wrong_type_is_a_format_error) {
    if (!have_format("xyz")) {
        return;
    }
    const std::string text = "1\nc\nH 0 0 0\n";
    const auto with_index = [](Value index) {
        return Value(Value::Map{{"index", std::move(index)}});
    };
    FA_CHECK_THROWS(read(text, "xyz", with_index(Value("a"))), FormatError);
    FA_CHECK_THROWS(read(text, "xyz", with_index(Value(true))), FormatError);
    FA_CHECK_THROWS(read(text, "xyz", with_index(Value(1.5))), FormatError);
    FA_CHECK_THROWS(read(text, "xyz", with_index(Value(1e30))), FormatError);
    FA_CHECK(read(text, "xyz", with_index(Value(0.0))).size() == 1);
    FA_CHECK(read(text, "xyz", with_index(Value(-1))).size() == 1);
}

FA_TEST(lammps_type_keys_must_be_whole_integers) {
    if (!have_format("lammps-dump")) {
        return;
    }
    const auto with_types = [](const char* key) {
        return Value(Value::Map{{"types", Value(Value::Map{{key, Value("C")}})}});
    };
    FA_CHECK_THROWS(read_all("", "lammps-dump", with_types("1abc")), FormatError);
    FA_CHECK_THROWS(read_all("", "lammps-dump", with_types(" 1")), FormatError);
    FA_CHECK_THROWS(read_all("", "lammps-dump", with_types("")), FormatError);
    FA_CHECK_THROWS(read_all("", "lammps-dump", with_types("99999999999999999999")),
                    FormatError);
    FA_CHECK_THROWS(read_all("", "lammps-data", with_types("2x")), FormatError);
}

FA_TEST(write_all_frames) {
    const auto available = available_formats();
    const auto have = [&](const char* f) {
        return std::find(available.begin(), available.end(), f) != available.end();
    };
    Atoms a(std::vector<std::string>{"Na", "Cl"}, {0, 0, 0, 2.8, 2.8, 2.8},
            Cell(Mat3::from_rows({5.6, 0, 0}, {0, 5.6, 0}, {0, 0, 5.6}), {true, true, true}));
    Atoms b = a;
    b.set_position(1, Vec3{2.7, 2.8, 2.8});
    const std::vector<Atoms> frames{a, b};
    if (have("cif")) {
        const std::string text = write_all(frames, "cif");
        FA_CHECK(read_all(text, "cif").size() == 2);
        FA_CHECK(text.find("data_ClNa_1") != std::string::npos);
        FA_CHECK(text.find("data_ClNa_2") != std::string::npos);
    }
    if (have("extxyz")) {
        FA_CHECK(read_all(write_all(frames, "extxyz"), "extxyz").size() == 2);
    }
    if (have("vasp")) {
        FA_CHECK_THROWS(write_all(frames, "vasp"), FormatError);
        FA_CHECK(!can_write_frames("vasp"));
        FA_CHECK(read_all(write_all({a}, "vasp"), "vasp").size() == 1);
    }
    FA_CHECK_THROWS(write_all({}, "extxyz"), FormatError);
}

namespace {

/// The lines as copies, for comparing with expected values.
std::vector<std::string> lines_text(const util::LineIndex& index) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < index.size(); ++i) {
        out.emplace_back(index[i]);
    }
    return out;
}

}  // namespace

FA_TEST(line_index_legacy_rule) {
    using util::LineIndex;
    using util::LineRule;
    const std::vector<std::string> lf{"a", "b"};
    FA_CHECK(lines_text(LineIndex("a\nb\n")) == lf);
    FA_CHECK(lines_text(LineIndex("a\nb")) == lf);
    FA_CHECK(lines_text(LineIndex("a\r\nb\r\n")) == lf);
    FA_CHECK(lines_text(LineIndex("a\r\r\nb")) == (std::vector<std::string>{"a\r", "b"}));
    // A lone CR is not a line end in legacy mode.
    FA_CHECK(lines_text(LineIndex("a\rb\n")) == (std::vector<std::string>{"a\rb"}));
    FA_CHECK(lines_text(LineIndex("a\n\n")) == (std::vector<std::string>{"a", ""}));
    FA_CHECK(lines_text(LineIndex("\n")) == (std::vector<std::string>{""}));
    FA_CHECK(LineIndex("").size() == 0);
    FA_CHECK(LineIndex("", LineRule::legacy, true, true).size() == 1);
    FA_CHECK(lines_text(LineIndex("a\n", LineRule::legacy, true, true)) ==
             (std::vector<std::string>{"a", ""}));
    FA_CHECK(lines_text(LineIndex("a", LineRule::legacy, true, true)) ==
             (std::vector<std::string>{"a"}));
    // Offsets: a line's end drops its CR, and next is past the terminator.
    const LineIndex index("ab\r\nc");
    FA_CHECK(index.size() == 2);
    FA_CHECK(index.begin(0) == 0 && index.end(0) == 2 && index.next(0) == 4);
    FA_CHECK(index.begin(1) == 4 && index.end(1) == 5 && index.next(1) == 5);
    FA_CHECK(index.consumed() == 5);
}

FA_TEST(line_index_scan_rule) {
    using util::LineIndex;
    using util::LineRule;
    const auto scan = [](std::string_view text, bool final) {
        return lines_text(LineIndex(text, LineRule::scan, final));
    };
    const std::vector<std::string> ab{"a", "b"};
    // CRLF, LF and a lone CR all end a line.
    FA_CHECK(scan("a\r\nb\r\n", true) == ab);
    FA_CHECK(scan("a\nb\n", true) == ab);
    FA_CHECK(scan("a\rb\r", true) == ab);
    FA_CHECK(scan("a\r\rb", true) == (std::vector<std::string>{"a", "", "b"}));
    // A CR that ends the available bytes waits for the next byte, unless final.
    FA_CHECK(scan("a\r", false).empty());
    FA_CHECK(scan("a\r", true) == (std::vector<std::string>{"a"}));
    FA_CHECK(scan("a\r\n", false) == (std::vector<std::string>{"a"}));
    LineIndex pending("a\r", LineRule::scan, false);
    FA_CHECK(pending.consumed() == 0);
    LineIndex done("a\r", LineRule::scan, true);
    FA_CHECK(done.consumed() == 2);
    // A split CRLF: the first push holds the CR, the next resumes at it.
    LineIndex first("x\r", LineRule::scan, false);
    FA_CHECK(first.size() == 0 && first.consumed() == 0);
    LineIndex second("x\r\ny", LineRule::scan, false);
    FA_CHECK(lines_text(second) == (std::vector<std::string>{"x"}));
    FA_CHECK(second.consumed() == 3);
    // Mixture of the three endings.
    FA_CHECK(scan("a\r\nb\nc\rd", true) == (std::vector<std::string>{"a", "b", "c", "d"}));
    // Empty input and no trailing newline.
    FA_CHECK(scan("", true).empty());
    FA_CHECK(scan("", false).empty());
    FA_CHECK(scan("a\nb", true) == ab);
    // An unterminated last line counts only at final.
    FA_CHECK(scan("a\nb", false) == (std::vector<std::string>{"a"}));
    LineIndex tail("a\nb", LineRule::scan, false);
    FA_CHECK(tail.consumed() == 2);
    // At final the unterminated tail is a line, and it is flagged as such.
    FA_CHECK(LineIndex("a\nb", LineRule::scan, true).unterminated_last());
    FA_CHECK(!LineIndex("a\nb\n", LineRule::scan, true).unterminated_last());
    FA_CHECK(!LineIndex("a\nb", LineRule::scan, false).unterminated_last());
    FA_CHECK(!LineIndex("a\nb", LineRule::legacy).unterminated_last());
    // A BOM is not stripped.
    const std::string bom = "\xEF\xBB\xBFx\ny";
    FA_CHECK(scan(bom, true) == (std::vector<std::string>{"\xEF\xBB\xBFx", "y"}));
    // Offsets stay the same with CRLF and lone CR.
    const LineIndex mixed("ab\r\nc\rd", LineRule::scan, true);
    FA_CHECK(mixed.begin(1) == 4 && mixed.end(1) == 5 && mixed.next(1) == 6);
    FA_CHECK(mixed.begin(2) == 6 && mixed.next(2) == 7);
    FA_CHECK_THROWS(LineIndex("a", LineRule::scan, true, true), std::invalid_argument);
}

FA_TEST_MAIN()
