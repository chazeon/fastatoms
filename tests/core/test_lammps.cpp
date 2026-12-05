// SPDX-License-Identifier: MIT
#include <clocale>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fastatoms/core/cell.hpp"
#include "fastatoms/io/format.hpp"
#include "fastatoms/io/lammps.hpp"
#include "testing.hpp"

using namespace fastatoms;
using namespace fastatoms::io;

namespace {

std::string read_fixture(const std::string& name) {
    std::ifstream in(std::string(FASTATOMS_TEST_DATA) + "/lammps/" + name, std::ios::binary);
    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

void check_positions(const Atoms& atoms, const double* expected, double tol = 1e-9) {
    const auto& p = atoms.positions();
    for (std::size_t j = 0; j < p.size(); ++j) {
        FA_CHECK_CLOSE(p[j], expected[j], tol);
    }
}

void check_cell(const Atoms& atoms, const double* expected, double tol = 1e-9) {
    const Mat3& m = atoms.cell().matrix();
    for (std::size_t j = 0; j < 9; ++j) {
        FA_CHECK_CLOSE(m.m[j], expected[j], tol);
    }
}

// ASE 3.29 reference values, read from tests/data/lammps/*.data with
// ase.io.read(format='lammps-data'). ASE keeps the box origin in celldisp
// and does not subtract it, so the values below are positions - celldisp,
// which is the origin-relative convention used here.
constexpr double kOrthoPos[] = {3.750572799628002, 6.280496606787027, 6.205485521961548, 1.3512431399435512, 2.1011639943785783, 6.988427563170095, 0.031591827393448346, 5.748598928679364, 6.37655543001637, 2.8076097170623244, 2.121226987735194, 2.2274048968061866, 1.5292175259247476, 3.115534141178526, 4.036386071663626, 3.320984112446955, 6.968501984040749, 6.3412953537100245};
constexpr double kFullPos[] = {4.448364413188994, 4.553230880461008, 1.3133830592371543, 1.566867099989828, 2.9006422933453027, 0.26804624856443865, 5.422612195921328, 2.9518809145098177, -3.2561432455157346, 5.700792723973131, 2.5575801396172877, 3.1361176442570353, 0.18964090128007305, 10.777457002742931, 0.0719435558092858, 1.9328739717756562, 3.1412081286445326, 1.2237010163206707};
constexpr double kFullVel[] = {-0.7932166646886639, -0.03194507816803312, 0.8687091741315129, -0.5732528929253005, -0.10972141580416005, 0.10850555642088211, 0.06265089015741884, -1.2033349481730613, 0.07479022441166906, 1.334730774318351, -1.5197129966852554, 0.8441453850925993, 0.11723781661920145, -0.6300967897150993, 1.9649481184515003, 0.7487444501350616, -1.1780248848571766, 0.07319501720094497};
constexpr double kFullCharges[] = {0.05766895836701853, -0.018878212535074934, 0.0682910267195206, -0.006651732014941557, 0.0667247560834328, 0.1438522591656152};
constexpr double kFullCell[] = {5.0, 0.0, 0.0, 1.2, 4.8, 0.0, 0.7, -0.9000000000000001, 6.099999999999999};
constexpr double kGenPos[] = {1.0, -0.5, -0.25, 6.5, 1.5, 2.75, 3.5, -3.5000000000000004, 9.75};
constexpr double kGenCell[] = {4.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.5, 1.0, 6.0};
constexpr double kTypesPos[] = {0.5, 0.5, 0.5, 2.0, 2.5, 3.0, 4.0, 1.0, 5.5};
constexpr double kScaledFrame0[] = {0.0, 3.0, 1.0, 3.0, 0.0, 3.0, 1.5, 4.5, 2.0, 4.5, 1.5, 0.5};
constexpr double kScaledFrame1[] = {0.6000000000000001, 3.0, 1.0, 3.0, 0.6000000000000001, 3.0, 1.5, 4.5, 2.4, 4.5, 1.5, 0.5};
constexpr double kUnsortedPos[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 1.0, 2.0};
constexpr double kElemPos[] = {0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0};

/// The message of the FormatError that `f` throws, or "" when it throws none.
template <typename F>
std::string format_error_of(F&& f) {
    try {
        f();
    } catch (const FormatError& error) {
        return error.what();
    }
    return {};
}

std::string with_bom(const std::string& text) { return std::string("\xEF\xBB\xBF") + text; }

/// A one-atom dump with the given box lines, ATOMS header and row.
std::string one_atom_dump(const std::string& box, const std::string& columns,
                          const std::string& row) {
    return "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n" + box + "\nITEM: ATOMS " + columns +
           "\n" + row + "\n";
}

constexpr double kCommentPos[] = {0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5};
constexpr double kCommentVel[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
constexpr double kRotatedPos[] = {1.5, 4.0, 2.0, 1.5, 1.75, -5.5};
constexpr double kRotatedCell[] = {3.0, 1.0, 0.0, -1.0, 4.0, 0.5, 0.5, 0.5, 5.0};

}  // namespace

FA_TEST(orthogonal_atomic_matches_ase) {
    const Atoms atoms = read_lammps_data(read_fixture("orthogonal_atomic.data"));
    FA_CHECK(atoms.size() == 6);
    const double cell[] = {6.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 8.0};
    check_cell(atoms, cell);
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 26, 8, 8, 26, 8}));
    check_positions(atoms, kOrthoPos);
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe", "Fe", "O", "O", "Fe", "O"}));
    FA_CHECK(atoms.int_array("type").data == std::vector<std::int64_t>({1, 1, 2, 2, 1, 2}));
    FA_CHECK(atoms.int_array("id").data == std::vector<std::int64_t>({1, 2, 3, 4, 5, 6}));
    FA_CHECK(atoms.pbc()[0] && atoms.pbc()[1] && atoms.pbc()[2]);
    FA_CHECK(!atoms.has_charges());
    FA_CHECK(atoms.info()["comment"].as_string() == "(written by ASE)");
}

FA_TEST(triclinic_full_matches_ase_with_image_flags) {
    LammpsDataReadOptions options;
    options.unwrap = true;
    const Atoms atoms = read_lammps_data(read_fixture("triclinic_full.data"), options);
    FA_CHECK(atoms.size() == 6);
    check_cell(atoms, kFullCell);
    check_positions(atoms, kFullPos);
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 8, 26, 8, 8, 26}));
    // Masses come from the file, so mass(i) matches the Masses section.
    FA_CHECK_CLOSE(atoms.mass(0), 55.845, 1e-6);
    FA_CHECK_CLOSE(atoms.mass(1), 15.999, 1e-6);
    // Charges and velocities (native units) match ASE.
    for (std::size_t i = 0; i < 6; ++i) {
        FA_CHECK_CLOSE(atoms.charges()[i], kFullCharges[i], 1e-12);
    }
    const auto velocities = atoms.velocities();
    for (std::size_t j = 0; j < velocities.size(); ++j) {
        FA_CHECK_CLOSE(velocities[j], kFullVel[j], 1e-12);
    }
    FA_CHECK(atoms.int_array("mol").data == std::vector<std::int64_t>({1, 1, 2, 2, 3, 3}));
    const auto& image = atoms.int_array("image").data;
    FA_CHECK(image.size() == 18);
    FA_CHECK(image[6] == 1 && image[7] == 0 && image[8] == -1);   // atom 3
    FA_CHECK(image[12] == -1 && image[13] == 2 && image[14] == 0);  // atom 5
    FA_CHECK(atoms.labels()[0] == "Fe");
    FA_CHECK(atoms.labels()[1] == "O");
}

FA_TEST(image_flags_are_kept_without_unwrap) {
    const Atoms atoms = read_lammps_data(read_fixture("triclinic_full.data"));
    // Atom 3 keeps the x written in the file: no lattice vector is added.
    FA_CHECK_CLOSE(atoms.position(2).x, 1.1226121959213273, 1e-12);
    FA_CHECK(atoms.int_array("image").data[6] == 1);
}

FA_TEST(mass_only_infers_elements) {
    // Same file without the Masses comments: the element comes from the mass.
    const Atoms atoms = read_lammps_data(read_fixture("mass_only.data"));
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 8, 26, 8, 8, 26}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe", "O", "Fe", "O", "O", "Fe"}));
    const auto t = atoms.int_array("type").data;
    FA_CHECK(t == std::vector<std::int64_t>({1, 2, 1, 2, 2, 1}));
}

FA_TEST(mass_units_scale_element_inference) {
    // One atom of type 1 whose stated mass is the hydrogen mass in each unit style.
    const auto data = [](const char* mass) {
        return std::string("title\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n"
                           "0 5 zlo zhi\n\nMasses\n\n1 ") +
               mass + "\n\nAtoms # atomic\n\n1 1 0 0 0\n";
    };
    const struct {
        const char* units;
        const char* mass;
    } cases[] = {
        {"si", "1.6737236e-27"},   {"cgs", "1.6737236e-24"}, {"electron", "1.00794"},
        {"metal", "1.00794"},      {"real", "1.00794"},      {"micro", "1.6737236e-12"},
        {"nano", "1.6737236e-6"},
    };
    for (const auto& c : cases) {
        LammpsDataReadOptions options;
        options.units = c.units;
        const Atoms atoms = read_lammps_data(data(c.mass), options);
        FA_CHECK(atoms.numbers() == std::vector<int>({1}));
        // Raw masses are kept as written.
        FA_CHECK_CLOSE(atoms.mass(0), std::stod(c.mass), 1e-12);
    }
    // Without the scale the same si mass matches no element.
    const Atoms unscaled = read_lammps_data(data("1.6737236e-27"));
    FA_CHECK(unscaled.numbers() == std::vector<int>({0}));
    // lj has no mass scale, so masses never name an element.
    LammpsDataReadOptions lj;
    lj.units = "lj";
    FA_CHECK(read_lammps_data(data("1.00794"), lj).numbers() == std::vector<int>({0}));
    LammpsDataReadOptions bad;
    bad.units = "furlongs";
    FA_CHECK_THROWS(read_lammps_data(data("1.0"), bad), FormatError);
}

FA_TEST(mass_without_match_is_dummy_x) {
    // No element has mass 100 and there is no comment: the type is unresolved,
    // so it becomes the dummy X labelled by its number.
    const std::string text =
        "title\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Masses\n\n1 100.0\n\nAtoms # atomic\n\n1 1 0 0 0\n";
    const Atoms atoms = read_lammps_data(text);
    FA_CHECK(atoms.numbers() == std::vector<int>({0}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"1"}));
    const std::string no_masses =
        "title\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Atoms # atomic\n\n1 1 0 0 0\n";
    const Atoms bare = read_lammps_data(no_masses);
    FA_CHECK(bare.numbers() == std::vector<int>({0}));
    FA_CHECK(bare.labels() == std::vector<std::string>({"1"}));
}

FA_TEST(masses_comment_disagreeing_with_mass_throws) {
    // "C" names carbon, whose mass is 12.011; 1000 matches no element.
    const std::string text =
        "t\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Masses\n\n1 1000 # C\n\nAtoms # atomic\n\n1 1 0 0 0\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_data(text); }).empty());
}

FA_TEST(partial_types_map_data_resolves_rest_as_dummy) {
    // Type 1 is named by the map; type 2 has no label, comment or mass, so it
    // is X labelled "2" rather than an error.
    const std::string text =
        "t\n\n2 atoms\n2 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Atoms # atomic\n\n1 1 0 0 0\n2 2 1 1 1\n";
    LammpsDataReadOptions options;
    options.types = {{1, "Fe"}};
    const Atoms atoms = read_lammps_data(text, options);
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 0}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe", "2"}));
    FA_CHECK(atoms.int_array("type").data == std::vector<std::int64_t>({1, 2}));
}

FA_TEST(map_label_naming_no_element_throws) {
    LammpsDataReadOptions options;
    options.types = {{1, "Qq"}};
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_data(read_fixture("nohint_atomic.data"), options);
              }).empty());
    LammpsDumpReadOptions dump_options;
    dump_options.types = {{1, "Qq"}};
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_dump(read_fixture("unsorted_ids.lammpstrj"), dump_options);
              }).empty());
}

FA_TEST(partial_types_map_dump_resolves_rest_as_dummy) {
    const std::string two =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n2 2 1 1 1\n";
    LammpsDumpReadOptions options;
    options.types = {{1, "Fe"}};
    const Atoms atoms = read_lammps_dump(two, options).at(0);
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 0}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe", "2"}));
}

FA_TEST(masses_comment_element_word_is_taken_as_written) {
    // "C14 C" with a mass far from carbon's tabulated weight: the second word
    // is the element, and it agrees with the label.
    const std::string text =
        "t\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Masses\n\n1 14.00324 # C14 C\n\nAtoms # atomic\n\n1 1 0 0 0\n";
    const Atoms atoms = read_lammps_data(text);
    FA_CHECK(atoms.numbers() == std::vector<int>({6}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"C14"}));
    FA_CHECK_CLOSE(atoms.mass(0), 14.00324, 1e-9);
}

FA_TEST(data_writer_recovers_element_of_isotope_label) {
    // Carbon-14 is labelled "C14" with a mass far from carbon's weight. The
    // writer adds the element to the Masses comment, so it reads back as carbon.
    Atoms atoms(std::vector<int>{6, 26}, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0}, Cell::cubic(4.0));
    atoms.set_string_array("labels", {"C14", "Fe"});
    atoms.set_masses({14.00324, 55.845});
    const std::string text = write_lammps_data(atoms);
    FA_CHECK(text.find("# C14 C") != std::string::npos);
    FA_CHECK(text.find("# Fe\n") != std::string::npos);  // Fe agrees: no extra word
    const Atoms back = read_lammps_data(text);
    FA_CHECK(back.numbers() == std::vector<int>({6, 26}));
    FA_CHECK(back.labels() == std::vector<std::string>({"C14", "Fe"}));
    FA_CHECK_CLOSE(back.mass(0), 14.00324, 1e-9);
}

FA_TEST(types_map_gives_both_types_iron) {
    LammpsDataReadOptions options;
    options.types = {{1, "Fe1"}, {2, "Fe2"}};
    const Atoms atoms = read_lammps_data(read_fixture("types_map.data"), options);
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 26, 26}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe1", "Fe2", "Fe2"}));
    FA_CHECK(atoms.int_array("type").data == std::vector<std::int64_t>({1, 2, 2}));
    check_positions(atoms, kTypesPos);
}

FA_TEST(general_triclinic_matches_ase) {
    LammpsDataReadOptions options;
    options.unwrap = true;
    const Atoms atoms = read_lammps_data(read_fixture("general_triclinic.data"), options);
    check_cell(atoms, kGenCell);
    check_positions(atoms, kGenPos);
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 8, 26}));
}

FA_TEST(data_positions_without_unwrap_are_origin_relative) {
    const Atoms atoms = read_lammps_data(read_fixture("general_triclinic.data"));
    // Atom 1 is at the origin of the box, so the origin-relative position is 0
    // only after the abc origin (-1, 0.5, 0.25) is subtracted.
    FA_CHECK_CLOSE(atoms.position(0).x, 1.0, 1e-12);
    FA_CHECK_CLOSE(atoms.position(0).y, -0.5, 1e-12);
    FA_CHECK_CLOSE(atoms.position(0).z, -0.25, 1e-12);
}

FA_TEST(data_writer_rejects_bad_style_and_missing_label) {
    Atoms atoms(std::vector<int>{26}, {0.0, 0.0, 0.0}, Cell::cubic(4.0));
    LammpsDataWriteOptions bad;
    bad.atom_style = "sphere";
    FA_CHECK_THROWS(write_lammps_data(atoms, bad), FormatError);
    LammpsDataWriteOptions spec;
    spec.specorder = {"O"};
    FA_CHECK_THROWS(write_lammps_data(atoms, spec), FormatError);
}

FA_TEST(data_writer_cubic_cell_has_no_tilt_line) {
    Atoms atoms(std::vector<int>{26, 8}, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0}, Cell::cubic(4.0));
    const std::string text = write_lammps_data(atoms);
    FA_CHECK(text.find("xy xz yz") == std::string::npos);
    FA_CHECK(text.find("Masses") != std::string::npos);
    FA_CHECK(text.find("# Fe") != std::string::npos);
    LammpsDataWriteOptions forced;
    forced.force_skew = true;
    FA_CHECK(write_lammps_data(atoms, forced).find("0 0 0 xy xz yz") != std::string::npos);
}

FA_TEST(data_round_trip_triclinic_cell) {
    // An arbitrary (not LAMMPS-oriented) triclinic cell with mixed species.
    const Cell cell = Cell::from_parameters(4.2, 5.1, 6.3, 80.0, 95.0, 110.0);
    Atoms atoms(std::vector<int>{26, 8, 8, 26},
                {0.3, 0.2, 0.1, 2.1, 1.7, 2.9, 3.5, 4.0, 1.2, 1.0, 2.5, 5.0}, cell);
    atoms.set_velocities({0.01, -0.02, 0.03, 0.0, 0.1, -0.1, 0.2, 0.0, 0.05, -0.3, 0.1, 0.0});

    for (const bool full : {false, true}) {
        LammpsDataWriteOptions options;
        options.atom_style = full ? "full" : "atomic";
        const std::string text = write_lammps_data(atoms, options);
        FA_CHECK(text.find("xy xz yz") != std::string::npos);  // triclinic box

        const Atoms back = read_lammps_data(text);
        FA_CHECK(back.size() == atoms.size());
        const Vec3 l0 = cell.lengths();
        const Vec3 l1 = back.cell().lengths();
        const Vec3 a0 = cell.angles();
        const Vec3 a1 = back.cell().angles();
        for (std::size_t k = 0; k < 3; ++k) {
            FA_CHECK_CLOSE(l1[k], l0[k], 1e-9);
            FA_CHECK_CLOSE(a1[k], a0[k], 1e-9);
        }
        const auto s0 = atoms.scaled_positions();
        const auto s1 = back.scaled_positions();
        for (std::size_t j = 0; j < s0.size(); ++j) {
            FA_CHECK_CLOSE(s1[j], s0[j], 1e-9);
        }
        FA_CHECK(back.numbers() == atoms.numbers());
        const auto v0 = atoms.velocities();
        const auto v1 = back.velocities();
        for (std::size_t j = 0; j < v0.size(); ++j) {
            FA_CHECK_CLOSE(v1[j], v0[j], 1e-9);
        }
    }
}

FA_TEST(data_species_order_from_specorder) {
    Atoms atoms(std::vector<int>{26, 8}, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0}, Cell::cubic(4.0));
    LammpsDataWriteOptions options;
    options.specorder = {"O", "Fe"};
    const Atoms back = read_lammps_data(write_lammps_data(atoms, options));
    FA_CHECK(back.int_array("type").data == std::vector<std::int64_t>({2, 1}));
    FA_CHECK(back.numbers() == std::vector<int>({26, 8}));
}

FA_TEST(dump_multi_frame_scaled_coordinates) {
    const auto frames = read_lammps_dump(read_fixture("orthogonal_scaled.lammpstrj"));
    FA_CHECK(frames.size() == 2);
    FA_CHECK(frames[0].info()["timestep"].as_int() == 0);
    FA_CHECK(frames[1].info()["timestep"].as_int() == 100);
    const double cell[] = {6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 4.0};
    check_cell(frames[0], cell);
    check_cell(frames[1], cell);
    check_positions(frames[0], kScaledFrame0);
    check_positions(frames[1], kScaledFrame1);
    // No types map and no element column: dummy X with the type as label.
    FA_CHECK(frames[0].numbers() == std::vector<int>({0, 0, 0, 0}));
    FA_CHECK(frames[0].labels() == std::vector<std::string>({"1", "2", "1", "2"}));
    FA_CHECK(frames[0].pbc()[0] && frames[0].pbc()[1] && frames[0].pbc()[2]);
}

FA_TEST(dump_triclinic_with_image_flags) {
    const std::string text = read_fixture("triclinic_image.lammpstrj");
    const double cell[] = {6.0, 0.0, 0.0, 1.5, 5.0, 0.0, -2.0, 1.0, 7.0};

    // Unwrapped: x + ix*a + iy*b + iz*c.
    LammpsDumpReadOptions unwrap_on;
    unwrap_on.unwrap = true;
    const auto unwrapped = read_lammps_dump(text, unwrap_on);
    FA_CHECK(unwrapped.size() == 1);
    check_cell(unwrapped[0], cell);
    const double u[] = {1.25, 3.0, 3.5, 3.15, 1.4, 6.3, 2.45, 3.7, 1.4};
    check_positions(unwrapped[0], u);

    // Default: the x column as written. ASE reads these values too.
    const auto wrapped = read_lammps_dump(text);
    const double w[] = {1.25, 3.0, 3.5, -4.85, 2.4, 13.3, 3.95, 8.7, 1.4};
    check_positions(wrapped[0], w);
    FA_CHECK(wrapped[0].int_array("image").data == std::vector<std::int64_t>({0, 0, 0, 1, 0, -1, 0, -1, 0}));
    FA_CHECK(wrapped[0].info()["timestep"].as_int() == 7);
}

FA_TEST(dump_element_column_fills_types_the_map_leaves_out) {
    // The map names only a type absent from the file, so every row's species
    // comes from the element column.
    LammpsDumpReadOptions options;
    options.types = {{9, "Cu"}};
    const auto frames = read_lammps_dump(read_fixture("element_column.lammpstrj"), options);
    FA_CHECK(frames.size() == 1);
    const Atoms& atoms = frames[0];
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 8, 8}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe", "O", "O"}));
    FA_CHECK(atoms.pbc()[0] && atoms.pbc()[1] && !atoms.pbc()[2]);
    // Rows are sorted by id: id 1 is the Fe atom at 0.5.
    check_positions(atoms, kElemPos);
    const auto charges = atoms.charges();
    FA_CHECK_CLOSE(charges[0], -0.25, 1e-12);
    FA_CHECK_CLOSE(charges[1], 0.25, 1e-12);
    FA_CHECK_CLOSE(charges[2], 0.0, 1e-12);
    FA_CHECK(atoms.has_array("c_pe"));
    FA_CHECK_CLOSE(atoms.array("c_pe").data[0], -3.0, 1e-12);
    FA_CHECK_CLOSE(atoms.array("c_pe").data[2], -2.0, 1e-12);
    FA_CHECK(atoms.has_array("forces"));
    FA_CHECK_CLOSE(atoms.array("forces").data[3 * 1 + 2], 0.3, 1e-12);
    FA_CHECK_CLOSE(atoms.array("forces").data[3 * 2 + 1], 2.0, 1e-12);
}

FA_TEST(dump_unsorted_ids_without_types_is_dummy) {
    const auto frames = read_lammps_dump(read_fixture("unsorted_ids.lammpstrj"));
    FA_CHECK(frames.size() == 1);
    const Atoms& atoms = frames[0];
    FA_CHECK(atoms.int_array("id").data == std::vector<std::int64_t>({1, 2, 3}));
    check_positions(atoms, kUnsortedPos);
    // No types map and no element column: type k is the dummy X with label "k".
    FA_CHECK(atoms.numbers() == std::vector<int>({0, 0, 0}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"1", "2", "2"}));
}

FA_TEST(dump_errors) {
    const std::string no_coords =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 1\n0 1\n0 1\n"
        "ITEM: ATOMS id type q\n1 1 0.5\n";
    FA_CHECK_THROWS(read_lammps_dump(no_coords), FormatError);
    FA_CHECK_THROWS(read_lammps_data("t\n1 atoms\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n"
                                     "Masses\n\n1 55.845\n\nAtoms # bogus\n\n1 1 0 0 0\n"),
                    FormatError);
}

FA_TEST(data_writer_round_trip_then_read_text) {
    // Reading what the writer produced for a cubic full-style box keeps the
    // charges and molecule ids.
    Atoms atoms(std::vector<int>{26, 8}, {0.5, 0.5, 0.5, 1.0, 1.0, 1.0}, Cell::cubic(3.0));
    atoms.set_charges({0.75, -0.75});
    atoms.set_int_array("mol", {4, 7});
    LammpsDataWriteOptions options;
    options.atom_style = "full";
    const Atoms back = read_lammps_data(write_lammps_data(atoms, options));
    FA_CHECK(back.int_array("mol").data == std::vector<std::int64_t>({4, 7}));
    FA_CHECK_CLOSE(back.charges()[0], 0.75, 1e-12);
    FA_CHECK_CLOSE(back.charges()[1], -0.75, 1e-12);
}

FA_TEST(atom_styles_map_their_columns) {
    LammpsDataReadOptions options;
    options.types = {{1, "Fe"}, {2, "O"}};
    options.unwrap = true;
    const std::string header = "title\n\n2 atoms\n2 atom types\n\n"
                               "0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n";

    // charge: id type q x y z [ix iy iz]
    const Atoms charge = read_lammps_data(
        header + "Atoms # charge\n\n1 1 0.5 1.0 2.0 3.0\n2 2 -0.5 0.5 0.5 0.5 1 0 -1\n", options);
    FA_CHECK(charge.numbers() == std::vector<int>({26, 8}));
    FA_CHECK_CLOSE(charge.charges()[0], 0.5, 1e-12);
    FA_CHECK_CLOSE(charge.charges()[1], -0.5, 1e-12);
    FA_CHECK_CLOSE(charge.position(1).x, 5.5, 1e-12);
    FA_CHECK_CLOSE(charge.position(1).z, -4.5, 1e-12);

    // molecular and bond share the layout: id mol type x y z.
    for (const char* style : {"molecular", "bond"}) {
        const Atoms mol = read_lammps_data(
            header + std::string("Atoms # ") + style + "\n\n1 7 1 1.0 2.0 3.0\n2 7 2 0 0 0\n", options);
        FA_CHECK(mol.int_array("mol").data == std::vector<std::int64_t>({7, 7}));
        FA_CHECK(mol.int_array("type").data == std::vector<std::int64_t>({1, 2}));
        FA_CHECK_CLOSE(mol.position(0).z, 3.0, 1e-12);
        FA_CHECK(!mol.has_charges() || mol.charges()[0] == 0.0);
    }

    // sphere: id type diameter density x y z
    const std::string one_atom = "title\n\n1 atoms\n1 atom types\n\n"
                                 "0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n";
    const Atoms sphere = read_lammps_data(
        one_atom + "Atoms # sphere\n\n1 1 0.5 2.0 1.0 2.0 3.0\n", options);
    FA_CHECK(sphere.size() == 1);
    FA_CHECK_CLOSE(sphere.position(0).x, 1.0, 1e-12);
    FA_CHECK_CLOSE(sphere.position(0).y, 2.0, 1e-12);
    FA_CHECK_CLOSE(sphere.position(0).z, 3.0, 1e-12);
}

FA_TEST(dump_velocities_native_units) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z vx vy vz\n2 2 1 1 1 0.5 -0.5 0.25\n1 1 0 0 0 1 2 3\n";
    // Velocities are stored verbatim, so a dummy atom (no mass) keeps them too.
    const Atoms dummy = read_lammps_dump(text).at(0);
    FA_CHECK(dummy.has_momenta());
    FA_CHECK(!dummy.has_array("velocity"));
    const auto d = dummy.velocities();
    FA_CHECK_CLOSE(d[0], 1.0, 1e-12);
    FA_CHECK_CLOSE(d[5], 0.25, 1e-12);

    LammpsDumpReadOptions options;
    options.types = {{1, "Fe"}, {2, "O"}};
    const Atoms typed = read_lammps_dump(text, options).at(0);
    const auto v = typed.velocities();
    FA_CHECK_CLOSE(v[0], 1.0, 1e-12);
    FA_CHECK_CLOSE(v[4], -0.5, 1e-12);
    FA_CHECK_CLOSE(v[5], 0.25, 1e-12);
}

FA_TEST(masses_comment_must_agree_with_mass) {
    // "Carbon" is not an element label; "Ca" is an element but its mass
    // disagrees with 12.011, so both types fall back to the mass.
    const Atoms atoms = read_lammps_data(read_fixture("masses_labels.data"));
    FA_CHECK(atoms.numbers() == std::vector<int>({6, 11, 26, 6}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"C", "Na", "Fe1", "C"}));
}

FA_TEST(masses_comment_element_with_matching_mass_keeps_label) {
    const std::string text =
        "t\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Masses\n\n1 55.845 # Fe1\n\nAtoms # atomic\n\n1 1 0 0 0\n";
    const Atoms atoms = read_lammps_data(text);
    FA_CHECK(atoms.numbers() == std::vector<int>({26}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe1"}));
}

FA_TEST(comments_throughout_data_file) {
    const Atoms atoms = read_lammps_data(read_fixture("comments_everywhere.data"));
    FA_CHECK(atoms.size() == 3);
    FA_CHECK(atoms.numbers() == std::vector<int>({1, 8, 1}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"H", "O", "H"}));
    check_positions(atoms, kCommentPos);
    const auto v = atoms.velocities();
    for (std::size_t j = 0; j < v.size(); ++j) {
        FA_CHECK_CLOSE(v[j], kCommentVel[j], 1e-12);
    }
}

FA_TEST(non_contiguous_ids_are_sorted_and_kept) {
    const Atoms atoms = read_lammps_data(read_fixture("noncontiguous_ids.data"));
    FA_CHECK(atoms.int_array("id").data == std::vector<std::int64_t>({3, 7, 10}));
    const double pos[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0, 9.0, 9.0};
    check_positions(atoms, pos);
    const double vel[] = {2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0};
    const auto v = atoms.velocities();
    for (std::size_t j = 0; j < v.size(); ++j) {
        FA_CHECK_CLOSE(v[j], vel[j], 1e-12);
    }
}

FA_TEST(atom_type_labels_section) {
    const Atoms atoms = read_lammps_data(read_fixture("type_labels.data"));
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 8, 11}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Fe", "O", "Sodium"}));
    FA_CHECK(atoms.int_array("type").data == std::vector<std::int64_t>({1, 2, 3}));
    FA_CHECK_CLOSE(atoms.mass(2), 22.99, 1e-9);
}

FA_TEST(dump_type_labels_as_species) {
    const auto frames = read_lammps_dump(read_fixture("type_labels.lammpstrj"));
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].numbers() == std::vector<int>({26, 8, 26}));
    FA_CHECK(frames[0].labels() == std::vector<std::string>({"Fe", "O", "Fe2"}));
    FA_CHECK(!frames[0].has_int_array("type"));
}

FA_TEST(nohint_atomic_and_charge_are_guessed_from_fields) {
    const Atoms atomic = read_lammps_data(read_fixture("nohint_atomic.data"));
    FA_CHECK(atomic.numbers() == std::vector<int>({26, 8}));
    FA_CHECK(!atomic.has_charges());
    FA_CHECK_CLOSE(atomic.position(1).x, 1.0, 1e-12);
    FA_CHECK(atomic.int_array("image").data == std::vector<std::int64_t>({0, 0, 0, 0, 0, 1}));

    const Atoms charge = read_lammps_data(read_fixture("nohint_charge.data"));
    FA_CHECK(charge.numbers() == std::vector<int>({26, 8}));
    FA_CHECK_CLOSE(charge.charges()[0], 0.5, 1e-12);
    FA_CHECK_CLOSE(charge.charges()[1], -0.5, 1e-12);
    FA_CHECK_CLOSE(charge.position(1).z, 1.0, 1e-12);
}

FA_TEST(general_triclinic_rotated_frame_maps_positions) {
    // Hand calculation: origin (0.5, -1, 2); atom 1 at (2, 3, 4) gives
    // (1.5, 4, 2). Atom 2 at (-0.5, 0.25, 1.5) with image (1, 0, -1) gets
    // avec - cvec = (2.5, 0.5, -5) before the origin is removed, which gives
    // (1.5, 1.75, -5.5). ASE 3.29 agrees with both values.
    const Atoms raw = read_lammps_data(read_fixture("general_rotated.data"));
    check_cell(raw, kRotatedCell);
    const double origin_relative[] = {1.5, 4.0, 2.0, -1.0, 1.25, -0.5};
    check_positions(raw, origin_relative);

    LammpsDataReadOptions options;
    options.unwrap = true;
    const Atoms unwrapped = read_lammps_data(read_fixture("general_rotated.data"), options);
    check_positions(unwrapped, kRotatedPos);

    // Written in the restricted frame and read back: same lengths, angles
    // and fractional positions.
    const Atoms back = read_lammps_data(write_lammps_data(unwrapped));
    const Vec3 l0 = unwrapped.cell().lengths();
    const Vec3 l1 = back.cell().lengths();
    const Vec3 a0 = unwrapped.cell().angles();
    const Vec3 a1 = back.cell().angles();
    for (std::size_t k = 0; k < 3; ++k) {
        FA_CHECK_CLOSE(l1[k], l0[k], 1e-9);
        FA_CHECK_CLOSE(a1[k], a0[k], 1e-9);
    }
    const auto s0 = unwrapped.scaled_positions();
    const auto s1 = back.scaled_positions();
    for (std::size_t j = 0; j < s0.size(); ++j) {
        FA_CHECK_CLOSE(s1[j], s0[j], 1e-9);
    }
}

FA_TEST(data_comments_and_bom_are_ignored) {
    const Atoms atoms = read_lammps_data(with_bom(read_fixture("nohint_charge.data")));
    FA_CHECK(atoms.info()["comment"].as_string() == "no Atoms style hint, charge rows");
    FA_CHECK(atoms.numbers() == std::vector<int>({26, 8}));
}

FA_TEST(data_rejects_bad_counts_and_ids) {
    const std::string head = "t\n\n";
    const std::string box = "0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n";
    const std::string masses = "Masses\n\n1 55.845\n\n";
    // Huge and negative atom counts are FormatErrors, not allocation failures.
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_data(head + "99999999999999 atoms\n" + box + masses +
                                   "Atoms # atomic\n\n1 1 0 0 0\n");
              }).empty());
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_data(head + "-3 atoms\n" + box + masses + "Atoms # atomic\n\n");
              }).empty());
    // Duplicate ids, a type above 'atom types', and type 0.
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_data(head + "2 atoms\n1 atom types\n" + box + masses +
                                   "Atoms # atomic\n\n1 1 0 0 0\n1 1 1 1 1\n");
              }).empty());
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_data(head + "1 atoms\n1 atom types\n" + box + masses +
                                   "Atoms # atomic\n\n1 2 0 0 0\n");
              }).empty());
    FA_CHECK(!format_error_of([&] {
                  (void)read_lammps_data(head + "1 atoms\n1 atom types\n" + box + masses +
                                   "Atoms # atomic\n\n1 0 0 0 0\n");
              }).empty());
}

FA_TEST(writer_full_style_round_trips_charge_velocity_and_mol) {
    Atoms atoms(std::vector<int>{26, 8}, {0.5, 0.5, 0.5, 1.0, 1.0, 1.0}, Cell::cubic(3.0));
    atoms.set_charges({0.75, -0.75});
    atoms.set_int_array("mol", {4, 7});
    atoms.set_velocities({0.1, 0.2, 0.3, -0.4, 0.5, -0.6});
    LammpsDataWriteOptions options;
    options.atom_style = "full";
    const std::string text = write_lammps_data(atoms, options);
    FA_CHECK(text.find("Atoms # full") != std::string::npos);
    FA_CHECK(text.find("Velocities") != std::string::npos);
    const Atoms back = read_lammps_data(text);
    FA_CHECK(back.int_array("mol").data == std::vector<std::int64_t>({4, 7}));
    FA_CHECK_CLOSE(back.charges()[0], 0.75, 1e-12);
    FA_CHECK_CLOSE(back.charges()[1], -0.75, 1e-12);
    const auto v = back.velocities();
    const double expected[] = {0.1, 0.2, 0.3, -0.4, 0.5, -0.6};
    for (std::size_t j = 0; j < 6; ++j) {
        FA_CHECK_CLOSE(v[j], expected[j], 1e-12);
    }
}

FA_TEST(writer_masses_comment_is_the_label_and_type_array_is_used) {
    Atoms atoms(std::vector<int>{26, 26, 8}, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0},
                Cell::cubic(4.0));
    atoms.set_string_array("labels", {"Fe1", "Fe2", "O"});
    atoms.set_int_array("type", {1, 2, 3});
    const std::string text = write_lammps_data(atoms);
    FA_CHECK(text.find("# Fe1") != std::string::npos);
    FA_CHECK(text.find("# Fe2") != std::string::npos);
    FA_CHECK(text.find("# O") != std::string::npos);
    FA_CHECK(text.find("3 atom types") != std::string::npos);

    const Atoms back = read_lammps_data(text);
    FA_CHECK(back.int_array("type").data == std::vector<std::int64_t>({1, 2, 3}));
    FA_CHECK(back.labels() == std::vector<std::string>({"Fe1", "Fe2", "O"}));
    FA_CHECK(back.numbers() == std::vector<int>({26, 26, 8}));
}

FA_TEST(writer_specorder_falls_back_to_symbols) {
    Atoms atoms(std::vector<int>{26, 26, 8}, {0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0},
                Cell::cubic(4.0));
    atoms.set_string_array("labels", {"Fe1", "Fe2", "O"});
    LammpsDataWriteOptions options;
    options.specorder = {"Fe", "O"};
    const Atoms back = read_lammps_data(write_lammps_data(atoms, options));
    FA_CHECK(back.int_array("type").data == std::vector<std::int64_t>({1, 1, 2}));
    FA_CHECK(back.numbers() == std::vector<int>({26, 26, 8}));
}

FA_TEST(writer_warns_on_left_handed_and_large_tilt) {
    const Atoms mirror(std::vector<int>{26}, {1.0, 1.0, 1.0},
                       Cell(Mat3::from_rows({5.0, 0.0, 0.0}, {0.0, 5.0, 0.0}, {0.0, 0.0, -5.0}),
                            {true, true, true}));
    const std::string text = write_lammps_data(mirror);
    FA_CHECK(text.find("mirror") != std::string::npos);
    FA_CHECK(read_lammps_data(text).size() == 1);

    const Atoms skewed(std::vector<int>{26}, {1.0, 1.0, 1.0},
                       Cell(Mat3::from_rows({4.0, 0.0, 0.0}, {3.0, 4.0, 0.0}, {0.0, 0.0, 4.0}),
                            {true, true, true}));
    FA_CHECK(write_lammps_data(skewed).find("box tilt large") != std::string::npos);
    // A cubic cell has no note.
    FA_CHECK(write_lammps_data(Atoms(std::vector<int>{26}, {1.0, 1.0, 1.0}, Cell::cubic(4.0)))
                 .find("note") == std::string::npos);
}

FA_TEST(dump_xs_with_image_flags_unwraps) {
    // Box 10 x 10 x 10. xs = 0.5 with ix = 1 is x = 15; xu and xsu are already
    // unwrapped, so their image flags must not be added again.
    const std::string box = "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10";
    LammpsDumpReadOptions unwrap_on;
    unwrap_on.unwrap = true;
    const auto xs = read_lammps_dump(one_atom_dump(box, "id type xs ys zs ix iy iz",
                                                   "1 1 0.5 0.25 0.75 1 0 -1"),
                                     unwrap_on);
    const double unwrapped[] = {15.0, 2.5, -2.5};
    check_positions(xs[0], unwrapped);
    const double raw[] = {5.0, 2.5, 7.5};
    check_positions(read_lammps_dump(one_atom_dump(box, "id type xs ys zs ix iy iz",
                                                   "1 1 0.5 0.25 0.75 1 0 -1"))[0],
                    raw);

    const auto xu = read_lammps_dump(
        one_atom_dump(box, "id type xu yu zu ix iy iz", "1 1 15 2.5 -2.5 1 0 -1"));
    check_positions(xu[0], unwrapped);
    const auto xsu = read_lammps_dump(
        one_atom_dump(box, "id type xsu ysu zsu ix iy iz", "1 1 1.5 0.25 -0.25 1 0 -1"));
    check_positions(xsu[0], unwrapped);
}

FA_TEST(dump_image_flags_ignored_by_default) {
    // Box 4 x 5 x 20. The x column is 3.9 with ix = 1. ASE ignores the image flags
    // for x, y, z columns, so the default keeps x = 3.9. unwrap=true adds 4.
    const std::string box = "ITEM: BOX BOUNDS pp pp pp\n0 4\n0 5\n0 20";
    const std::string text =
        one_atom_dump(box, "id type x y z ix iy iz", "1 1 3.9 0.5 0.6 1 0 0");
    const double as_written[] = {3.9, 0.5, 0.6};
    check_positions(read_lammps_dump(text)[0], as_written);

    LammpsDumpReadOptions unwrap_on;
    unwrap_on.unwrap = true;
    const double unwrapped[] = {7.9, 0.5, 0.6};
    check_positions(read_lammps_dump(text, unwrap_on)[0], unwrapped);
}

FA_TEST(dump_boundary_flags_give_pbc) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp fs\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n1 1 1 1 1\n";
    const auto frames = read_lammps_dump(text);
    FA_CHECK(frames[0].pbc()[0] && frames[0].pbc()[1] && !frames[0].pbc()[2]);
}

FA_TEST(dump_negative_tilts) {
    // LAMMPS writes the enclosing bounds: xlo_bound = xlo + min(0, xy, xz, xy+xz)
    // = 0 - 3.5, and so on. Undoing that gives the box back.
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS xy xz yz pp pp pp\n-3.5 10 -1.5\n-0.5 10 -2\n0 10 -0.5\n"
        "ITEM: ATOMS id type x y z\n1 1 1 2 3\n";
    const auto frames = read_lammps_dump(text);
    const double cell[] = {10.0, 0.0, 0.0, -1.5, 10.0, 0.0, -2.0, -0.5, 10.0};
    check_cell(frames[0], cell);
    const double pos[] = {1.0, 2.0, 3.0};
    check_positions(frames[0], pos);
}

FA_TEST(dump_mol_q_cpe_and_forces_columns) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id mol type q x y z c_pe fx fy fz\n"
        "2 5 2 0.5 1 1 1 -1.5 0.1 0.2 0.3\n"
        "1 4 1 -0.5 0 0 0 -2.5 0 0 0\n";
    LammpsDumpReadOptions options;
    options.types = {{1, "Fe"}, {2, "O"}};
    const Atoms atoms = read_lammps_dump(text, options).at(0);
    FA_CHECK(atoms.int_array("mol").data == std::vector<std::int64_t>({4, 5}));
    FA_CHECK_CLOSE(atoms.charges()[0], -0.5, 1e-12);
    FA_CHECK_CLOSE(atoms.charges()[1], 0.5, 1e-12);
    FA_CHECK_CLOSE(atoms.array("c_pe").data[0], -2.5, 1e-12);
    FA_CHECK_CLOSE(atoms.array("forces").data[3], 0.1, 1e-12);
    FA_CHECK_CLOSE(atoms.array("forces").data[5], 0.3, 1e-12);
}

FA_TEST(dump_frames_with_different_atom_counts) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n3\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n2 1 1 1 1\n3 1 2 2 2\n"
        "ITEM: TIMESTEP\n10\nITEM: NUMBER OF ATOMS\n5\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n2 1 1 1 1\n3 1 2 2 2\n4 1 3 3 3\n5 1 4 4 4\n";
    const auto frames = read_lammps_dump(text);
    FA_CHECK(frames.size() == 2);
    FA_CHECK(frames[0].size() == 3);
    FA_CHECK(frames[1].size() == 5);
    FA_CHECK(frames[1].info()["timestep"].as_int() == 10);
}

FA_TEST(dump_empty_atoms_block) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n0\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n";
    const auto frames = read_lammps_dump(text);
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 0);
}

FA_TEST(dump_truncated_last_frame_is_dropped) {
    const auto frames = read_lammps_dump(read_fixture("truncated.lammpstrj"));
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 2);
    FA_CHECK(frames[0].info()["timestep"].as_int() == 0);
    FA_CHECK(frames[0].info()["truncated"].as_bool());

    // Through io::read, index 0 picks the surviving frame.
    Value::Map options;
    options.emplace_back("index", Value(std::int64_t{0}));
    const Atoms first = fastatoms::io::read(read_fixture("truncated.lammpstrj"), "lammps-dump",
                                                 Value(std::move(options)));
    FA_CHECK(first.size() == 2);
}

FA_TEST(dump_truncated_only_frame_is_error) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n3\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(text); }).empty());
}

FA_TEST(dump_errors_carry_line_numbers_and_reject_bad_input) {
    const std::string bad_number =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n1 1 0 0 0\n2 2 1 oops 1\n";
    const std::string message = format_error_of([&] { (void)read_lammps_dump(bad_number); });
    FA_CHECK(message.find("line 11") != std::string::npos);

    const std::string negative =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n-4\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: ATOMS id type x y z\n";
    // A sign is not a count (the spec's S3): the framing error names the frame.
    FA_CHECK(format_error_of([&] { (void)read_lammps_dump(negative); }).find(
                 "NUMBER OF ATOMS block with no count") != std::string::npos);

    const std::string huge =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n99999999999999\nITEM: BOX BOUNDS pp pp pp\n0 5\n"
        "0 5\n0 5\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(huge); }).empty());

    const std::string no_box =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(no_box); }).empty());

    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump("hello\nworld\n"); }).empty());
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(""); }).empty());
}

FA_TEST(dump_strips_bom) {
    const auto frames = read_lammps_dump(with_bom(read_fixture("type_labels.lammpstrj")));
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].labels() == std::vector<std::string>({"Fe", "O", "Fe2"}));
}

/// A two-frame-free dump header for `n` atoms over a 5 x 5 x 5 box.
std::string dump_head(const std::string& n) {
    return "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n" + n +
           "\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n";
}

FA_TEST(dump_repeated_required_blocks_are_errors) {
    // A second NUMBER OF ATOMS or ATOMS after a frame has completed belongs to no
    // frame: the frame ended at its last row, and no frame is open, so the block is
    // skipped (the spec's table: "No frame open: skip"). Item 13.
    const std::string count_twice = dump_head("1") + "ITEM: ATOMS id type x y z\n1 1 0 0 0\n"
                                    "ITEM: NUMBER OF ATOMS\n2\n";
    const auto once = read_lammps_dump(count_twice);
    FA_CHECK(once.size() == 1);
    FA_CHECK(once[0].size() == 1);
    const std::string atoms_twice = dump_head("1") + "ITEM: ATOMS id type x y z\n1 1 0 0 0\n"
                                    "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(read_lammps_dump(atoms_twice).size() == 1);
    // A repeated block inside an open frame is still an error, named after the frame.
    const std::string count_in_frame =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(format_error_of([&] { (void)read_lammps_dump(count_in_frame); }).find(
                 "frame 1 has a second ITEM: NUMBER OF ATOMS block") != std::string::npos);
    const std::string box_twice =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\nITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(box_twice); }).empty());
}

FA_TEST(dump_wide_header_with_short_rows_fails_fast) {
    // 10,000 columns and 10,000 short rows: the first row is rejected before
    // any per-column storage is sized from the header.
    std::string header = "ITEM: ATOMS";
    for (int c = 0; c < 10000; ++c) {
        header += " c" + std::to_string(c);
    }
    std::string text = dump_head("10000") + header + "\n";
    for (int r = 0; r < 10000; ++r) {
        text += "1 2\n";
    }
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(text); }).empty());
}

FA_TEST(dump_count_beyond_input_is_truncated) {
    // A count of 2^32 + 1 cannot be served by one row: the frame is truncated,
    // and as the only frame it is an error. Nothing narrows to 1 atom.
    const std::string text = dump_head("4294967297") + "ITEM: ATOMS id type x y z\n1 1 0 0 0\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(text); }).empty());
}

FA_TEST(dump_final_row_with_too_many_fields_is_error) {
    // A complete row with an extra field is malformed, not a truncated tail.
    const std::string text = dump_head("2") + "ITEM: ATOMS id type x y z\n1 1 0 0 0\n2 1 1 1 1 9\n";
    FA_CHECK(!format_error_of([&] { (void)read_lammps_dump(text); }).empty());
}

FA_TEST(dump_truncated_box_block_after_good_frame) {
    // The second frame ends after two BOX BOUNDS rows and a newline: it is a
    // truncated frame, so the good first frame is returned and marked.
    const std::string text =
        dump_head("1") + "ITEM: ATOMS id type x y z\n1 1 0 0 0\n"
        "ITEM: TIMESTEP\n1\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n";
    const auto frames = read_lammps_dump(text);
    FA_CHECK(frames.size() == 1);
    FA_CHECK(frames[0].size() == 1);
    FA_CHECK(frames[0].info()["truncated"].as_bool());
}

FA_TEST(dump_type_kept_alongside_element_column) {
    // The element names the species; the type column is still an integer array.
    const Atoms atoms = read_lammps_dump(
        one_atom_dump("ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5", "id type element x y z",
                      "1 7 Si 0 0 0"))
                            .at(0);
    FA_CHECK(atoms.numbers() == std::vector<int>({14}));
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Si"}));
    FA_CHECK(atoms.int_array("type").data == std::vector<std::int64_t>({7}));
}

FA_TEST(dump_lone_velocity_component_is_kept) {
    // vx without vy and vz does not complete a triplet: it stays as its own array.
    const Atoms atoms = read_lammps_dump(
        one_atom_dump("ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5", "id type element x y z vx",
                      "1 7 Si 0 0 0 0.5"))
                            .at(0);
    FA_CHECK(atoms.has_array("vx"));
    FA_CHECK_CLOSE(atoms.array("vx").data[0], 0.5, 1e-12);
    FA_CHECK(!atoms.has_momenta());
}

FA_TEST(dump_non_element_label_is_its_own_species) {
    // A type label that is not an element is its own species (dummy X).
    const Atoms atoms = read_lammps_dump(
        one_atom_dump("ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5", "id type x y z",
                      "1 Sodium 0 0 0"))
                            .at(0);
    FA_CHECK(atoms.labels() == std::vector<std::string>({"Sodium"}));
    FA_CHECK(atoms.numbers() == std::vector<int>({0}));
}

FA_TEST(dump_decimals_ignore_german_locale) {
    // Under de_DE the decimal separator is a comma; a dot must still parse,
    // for coordinates and for a custom numeric column.
    const char* saved_locale = std::setlocale(LC_NUMERIC, nullptr);
    const std::string restore = saved_locale != nullptr ? saved_locale : "C";
    if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") == nullptr) {
        return;  // locale not installed on this machine
    }
    const std::string text =
        dump_head("1") + "ITEM: ATOMS id type x y z c_w\n1 1 1.25 0.5 0.75 0.5\n";
    const auto frames = read_lammps_dump(text);
    std::setlocale(LC_NUMERIC, restore.c_str());
    FA_CHECK_CLOSE(frames[0].position(0).x, 1.25, 1e-12);
    FA_CHECK(frames[0].has_array("c_w"));
    FA_CHECK_CLOSE(frames[0].array("c_w").data[0], 0.5, 1e-12);
}

FA_TEST(data_decimals_ignore_german_locale) {
    const char* saved_locale = std::setlocale(LC_NUMERIC, nullptr);
    const std::string restore = saved_locale != nullptr ? saved_locale : "C";
    if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") == nullptr) {
        return;  // locale not installed on this machine
    }
    const std::string text =
        "t\n\n1 atoms\n1 atom types\n\n0 5 xlo xhi\n0 5 ylo yhi\n0 5 zlo zhi\n\n"
        "Masses\n\n1 55.845 # Fe\n\nAtoms # atomic\n\n1 1 1.25 0.5 0.75\n";
    const Atoms atoms = read_lammps_data(text);
    std::setlocale(LC_NUMERIC, restore.c_str());
    FA_CHECK_CLOSE(atoms.position(0).x, 1.25, 1e-12);
}

// An explicit types entry decides the species before the element column is
// looked at, so an element column the map overrides is never validated.
FA_TEST(dump_types_map_beats_element_column) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n"
        "0 4\n0 4\n0 4\nITEM: ATOMS id type element xs ys zs\n"
        "1 1 Qq 0.25 0.25 0.25\n2 2 O 0.5 0.5 0.5\n";
    LammpsDumpReadOptions options;
    options.types = {{1, "Fe1"}};
    const Atoms atoms = read_lammps_dump(text, options).front();
    FA_CHECK(atoms.labels() == (std::vector<std::string>{"Fe1", "O"}));
    FA_CHECK(atoms.numbers() == (std::vector<int>{26, 8}));
    FA_CHECK(atoms.int_array("type").data == (std::vector<std::int64_t>{1, 2}));
    // Without the map the unknown element is still an error.
    FA_CHECK_THROWS(read_lammps_dump(text), FormatError);
}

// Dump frame whose rows come in the given id order. Row for id k has
// x = k, y = 2k, z = 3k (box 0..1000), so a position names its atom.
std::string id_ordered_dump(const std::vector<int>& ids, const std::string& timestep = "0") {
    std::string text = "ITEM: TIMESTEP\n" + timestep + "\nITEM: NUMBER OF ATOMS\n" +
                       std::to_string(ids.size()) +
                       "\nITEM: BOX BOUNDS pp pp pp\n0 1000\n0 1000\n0 1000\n"
                       "ITEM: ATOMS id type x y z\n";
    for (const int id : ids) {
        text += std::to_string(id) + " 1 " + std::to_string(id) + " " + std::to_string(2 * id) +
                " " + std::to_string(3 * id) + "\n";
    }
    return text;
}

std::vector<std::int64_t> as_int64(const std::vector<int>& values) {
    return std::vector<std::int64_t>(values.begin(), values.end());
}

void check_id_rows(const Atoms& atoms, const std::vector<int>& expected_ids) {
    FA_CHECK(atoms.int_array("id").data == as_int64(expected_ids));
    FA_CHECK(atoms.size() == expected_ids.size());
    for (std::size_t k = 0; k < expected_ids.size() && k < atoms.size(); ++k) {
        const Vec3 p = atoms.position(k);
        FA_CHECK_CLOSE(p.x, expected_ids[k], 1e-9);
        FA_CHECK_CLOSE(p.y, 2.0 * expected_ids[k], 1e-9);
        FA_CHECK_CLOSE(p.z, 3.0 * expected_ids[k], 1e-9);
    }
}

Value::Map order_options(bool order, std::int64_t index = -1) {
    Value::Map options;
    options.emplace_back("order", Value(order));
    options.emplace_back("index", Value(index));
    return options;
}

// 200 atoms, ids 1..200 in a shuffled file order (7 is coprime with 200).
FA_TEST(dump_order_sorts_shuffled_ids_and_false_keeps_file_order) {
    std::vector<int> file_ids(200);
    for (int i = 0; i < 200; ++i) {
        file_ids[static_cast<std::size_t>(i)] = (i * 73) % 200 + 1;
    }
    const std::string text = id_ordered_dump(file_ids);
    std::vector<int> sorted(200);
    for (int i = 0; i < 200; ++i) {
        sorted[static_cast<std::size_t>(i)] = i + 1;
    }

    LammpsDumpReadOptions sort_on;
    check_id_rows(read_lammps_dump(text, sort_on).at(0), sorted);

    LammpsDumpReadOptions sort_off;
    sort_off.order = false;
    check_id_rows(read_lammps_dump(text, sort_off).at(0), file_ids);

    // Through the format API: read all, and read at index 0.
    Value::Map off;
    off.emplace_back("order", Value(false));
    check_id_rows(read_all(text, "lammps-dump", Value(off)).at(0), file_ids);
    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(false, 0))), file_ids);
    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(true, 0))), sorted);
    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(true))), sorted);
}

// Gapped ids 101..200 of a 200-atom system, shuffled (37 is coprime with 100).
FA_TEST(dump_order_gapped_ids_sorted_and_kept) {
    std::vector<int> file_ids(100);
    std::vector<int> sorted(100);
    for (int i = 0; i < 100; ++i) {
        file_ids[static_cast<std::size_t>(i)] = (i * 37) % 100 + 101;
        sorted[static_cast<std::size_t>(i)] = 101 + i;
    }
    const std::string text = id_ordered_dump(file_ids);

    check_id_rows(read_lammps_dump(text).at(0), sorted);
    LammpsDumpReadOptions sort_off;
    sort_off.order = false;
    check_id_rows(read_lammps_dump(text, sort_off).at(0), file_ids);
    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(false, 0))), file_ids);
    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(true, 0))), sorted);
}

// Two frames whose row order differs: read_all and read at index 1 follow the
// order option frame by frame.
FA_TEST(dump_order_is_per_frame_for_multi_frame_dumps) {
    const std::vector<int> first_file = {3, 1, 2};
    const std::vector<int> second_file = {2, 3, 1};
    const std::string text = id_ordered_dump(first_file, "0") + id_ordered_dump(second_file, "10");

    const auto off = read_all(text, "lammps-dump", Value(order_options(false)));
    FA_CHECK(off.size() == 2);
    check_id_rows(off[0], first_file);
    check_id_rows(off[1], second_file);

    const auto on = read_all(text, "lammps-dump", Value(order_options(true)));
    FA_CHECK(on.size() == 2);
    check_id_rows(on[0], {1, 2, 3});
    check_id_rows(on[1], {1, 2, 3});

    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(false, 1))), second_file);
    check_id_rows(fastatoms::io::read(text, "lammps-dump", Value(order_options(true, 1))), {1, 2, 3});
}

// Without an id column there is nothing to sort by: order is ignored.
FA_TEST(dump_order_ignored_without_id_column) {
    const std::string text =
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n3\nITEM: BOX BOUNDS pp pp pp\n"
        "0 10\n0 10\n0 10\nITEM: ATOMS type x y z\n"
        "2 3 0 0\n1 1 0 0\n2 2 0 0\n";
    LammpsDumpReadOptions sort_off;
    sort_off.order = false;
    const Atoms off = read_lammps_dump(text, sort_off).at(0);
    const Atoms on = read_lammps_dump(text).at(0);
    FA_CHECK(off.int_array("type").data == (std::vector<std::int64_t>{2, 1, 2}));
    FA_CHECK(on.int_array("type").data == (std::vector<std::int64_t>{2, 1, 2}));
    FA_CHECK(!on.has_int_array("id"));
}

// LAMMPS data file with two types (Fe, O masses), a cubic 0..10 box, and the
// given Atoms rows; `tail` is appended after them (e.g. a Velocities section).
std::string order_data(const std::string& atom_rows, int natoms, const std::string& tail = "") {
    return "t\n\n" + std::to_string(natoms) +
           " atoms\n2 atom types\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\n"
           "Masses\n\n1 55.845\n2 15.999\n\nAtoms # atomic\n\n" +
           atom_rows + tail;
}

Value::Map data_order_options(bool order) {
    Value::Map options;
    options.emplace_back("order", Value(order));
    return options;
}

// The issue's repro: rows 3, 1, 2 in the file.
FA_TEST(data_order_repro_sorts_by_id_and_false_keeps_file_order) {
    const std::string text = order_data("3 2 3.0 0 0\n1 1 1.0 0 0\n2 2 2.0 0 0\n", 3);

    const Atoms sorted = read_lammps_data(text);
    FA_CHECK(sorted.int_array("id").data == std::vector<std::int64_t>({1, 2, 3}));
    FA_CHECK(sorted.int_array("type").data == std::vector<std::int64_t>({1, 2, 2}));
    for (std::size_t k = 0; k < 3; ++k) {
        FA_CHECK_CLOSE(sorted.position(k).x, static_cast<double>(k + 1), 1e-9);
    }

    LammpsDataReadOptions off;
    off.order = false;
    const Atoms file = read_lammps_data(text, off);
    FA_CHECK(file.int_array("id").data == std::vector<std::int64_t>({3, 1, 2}));
    FA_CHECK(file.int_array("type").data == std::vector<std::int64_t>({2, 1, 2}));
    FA_CHECK_CLOSE(file.position(0).x, 3.0, 1e-9);
    FA_CHECK_CLOSE(file.position(1).x, 1.0, 1e-9);
    FA_CHECK_CLOSE(file.position(2).x, 2.0, 1e-9);
}

// Velocities are matched by id, so each velocity follows its atom in both
// orders: the Velocities rows come in a third order.
FA_TEST(data_order_velocities_follow_their_atom) {
    const std::string text =
        order_data("3 2 3.0 0 0\n1 1 1.0 0 0\n2 2 2.0 0 0\n", 3,
                   "\nVelocities\n\n2 20 21 22\n3 30 31 32\n1 10 11 12\n");
    const auto check_velocities = [](const Atoms& atoms) {
        const auto v = atoms.velocities();
        const auto ids = atoms.int_array("id").data;
        FA_CHECK(v.size() == 3 * ids.size());
        for (std::size_t k = 0; k < ids.size(); ++k) {
            const auto id = static_cast<double>(ids[k]);
            FA_CHECK_CLOSE(v[3 * k + 0], 10.0 * id, 1e-12);
            FA_CHECK_CLOSE(v[3 * k + 1], 10.0 * id + 1.0, 1e-12);
            FA_CHECK_CLOSE(v[3 * k + 2], 10.0 * id + 2.0, 1e-12);
        }
    };

    const Atoms sorted = read_lammps_data(text);
    FA_CHECK(sorted.int_array("id").data == std::vector<std::int64_t>({1, 2, 3}));
    check_velocities(sorted);

    LammpsDataReadOptions off;
    off.order = false;
    const Atoms file = read_lammps_data(text, off);
    FA_CHECK(file.int_array("id").data == std::vector<std::int64_t>({3, 1, 2}));
    check_velocities(file);
}

// Duplicate ids raise in both modes; the line is the second occurrence in file order.
FA_TEST(data_order_duplicate_ids_raise_in_both_modes) {
    const std::string text = order_data("2 1 1 1 1\n1 1 2 2 2\n2 2 3 3 3\n", 3);
    LammpsDataReadOptions off;
    off.order = false;
    for (const LammpsDataReadOptions& options : {LammpsDataReadOptions{}, off}) {
        const std::string message =
            format_error_of([&] { (void)read_lammps_data(text, options); });
        FA_CHECK(message == "LAMMPS line 18: duplicate atom id 2");
    }
    FA_CHECK(format_error_of([&] {
        (void)read_all(text, "lammps-data", Value(data_order_options(false)));
    }) == "LAMMPS line 18: duplicate atom id 2");
}

// The format API: read and read_all take "order" for lammps-data.
FA_TEST(data_order_through_format_dispatch) {
    const std::string text = order_data("3 2 3.0 0 0\n1 1 1.0 0 0\n2 2 2.0 0 0\n", 3);

    const Atoms off = fastatoms::io::read(text, "lammps-data", Value(data_order_options(false)));
    FA_CHECK(off.int_array("id").data == std::vector<std::int64_t>({3, 1, 2}));
    const auto all_off = read_all(text, "lammps-data", Value(data_order_options(false)));
    FA_CHECK(all_off.size() == 1);
    FA_CHECK(all_off.at(0).int_array("id").data == std::vector<std::int64_t>({3, 1, 2}));

    const Atoms on = fastatoms::io::read(text, "lammps-data", Value(data_order_options(true)));
    FA_CHECK(on.int_array("id").data == std::vector<std::int64_t>({1, 2, 3}));
    const auto all_on = read_all(text, "lammps-data", Value(data_order_options(true)));
    FA_CHECK(all_on.at(0).int_array("id").data == std::vector<std::int64_t>({1, 2, 3}));
    const Atoms defaults = fastatoms::io::read(text, "lammps-data");
    FA_CHECK(defaults.int_array("id").data == std::vector<std::int64_t>({1, 2, 3}));
}

FA_TEST_MAIN()
