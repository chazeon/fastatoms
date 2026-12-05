// SPDX-License-Identifier: MIT
//
// Batched neighbour pairs against neighbor_pairs, filtered to the listed kind
// pairs and their cutoffs, frame by frame, on random periodic and free
// structures; then the edge cases of the batch (empty, one frame, kind pairs
// listed in both orders, kinds with no atoms, invalid input).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "fastatoms/core/atoms.hpp"
#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/neighbor_batch.hpp"
#include "fastatoms/core/neighbor_list.hpp"
#include "testing.hpp"

using namespace fastatoms;

namespace {

using Pbc = std::array<bool, 3>;
using Key = std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t, std::int32_t>;

struct Entry {
    Key key;
    double d;
};

bool less_by_key(const Entry& a, const Entry& b) { return a.key < b.key; }

Key key_of(std::int32_t i, std::int32_t j, const std::array<std::int32_t, 3>& S) {
    return {i, j, S[0], S[1], S[2]};
}

bool lex_positive(const std::array<std::int32_t, 3>& S) {
    for (std::int32_t c : S) {
        if (c != 0) return c > 0;
    }
    return false;
}

/// A lower-triangular cell with positive diagonal; skew 0 gives orthorhombic.
Mat3 random_cell(std::mt19937& rng, double size, double skew) {
    std::uniform_real_distribution<double> length(0.85 * size, 1.15 * size);
    std::uniform_real_distribution<double> shear(-skew, skew);
    const double a = length(rng), b = length(rng), c = length(rng);
    return Mat3{a, 0.0, 0.0, shear(rng) * b, b, 0.0, shear(rng) * c, shear(rng) * c, c};
}

/// Positions in and a little outside the cell, so that wrapping is exercised.
std::vector<double> random_positions(std::mt19937& rng, const Cell& cell, std::size_t n) {
    std::uniform_real_distribution<double> frac(-0.2, 1.2);
    std::vector<double> out;
    for (std::size_t a = 0; a < n; ++a) {
        const Vec3 r = cell.cartesian(Vec3{frac(rng), frac(rng), frac(rng)});
        out.push_back(r.x);
        out.push_back(r.y);
        out.push_back(r.z);
    }
    return out;
}

/// The reference: neighbor_pairs with the largest cutoff, filtered by kind
/// pair, cutoff and the canonical rules of neighbour_batch.hpp.
std::vector<Entry> reference_frame(const std::vector<std::int32_t>& kinds, const Cell& cell,
                                   const std::vector<double>& positions,
                                   const std::vector<KindPair>& pairs) {
    std::map<std::pair<std::int32_t, std::int32_t>, double> cutoff;
    double cmax = 0.0;
    for (const KindPair& p : pairs) {
        auto key = std::make_pair(std::min(p.a, p.b), std::max(p.a, p.b));
        cutoff[key] = std::max(cutoff.count(key) ? cutoff[key] : 0.0, p.cutoff);
        cmax = std::max(cmax, p.cutoff);
    }
    std::vector<Entry> out;
    if (cutoff.empty()) return out;

    const std::size_t n = kinds.size();
    Atoms atoms(std::vector<int>(n, 1), positions, cell);
    NeighborOptions options;
    options.cutoff = cmax;
    options.full = true;
    const NeighborPairs full = neighbor_pairs(atoms, options);
    for (std::size_t k = 0; k < full.size(); ++k) {
        const std::int32_t i = full.i[k];
        const std::int32_t j = full.j[k];
        const std::array<std::int32_t, 3> S{full.S[3 * k], full.S[3 * k + 1], full.S[3 * k + 2]};
        const std::int32_t ka = kinds[i];
        const std::int32_t kb = kinds[j];
        const auto it = cutoff.find({std::min(ka, kb), std::max(ka, kb)});
        if (it == cutoff.end() || !(full.d[k] < it->second)) continue;
        bool keep;
        if (ka == kb) {
            keep = i < j || (i == j && lex_positive(S));
        } else {
            keep = ka < kb;  // i is the atom of the smaller kind
        }
        if (keep) out.push_back({key_of(i, j, S), full.d[k]});
    }
    std::sort(out.begin(), out.end(), less_by_key);
    return out;
}

/// The frame's entries of a batch, sorted like the reference.
std::vector<Entry> batch_frame(const NeighborBatch& batch, std::size_t f) {
    std::vector<Entry> out;
    for (std::size_t k = batch.offsets[f]; k < batch.offsets[f + 1]; ++k) {
        const std::array<std::int32_t, 3> S{batch.S[3 * k], batch.S[3 * k + 1], batch.S[3 * k + 2]};
        out.push_back({key_of(batch.i[k], batch.j[k], S), batch.d[k]});
    }
    std::sort(out.begin(), out.end(), less_by_key);
    return out;
}

/// Compares the batch's frame f with the reference, pair by pair.
void check_frame(const NeighborBatch& batch, std::size_t f, const std::vector<Entry>& expect) {
    const std::vector<Entry> got = batch_frame(batch, f);
    FA_CHECK(got.size() == expect.size());
    if (got.size() != expect.size()) return;
    for (std::size_t k = 0; k < got.size(); ++k) {
        FA_CHECK(got[k].key == expect[k].key);
        FA_CHECK(got[k].d == expect[k].d);  // same arithmetic: bit for bit
    }
}

/// Random frames: the first is random, each next one is the previous with
/// every atom moved a little and the cell rescaled (an NPT-like change).
struct Batch {
    std::vector<std::int32_t> kinds;
    std::vector<double> positions;  // frames * n * 3
    std::vector<double> cells;      // frames * 9
};

/// `step` is the largest move of an atom per frame (Angstrom). With `crossings`,
/// about one atom in ten is moved by a lattice vector in every frame after the
/// first, as a wrapped MD code does when an atom crosses a periodic face.
Batch random_batch(std::mt19937& rng, std::size_t n, std::size_t frames, double size, double skew,
                   std::size_t n_kinds, double step = 0.15, bool crossings = false,
                   const Pbc& pbc = {true, true, true}, double strain = 0.03) {
    Batch b;
    std::uniform_int_distribution<int> kind(0, static_cast<int>(n_kinds) - 1);
    for (std::size_t a = 0; a < n; ++a) b.kinds.push_back(kind(rng));
    const Mat3 base = random_cell(rng, size, skew);
    std::uniform_real_distribution<double> scale(1.0 - strain, 1.0 + strain);
    std::uniform_real_distribution<double> move(-step, step);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    Mat3 cell = base;
    std::vector<double> pos = random_positions(rng, Cell(base, {true, true, true}), n);
    for (std::size_t f = 0; f < frames; ++f) {
        if (f > 0) {
            const double s = scale(rng);
            for (double& v : cell.m) v *= s;
            for (double& v : pos) v = v * s + move(rng);
        }
        std::vector<double> frame_pos = pos;
        if (crossings && f > 0) {
            for (std::size_t a = 0; a < n; ++a) {
                if (unit(rng) > 0.1) continue;
                const std::size_t k = static_cast<std::size_t>(unit(rng) * 3.0) % 3;
                if (!pbc[k]) continue;
                const double sign = unit(rng) < 0.5 ? -1.0 : 1.0;
                for (std::size_t c = 0; c < 3; ++c) frame_pos[3 * a + c] += sign * cell(k, c);
            }
        }
        b.cells.insert(b.cells.end(), cell.m.begin(), cell.m.end());
        b.positions.insert(b.positions.end(), frame_pos.begin(), frame_pos.end());
    }
    return b;
}

void run_parity(std::uint32_t seed, std::size_t n, const Pbc& pbc, double size, double skew,
                const std::vector<KindPair>& pairs, std::size_t frames) {
    std::mt19937 rng(seed);
    const Batch b = random_batch(rng, n, frames, size, skew, 3);
    const NeighborBatch out = neighbor_pairs_batch(b.kinds, pbc, pairs, b.positions.data(),
                                                   b.cells.data(), frames);
    FA_CHECK(out.offsets.size() == frames + 1);
    for (std::size_t f = 0; f < frames; ++f) {
        const Mat3 cell_m = Mat3{b.cells[9 * f], b.cells[9 * f + 1], b.cells[9 * f + 2],
                                 b.cells[9 * f + 3], b.cells[9 * f + 4], b.cells[9 * f + 5],
                                 b.cells[9 * f + 6], b.cells[9 * f + 7], b.cells[9 * f + 8]};
        const Cell cell(cell_m, pbc);
        const std::vector<double> pos(b.positions.begin() + 3 * n * f,
                                      b.positions.begin() + 3 * n * (f + 1));
        const std::vector<Entry> expect = reference_frame(b.kinds, cell, pos, pairs);
        FA_CHECK(!expect.empty());  // a parity check against nothing proves nothing
        check_frame(out, f, expect);
    }
}

}  // namespace

FA_TEST(batch_matches_list_orthorhombic_with_images) {
    // Cutoffs above half the cell: several images of a partner appear.
    run_parity(1, 60, {true, true, true}, 5.0, 0.0,
               {{0, 1, 2.6}, {1, 2, 3.1}, {2, 2, 2.9}}, 3);
}

FA_TEST(batch_matches_list_triclinic) {
    run_parity(2, 150, {true, true, true}, 8.0, 0.35,
               {{0, 1, 2.64}, {2, 1, 2.64}, {0, 0, 4.5}}, 4);
}

FA_TEST(batch_matches_list_small_and_large_cutoffs) {
    run_parity(3, 120, {true, true, true}, 6.0, 0.2, {{0, 1, 0.5}, {1, 2, 0.9}}, 2);
    run_parity(4, 40, {true, true, true}, 3.0, 0.1, {{0, 2, 7.5}, {1, 1, 6.0}}, 2);
}

FA_TEST(batch_matches_list_mixed_periodicity) {
    run_parity(5, 100, {true, true, false}, 7.0, 0.3, {{0, 1, 2.8}, {1, 2, 3.3}}, 3);
    run_parity(6, 100, {true, false, false}, 7.0, 0.3, {{0, 1, 2.8}, {0, 2, 3.3}}, 2);
    run_parity(7, 80, {false, false, false}, 7.0, 0.3, {{0, 1, 2.8}, {1, 2, 3.3}}, 2);
}

FA_TEST(batch_empty_pairs_and_empty_batch) {
    const std::vector<std::int32_t> kinds{0, 1, 0};
    const std::vector<double> cells(9, 0.0);
    const std::vector<double> positions(9, 0.5);
    const NeighborBatch none = neighbor_pairs_batch(kinds, {true, true, true}, {}, positions.data(),
                                                    cells.data(), 0);
    FA_CHECK(none.offsets.size() == 1);
    FA_CHECK(none.size() == 0);

    const NeighborBatch no_pairs = neighbor_pairs_batch(kinds, {false, false, false}, {},
                                                        positions.data(), nullptr, 0);
    FA_CHECK(no_pairs.size() == 0);

    std::vector<double> cell9{5, 0, 0, 0, 5, 0, 0, 0, 5};
    // One atom of kind 1, whose nearest image is 5 A away: no self pairs.
    const NeighborBatch lone = neighbor_pairs_batch(kinds, {true, true, true}, {{1, 1, 3.0}},
                                                    positions.data(), cell9.data(), 1);
    FA_CHECK(lone.offsets.size() == 2);
    FA_CHECK(lone.size() == 0);
}

FA_TEST(batch_single_frame_equals_first_frame_of_batch) {
    std::mt19937 rng(11);
    const Batch b = random_batch(rng, 90, 3, 6.0, 0.25, 2);
    const Pbc pbc{true, true, true};
    const std::vector<KindPair> pairs{{0, 1, 2.7}, {1, 1, 3.2}};
    const NeighborBatch all = neighbor_pairs_batch(b.kinds, pbc, pairs, b.positions.data(),
                                                   b.cells.data(), 3);
    const NeighborBatch one = neighbor_pairs_batch(b.kinds, pbc, pairs, b.positions.data(),
                                                   b.cells.data(), 1);
    FA_CHECK(one.offsets.size() == 2);
    FA_CHECK(one.size() == all.offsets[1]);
    check_frame(one, 0, batch_frame(all, 0));
}

FA_TEST(batch_kind_pair_listed_in_both_orders_merges_to_larger_cutoff) {
    std::mt19937 rng(12);
    const Batch b = random_batch(rng, 80, 2, 6.0, 0.2, 2);
    const Pbc pbc{true, true, true};
    const NeighborBatch both = neighbor_pairs_batch(b.kinds, pbc, {{0, 1, 2.2}, {1, 0, 3.0}},
                                                    b.positions.data(), b.cells.data(), 2);
    const NeighborBatch single = neighbor_pairs_batch(b.kinds, pbc, {{0, 1, 3.0}},
                                                      b.positions.data(), b.cells.data(), 2);
    FA_CHECK(both.size() == single.size());
    for (std::size_t f = 0; f < 2; ++f) check_frame(both, f, batch_frame(single, f));
}

FA_TEST(batch_kind_with_no_atoms_gives_no_pairs) {
    std::mt19937 rng(13);
    const Batch b = random_batch(rng, 50, 2, 6.0, 0.2, 2);  // kinds 0 and 1 only
    const NeighborBatch out = neighbor_pairs_batch(b.kinds, {true, true, true},
                                                   {{0, 7, 4.0}, {7, 7, 4.0}},
                                                   b.positions.data(), b.cells.data(), 2);
    FA_CHECK(out.size() == 0);
    FA_CHECK(out.offsets.size() == 3);
}

FA_TEST(batch_rejects_bad_input) {
    const std::vector<std::int32_t> kinds{0, 1};
    const std::vector<double> positions(6, 0.0);
    const std::vector<double> cells{4, 0, 0, 0, 4, 0, 0, 0, 4};
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, {true, true, true}, {{0, 1, -1.0}},
                                         positions.data(), cells.data(), 1),
                    std::invalid_argument);
    FA_CHECK_THROWS(neighbor_pairs_batch({0, -1}, {true, true, true}, {{0, 1, 2.0}},
                                         positions.data(), cells.data(), 1),
                    std::invalid_argument);
    const std::vector<double> singular(9, 0.0);
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, {true, true, true}, {{0, 1, 2.0}},
                                         positions.data(), singular.data(), 1),
                    std::invalid_argument);
}

namespace {

/// With a skin, every frame must match the skin-0 search exactly, whatever the
/// rebuilds. Returns the number of rebuilds of the skin run.
std::size_t run_skin(std::uint32_t seed, std::size_t n, const Pbc& pbc, double size, double skew,
                     const std::vector<KindPair>& pairs, std::size_t frames, double skin,
                     double step, bool crossings, double strain = 0.03) {
    std::mt19937 rng(seed);
    const Batch b = random_batch(rng, n, frames, size, skew, 3, step, crossings, pbc, strain);
    const NeighborBatch exact = neighbor_pairs_batch(b.kinds, pbc, pairs, b.positions.data(),
                                                     b.cells.data(), frames, 0.0);
    const NeighborBatch skinned = neighbor_pairs_batch(b.kinds, pbc, pairs, b.positions.data(),
                                                       b.cells.data(), frames, skin);
    FA_CHECK(skinned.offsets.size() == frames + 1);
    FA_CHECK(skinned.rebuilds >= 1);
    FA_CHECK(skinned.rebuilds <= frames);
    FA_CHECK(exact.rebuilds == frames);
    for (std::size_t f = 0; f < frames; ++f) {
        check_frame(skinned, f, batch_frame(exact, f));
    }
    return skinned.rebuilds;
}

}  // namespace

FA_TEST(skin_matches_skin_zero_on_random_walk) {
    for (double skin : {0.5, 1.0, 1.5}) {
        run_skin(21, 150, {true, true, true}, 8.0, 0.3, {{0, 1, 2.64}, {2, 1, 2.64}, {0, 0, 4.5}},
                 8, skin, 0.15, false);
    }
}

FA_TEST(skin_matches_skin_zero_under_npt_cell_change) {
    // Each frame rescales the cell by up to 3 %, the atoms with it, and moves
    // them a little more: the strain term of the rebuild test is exercised.
    for (double skin : {0.5, 1.5}) {
        run_skin(22, 120, {true, true, true}, 7.0, 0.25, {{0, 1, 2.8}, {1, 2, 3.3}}, 10, skin, 0.3,
                 false);
    }
}

FA_TEST(skin_follows_cell_strain_with_no_atomic_motion) {
    // The atoms only follow the cell (affine scaling, up to 20 % a frame, so the
    // cell drifts by a lot over the batch): no atom moves relative to the cell, and
    // the list is only right if the rebuild test sees the strain.
    const std::size_t rebuilds = run_skin(27, 100, {true, true, true}, 6.0, 0.2,
                                          {{0, 1, 2.6}, {1, 2, 2.9}}, 10, 0.5, 0.0, false, 0.2);
    FA_CHECK(rebuilds >= 2);
}

FA_TEST(skin_matches_skin_zero_with_atoms_crossing_faces) {
    run_skin(23, 120, {true, true, true}, 6.0, 0.2, {{0, 1, 2.6}, {1, 2, 2.9}}, 10, 1.0, 0.2, true);
    run_skin(24, 100, {true, true, false}, 6.0, 0.2, {{0, 1, 2.6}, {0, 2, 3.0}}, 8, 0.5, 0.2, true);
}

FA_TEST(skin_rebuilds_when_atoms_move_far) {
    // Steps of up to 1 A against a 0.5 A skin: most frames rebuild.
    const std::size_t rebuilds = run_skin(25, 90, {true, true, true}, 6.0, 0.2,
                                          {{0, 1, 2.6}, {1, 2, 2.9}}, 8, 0.5, 1.0, false);
    FA_CHECK(rebuilds >= 4);
}

FA_TEST(skin_rejects_negative_skin) {
    const std::vector<std::int32_t> kinds{0, 1};
    const std::vector<double> positions(6, 0.0);
    const std::vector<double> cells{4, 0, 0, 0, 4, 0, 0, 0, 4};
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, {true, true, true}, {{0, 1, 2.0}}, positions.data(),
                                         cells.data(), 1, -0.5),
                    std::invalid_argument);
}

FA_TEST(batch_rejects_non_finite_and_huge_input) {
    const std::vector<std::int32_t> kinds{0, 1};
    const std::vector<KindPair> pairs{{0, 1, 2.0}};
    const Pbc pbc{true, true, true};
    const std::vector<double> cell{4, 0, 0, 0, 4, 0, 0, 0, 4};
    const std::vector<double> positions{1, 1, 1, 2, 2, 2};
    const double nan = std::nan("");
    const double inf = std::numeric_limits<double>::infinity();

    std::vector<double> p = positions;
    p[2] = nan;
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, pairs, p.data(), cell.data(), 1), std::invalid_argument);
    p = positions;
    p[0] = 1e300;  // far beyond 1e6 cells
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, pairs, p.data(), cell.data(), 1), std::invalid_argument);
    std::vector<double> c = cell;
    c[4] = inf;
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, pairs, positions.data(), c.data(), 1), std::invalid_argument);
    c = cell;
    c[0] = nan;
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, pairs, positions.data(), c.data(), 1), std::invalid_argument);
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, pairs, positions.data(), cell.data(), 1, inf),
                    std::invalid_argument);
    // A cutoff far longer than the cell is refused rather than searched.
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, {{0, 1, 1e4}}, positions.data(), cell.data(), 1),
                    std::invalid_argument);
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, {{0, 1, 1e300}}, positions.data(), cell.data(), 1),
                    std::invalid_argument);
}

FA_TEST(batch_wide_wraps_match_reference) {
    // Atoms about a million cells from the origin: the wrap counts span about
    // 2e6 on each axis, so the shift table is far too large to build. The
    // search must still agree with neighbor_pairs.
    const Mat3 cell_m{5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0};
    const Cell cell(cell_m, {true, true, true});
    const std::vector<std::int32_t> kinds{0, 1, 0, 1, 1};
    const std::vector<Vec3> frac{{0.2, 0.3, 0.4},
                                 {-999999.8, 0.3, 0.4},
                                 {999999.2, 0.35, 0.4},
                                 {-999999.5, 0.9, 0.1},
                                 {-999999.6, 0.3, 0.45}};
    std::vector<double> positions;
    for (const Vec3& f : frac) {
        const Vec3 r = cell.cartesian(f);
        positions.insert(positions.end(), {r.x, r.y, r.z});
    }
    const std::vector<KindPair> pairs{{0, 1, 2.0}, {1, 1, 2.5}};
    std::vector<double> cells(cell_m.m.begin(), cell_m.m.end());
    const NeighborBatch out = neighbor_pairs_batch(kinds, {true, true, true}, pairs, positions.data(),
                                                   cells.data(), 1);
    const std::vector<Entry> expect = reference_frame(kinds, cell, positions, pairs);
    FA_CHECK(!expect.empty());
    check_frame(out, 0, expect);
}

FA_TEST(skin_below_the_cutoff_ulp_still_finds_every_pair) {
    // cutoff + skin rounds to the cutoff, so the stored list has no skin at
    // all: a pair at d = 1 - 1 ulp in frame 1 must still be found.
    const std::vector<std::int32_t> kinds{0, 0};
    const std::vector<double> positions{0x1p-54, 0, 0, 1, 0, 0, 0x1p-54 + 0x1p-106, 0, 0, 1, 0, 0};
    const std::vector<double> cells(18, 0.0);
    const NeighborBatch plain =
        neighbor_pairs_batch(kinds, {false, false, false}, {{0, 0, 1.0}}, positions.data(), cells.data(), 2);
    const NeighborBatch skinned = neighbor_pairs_batch(kinds, {false, false, false}, {{0, 0, 1.0}},
                                                       positions.data(), cells.data(), 2, 0x1p-55);
    FA_CHECK(plain.offsets == skinned.offsets);
    FA_CHECK(plain.d == skinned.d);
}

FA_TEST(batch_many_kinds_bounds_the_bin_table) {
    // 2000 listed kinds over 4000 atoms: the per-kind bin table would be
    // 2000 x 16000 entries at 4 bins per atom; the bins shrink instead, and
    // the pairs are unchanged.
    const Mat3 cell_m{20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
    const Cell cell(cell_m, {true, true, true});
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 20.0);
    const std::size_t n = 4000;
    std::vector<std::int32_t> kinds(n);
    std::vector<double> positions(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        kinds[i] = static_cast<std::int32_t>(i % 2000);
        for (std::size_t k = 0; k < 3; ++k) {
            positions[3 * i + k] = u(rng);
        }
    }
    std::vector<KindPair> pairs;
    for (std::int32_t k = 0; k < 2000; ++k) {
        pairs.push_back({k, k, 12.0});
    }
    pairs.push_back({0, 1, 9.0});
    std::vector<double> cells(cell_m.m.begin(), cell_m.m.end());
    const NeighborBatch out = neighbor_pairs_batch(kinds, {true, true, true}, pairs, positions.data(),
                                                   cells.data(), 1);
    const std::vector<Entry> expect = reference_frame(kinds, cell, positions, pairs);
    FA_CHECK(!expect.empty());
    check_frame(out, 0, expect);
}

namespace {

/// One frame in the given cell, checked against the reference: elongated and
/// slab cells, and cells whose bin budget binds (the bins shrink to fit it).
void run_fixed_cell(std::uint32_t seed, std::size_t n, const Mat3& cell_m, const Pbc& pbc,
                    const std::vector<KindPair>& pairs) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> kind(0, 2);
    std::vector<std::int32_t> kinds(n);
    for (std::int32_t& k : kinds) k = kind(rng);
    const Cell cell(cell_m, pbc);
    const std::vector<double> positions = random_positions(rng, cell, n);
    const std::vector<double> cells(cell_m.m.begin(), cell_m.m.end());
    const NeighborBatch out =
        neighbor_pairs_batch(kinds, pbc, pairs, positions.data(), cells.data(), 1);
    const std::vector<Entry> expect = reference_frame(kinds, cell, positions, pairs);
    FA_CHECK(!expect.empty());
    check_frame(out, 0, expect);
}

}  // namespace

FA_TEST(batch_elongated_cells_match_list) {
    // A 1x1xN stack: one long periodic axis, which takes the bins.
    run_fixed_cell(31, 240, Mat3{4.0, 0, 0, 0, 4.0, 0, 0, 0, 160.0}, {true, true, true},
                   {{0, 1, 2.6}, {1, 1, 2.6}});
    // A slab: two periodic axes, the third free and long.
    run_fixed_cell(32, 300, Mat3{12.0, 0, 0, 0, 12.0, 0, 0, 0, 120.0}, {true, true, false},
                   {{0, 1, 2.6}, {1, 2, 2.6}});
    // Bin budget binds: the natural counts (10 x 10 x 10) are over 4 bins per
    // atom (400), so every count is scaled down together.
    run_fixed_cell(33, 100, Mat3{40.0, 0, 0, 0, 40.0, 0, 0, 0, 40.0}, {true, true, true},
                   {{0, 1, 4.0}, {1, 2, 4.0}});
    // Elongated and over budget: natural counts 5 x 5 x 50 for 150 atoms, scaled to fit 600.
    run_fixed_cell(34, 150, Mat3{20.0, 0, 0, 0, 20.0, 0, 0, 0, 200.0}, {true, true, true},
                   {{0, 1, 4.0}, {0, 2, 4.0}});
}

FA_TEST(far_atoms_batch_rules_are_per_atom_and_fractional_only_for_listed_kinds) {
    // Kinds 0 and 1 are listed (pair 0-1), kind 2 is not. Cell 10 A, all periodic.
    const Pbc pbc{{true, true, true}};
    const std::vector<std::int32_t> kinds{0, 1, 2, 0};
    const std::vector<KindPair> pairs{{0, 1, 2.0}};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> cells{10, 0, 0, 0, 10, 0, 0, 0, 10, 10, 0, 0, 0, 10, 0, 0, 0, 10};
    const std::vector<double> positions{
        nan, 5, 5,            // frame 0, atom 0 (listed): non-finite
        2e7 + 5, 5, 5,        // atom 1 (listed): f = 2e6 cells
        2e7 + 5, 5, 5,        // atom 2 (not listed): not checked fractionally
        5, 5, 5,              // atom 3 (listed): fine
        1, 1, 1,  2, 2, 2,  3, 3, 3,  4, nan, 4,  // frame 1: atom 3 (listed) non-finite
    };
    // Frame 1 has atoms 0..3 at (1,1,1), (2,2,2), (3,3,3), (4,nan,4): only atom 3 is far.
    const FarAtomsBatch far = far_atoms_batch(kinds, pbc, pairs, positions.data(), cells.data(), 2);
    FA_CHECK(far.offsets == (std::vector<std::size_t>{0, 2, 3}));
    FA_CHECK(far.indices == (std::vector<std::int32_t>{0, 1, 3}));

    // An unlisted atom with a non-finite coordinate is far in every frame.
    const std::vector<double> unlisted_nan{5, 5, 5, 5, 5, 5, nan, 5, 5, 5, 5, 5};
    const FarAtomsBatch unlisted = far_atoms_batch(kinds, pbc, pairs, unlisted_nan.data(),
                                                   cells.data(), 1);
    FA_CHECK(unlisted.indices == (std::vector<std::int32_t>{2}));

    // With no pairs no fractional check runs, as neighbor_pairs_batch does.
    const std::vector<double> none{2e7 + 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5};
    const FarAtomsBatch no_pairs = far_atoms_batch(kinds, pbc, {}, none.data(), cells.data(), 1);
    FA_CHECK(no_pairs.indices.empty());
}

FA_TEST(far_atoms_batch_removal_lets_the_batch_match_the_reference) {
    // Per frame: drop that frame's far atoms, then the batch on the kept atoms
    // must succeed and match the reference on them.
    std::mt19937 rng(20261204);
    const std::vector<KindPair> pairs{{0, 1, 2.5}, {1, 1, 2.5}};
    int tested = 0;
    int with_outliers = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const Pbc pbc{{(trial & 1) != 0, (trial & 2) != 0, (trial & 4) != 0}};
        const std::size_t n = 6 + static_cast<std::size_t>(trial % 7);
        const std::size_t frames = 3;
        Batch b = random_batch(rng, n, frames, 6.0, 0.2, 3, 0.15, false, pbc);
        std::uniform_int_distribution<std::size_t> pick(0, n - 1);
        std::uniform_int_distribution<int> kind_of(0, 2);
        std::uniform_int_distribution<int> how(0, 2);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        for (std::size_t f = 0; f < frames; ++f) {
            if (coin(rng) < 0.5) continue;
            const std::size_t a = pick(rng);
            b.kinds[a] = 0;  // a listed kind, so the fractional rule applies to it
            double& x = b.positions[3 * n * f + 3 * a];
            switch (how(rng)) {
                case 0: x = std::numeric_limits<double>::quiet_NaN(); break;
                case 1: x += 2e7; break;
                default: x += 1e100; break;
            }
            ++with_outliers;
        }
        (void)kind_of;

        const FarAtomsBatch far =
            far_atoms_batch(b.kinds, pbc, pairs, b.positions.data(), b.cells.data(), frames);
        FA_CHECK(far.offsets.size() == frames + 1);
        for (std::size_t f = 0; f < frames; ++f) {
            std::vector<bool> drop(n, false);
            for (std::size_t k = far.offsets[f]; k < far.offsets[f + 1]; ++k) {
                drop[static_cast<std::size_t>(far.indices[k])] = true;
            }
            std::vector<std::int32_t> kinds_kept;
            std::vector<double> pos_kept;
            for (std::size_t a = 0; a < n; ++a) {
                if (drop[a]) continue;
                kinds_kept.push_back(b.kinds[a]);
                for (std::size_t c = 0; c < 3; ++c) {
                    pos_kept.push_back(b.positions[3 * n * f + 3 * a + c]);
                }
            }
            if (kinds_kept.empty()) continue;
            const std::vector<double> cell_f(b.cells.begin() + 9 * f, b.cells.begin() + 9 * (f + 1));
            const Mat3 cell_m{cell_f[0], cell_f[1], cell_f[2], cell_f[3], cell_f[4],
                              cell_f[5], cell_f[6], cell_f[7], cell_f[8]};
            NeighborBatch single;
            try {
                single = neighbor_pairs_batch(kinds_kept, pbc, pairs, pos_kept.data(), cell_f.data(), 1);
            } catch (const std::exception& error) {
                std::printf("    trial %d frame %zu: batch threw on the kept atoms: %s\n", trial, f,
                            error.what());
                FA_CHECK(false);
                continue;
            }
            const Cell cell(cell_m, pbc);
            const std::vector<Entry> expect = reference_frame(kinds_kept, cell, pos_kept, pairs);
            if (expect.empty()) {
                FA_CHECK(batch_frame(single, 0).empty());
            } else {
                check_frame(single, 0, expect);
            }
            ++tested;
        }
    }
    FA_CHECK(with_outliers >= 40);
    FA_CHECK(tested >= 100);
}

FA_TEST(batch_output_cap_refuses_a_dense_frame_before_search) {
    // 20000 listed atoms in a 10 A cube, cutoff 5: about 4e8 * (4/3) pi 125 / 1000 / 2
    // = 1.05e8 pairs per frame, over the 5e7 cap. The frame is refused before the
    // search runs.
    std::mt19937_64 rng(20261205);
    std::uniform_real_distribution<double> unit(0.0, 10.0);
    std::vector<double> positions;
    for (std::size_t k = 0; k < 3 * 20000; ++k) {
        positions.push_back(unit(rng));
    }
    const std::vector<std::int32_t> kinds(20000, 0);
    const std::vector<double> cells{10, 0, 0, 0, 10, 0, 0, 0, 10};
    const std::array<bool, 3> pbc{{true, true, true}};
    const std::vector<KindPair> pairs{{0, 0, 5.0}};
    FA_CHECK_THROWS(neighbor_pairs_batch(kinds, pbc, pairs, positions.data(), cells.data(), 1),
                    std::invalid_argument);
    // The atoms are valid, so far_atoms_batch reports nothing for them.
    FA_CHECK(far_atoms_batch(kinds, pbc, pairs, positions.data(), cells.data(), 1).indices.empty());
}

FA_TEST_MAIN()
