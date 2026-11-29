// SPDX-License-Identifier: MIT
//
// Batched neighbour pairs against neighbor_pairs, filtered to the listed kind
// pairs and their cutoffs, frame by frame, on random periodic and free
// structures; then the edge cases of the batch (empty, one frame, kind pairs
// listed in both orders, kinds with no atoms, invalid input).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

Batch random_batch(std::mt19937& rng, std::size_t n, std::size_t frames, double size, double skew,
                   std::size_t n_kinds) {
    Batch b;
    std::uniform_int_distribution<int> kind(0, static_cast<int>(n_kinds) - 1);
    for (std::size_t a = 0; a < n; ++a) b.kinds.push_back(kind(rng));
    const Mat3 base = random_cell(rng, size, skew);
    std::uniform_real_distribution<double> scale(0.97, 1.03);
    std::uniform_real_distribution<double> step(-0.15, 0.15);
    Mat3 cell = base;
    std::vector<double> pos = random_positions(rng, Cell(base, {true, true, true}), n);
    for (std::size_t f = 0; f < frames; ++f) {
        if (f > 0) {
            const double s = scale(rng);
            for (double& v : cell.m) v *= s;
            for (double& v : pos) v = v * s + step(rng);
        }
        b.cells.insert(b.cells.end(), cell.m.begin(), cell.m.end());
        b.positions.insert(b.positions.end(), pos.begin(), pos.end());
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

FA_TEST_MAIN()
