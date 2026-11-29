// SPDX-License-Identifier: MIT
#include "fastatoms/core/neighbor_list.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "vesin.h"
#include "fastatoms/core/neighbor_internal.hpp"

namespace fastatoms {
namespace {

using neighbor_detail::Image;
using neighbor_detail::ase_image;
using neighbor_detail::check_periodic_cell;
using neighbor_detail::kMaxFractional;
using neighbor_detail::ShiftTable;

/// vesin refuses cutoffs at or below this value.
constexpr double kMinCutoff = 1e-6;

/// Cutoffs below this are searched in a scaled copy of the geometry, so that
/// the vesin cutoff stays well above kMinCutoff. The pairs are still tested
/// against the original cutoff, and D and d are recomputed from the original
/// coordinates, so the scaling only affects which candidates vesin returns.
constexpr double kScaleBelow = 1e-3;

/// Owns a vesin list so that it is freed on every exit path.
struct VesinList {
    VesinNeighborList list;
    ~VesinList() { vesin_free(&list); }
};

/// The box and periodicity handed to vesin.
struct VesinBox {
    Mat3 box;
    std::array<bool, 3> periodic;
    /// Extent of the atoms along each non-periodic row, in the units of the
    /// box (zero for periodic rows).
    std::array<double, 3> extent{};
};

/// The box handed to vesin. Periodic rows are the cell's own vectors.
///
/// With no periodic axis, each non-periodic row is an orthogonal vector with
/// length (extent + cutoff) of the bounding box along that axis, and vesin is
/// told that no axis is periodic; this gives a well-formed box for any cell,
/// including a zero one for a molecule.
///
/// With mixed periodicity, vesin is told that every axis is periodic. Each
/// non-periodic row is a unit vector orthogonal to the periodic rows, scaled to
/// the extent of the atoms along it plus twice the cutoff. Periodic rows have
/// no component along it, so an image shifted along such a row sits at least
/// 2 * cutoff further from the other atom than the atoms are apart, and vesin
/// never reports it. The results are the same as for a non-periodic axis,
/// but vesin's cell list is not expanded over the whole length of that axis
/// (which costs O(cells^2) and reaches seconds for a few atoms spread over
/// a vacuum of a few thousand angstrom).
///
/// Shifts along non-periodic axes are zero in the result, so these rows never
/// enter it.
[[nodiscard]] VesinBox vesin_box(const double* positions, std::size_t n, const Mat3& cell,
                                 const std::array<bool, 3>& pbc, double cutoff) {
    std::array<Vec3, 3> out{cell.row(0), cell.row(1), cell.row(2)};

    std::vector<std::size_t> periodic;
    std::vector<std::size_t> free_axes;
    for (std::size_t k = 0; k < 3; ++k) {
        (pbc[k] ? periodic : free_axes).push_back(k);
    }
    if (free_axes.empty()) {
        return {cell, pbc};
    }

    std::array<Vec3, 3> replacement{};
    if (periodic.empty()) {
        // No periodicity: any orthogonal frame will do.
        replacement = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    } else if (periodic.size() == 1) {
        // One periodic row: two free directions orthogonal to it.
        const Vec3 a = cell.row(periodic[0]).normalized();
        // Start from the Cartesian axis least aligned with a.
        std::size_t e = 0;
        for (std::size_t k = 1; k < 3; ++k) {
            if (std::abs(a[k]) < std::abs(a[e])) {
                e = k;
            }
        }
        Vec3 axis{};
        axis[e] = 1.0;
        const Vec3 u = cross(a, axis).normalized();
        const Vec3 v = cross(a, u);
        replacement = {u, v, Vec3{}};
    } else {
        // Two periodic rows: the free one is their normal.
        const Vec3 normal = cross(cell.row(periodic[0]), cell.row(periodic[1])).normalized();
        replacement = {normal, normal, normal};
    }

    VesinBox result{};
    if (periodic.empty()) {
        std::array<double, 3> lo{positions[0], positions[1], positions[2]};
        std::array<double, 3> hi = lo;
        for (std::size_t i = 1; i < n; ++i) {
            for (std::size_t k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], positions[3 * i + k]);
                hi[k] = std::max(hi[k], positions[3 * i + k]);
            }
        }
        for (std::size_t f = 0; f < free_axes.size(); ++f) {
            const std::size_t k = free_axes[f];
            const double length = (hi[k] - lo[k]) + cutoff;
            out[k] = replacement[f] * length;
            result.extent[k] = hi[k] - lo[k];
        }
        result.box = Mat3::from_rows(out[0], out[1], out[2]);
        result.periodic = {false, false, false};
        return result;
    }

    for (std::size_t f = 0; f < free_axes.size(); ++f) {
        const std::size_t k = free_axes[f];
        const Vec3& dir = replacement[f];
        double proj_lo = 0.0;
        double proj_hi = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const Vec3 r{positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]};
            const double p = dot(dir, r);
            proj_lo = (i == 0) ? p : std::min(proj_lo, p);
            proj_hi = (i == 0) ? p : std::max(proj_hi, p);
        }
        const double length = (proj_hi - proj_lo) + 2.0 * cutoff;
        out[k] = dir * length;
        result.extent[k] = proj_hi - proj_lo;
    }
    result.box = Mat3::from_rows(out[0], out[1], out[2]);
    result.periodic = {true, true, true};
    return result;
}

/// vesin is asked for a slightly larger cutoff than the requested one. The
/// margin covers the rounding difference between vesin's distances and the
/// ones recomputed in finalize_pairs, so no pair with d < cutoff is lost. The
/// rounding error of a displacement grows with the coordinate magnitude, not
/// with the cutoff, so the margin also includes a few ulps of max_abs.
[[nodiscard]] double search_cutoff(double cutoff, double max_abs) {
    return cutoff * (1.0 + 1e-10) + 1e-12 +
           max_abs * 4.0 * std::numeric_limits<double>::epsilon();
}

/// Limits on far-away input, checked by check_far_input before vesin runs.
///
/// Extent along a non-periodic axis, in cutoffs: B = kMaxExtentInCutoffs.
/// vesin's CellList rescale (cpu_cell_list.cpp) sets the bin counts from the
/// axis ratios, with MAX = MAX_NUMBER_OF_CELLS = 1e5. Take one long axis of N
/// cutoffs and short axes at one bin:
///  - If the long axis is the one that enters the denominator (z in the
///    upstream code), its count is cbrt(MAX * N^2) = 46.4 * N^(2/3): 4.64e5
///    bins at N = 1e6 (B = 1e6), 2.15e6 at N = 1e7. This is the bound B = 1e6
///    is chosen for.
///  - If the long axis is the other one, the short axis gets cbrt(MAX / N),
///    which truncates to zero beyond N = MAX = 1e5 cutoffs; the >= 1 clamp then
///    gives one bin there and the long axis keeps about N bins. The patch
///    (cmake/Dependencies.cmake) caps the product and each count at MAX, so
///    memory is bounded, but the bin count is then no bound on search time.
///    The cutoff-height and predicted-output limits below are the bounds on
///    time and output.
constexpr double kMaxExtentInCutoffs = 1e6;

/// Cutoff over the face height of the cell along a periodic axis, rounded up.
/// vesin then searches that many cells to each side, so the search visits
/// (2R+1)^3 cells per atom. 16 is the limit chosen here (the batch path refuses
/// above 8); larger cutoffs should repeat the cell.
constexpr double kMaxCutoffHeights = 16.0;

/// Upper bound on the pairs a request may produce, in pairs. About 60 bytes per
/// pair, so 5e7 pairs is about 3 GB of output.
constexpr double kMaxPredictedPairs = 5e7;

/// Fractional coordinate limit on a free axis, in cells of its origin-based box
/// (see check_far_input). 2^28 keeps a shift, and the sum of three shifts in
/// vesin's cell arithmetic, within int32: 3 * 2^28 < 2^31.
constexpr double kMaxFreeFractional = 268435456.0;  // 2^28

/// Coordinate rounding: |x| * 2^-52 is the spacing of doubles at |x|, and a
/// distance between two coordinates is only resolved to about that. Input with
/// |x| * 2^-52 at or above this fraction of the cutoff is refused. At
/// |x| = 1e6 and a cutoff of 5 the ratio is 4.4e-11, far below 1e-3.
constexpr double kMaxRoundoffInCutoffs = 1e-3;

[[nodiscard]] std::string format_number(double value) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3g", value);
    return buf;
}

/// Rejects input that vesin cannot search with bounded memory and defined
/// integer arithmetic. It only rejects: valid input is not changed. Runs
/// before any allocation that depends on the input's magnitude.
void check_far_input(const double* positions, std::size_t n, const Mat3& cell,
                     const std::array<bool, 3>& pbc, double cutoff, bool full) {
    for (std::size_t k = 0; k < 3 * n; ++k) {
        if (!std::isfinite(positions[k])) {
            throw std::invalid_argument("neighbor_pairs: positions must be finite");
        }
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite(cell(r, c))) {
                throw std::invalid_argument("neighbor_pairs: cell entries must be finite");
            }
        }
    }

    double max_abs = 0.0;
    for (std::size_t k = 0; k < 3 * n; ++k) {
        max_abs = std::max(max_abs, std::abs(positions[k]));
    }
    if (max_abs * std::numeric_limits<double>::epsilon() >= kMaxRoundoffInCutoffs * cutoff) {
        throw std::invalid_argument(
            "neighbor_pairs: coordinates up to " + format_number(max_abs) +
            " are too large for a cutoff of " + format_number(cutoff) +
            ": their rounding error |x| * 2^-52 must stay below 1e-3 * cutoff");
    }

    // The box vesin searches: periodic rows are the cell's own, non-periodic
    // rows are scaled to the atoms' extent. Fractional coordinates and widths
    // are taken with respect to this box, the same one the cell list uses.
    // pbc is the caller's; box.periodic is vesin's, which is all-true for mixed
    // pbc. The non-periodic rows of a mixed box are periodic only to vesin.
    const VesinBox box = vesin_box(positions, n, cell, pbc, cutoff);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite(box.box(r, c))) {
                throw std::invalid_argument(
                    "neighbor_pairs: the atoms span a distance that is not finite");
            }
        }
    }
    const double det = box.box.determinant();
    if (det == 0.0) {
        throw std::invalid_argument("neighbor_pairs: the cell is singular");
    }
    const Mat3 inv = box.box.inverse();

    for (std::size_t k = 0; k < 3; ++k) {
        const double c0 = inv(0, k), c1 = inv(1, k), c2 = inv(2, k);
        const double width = 1.0 / std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
        const double heights = std::ceil(cutoff / width);
        if (pbc[k] && !(heights <= kMaxCutoffHeights)) {
            throw std::invalid_argument(
                "neighbor_pairs: the cutoff spans " + format_number(heights) +
                " cell heights along axis " + std::to_string(k) +
                "; at most 16 are supported (repeat the cell instead)");
        }
    }

    // Fractional coordinates in the box. On a periodic axis the image count is
    // what matters, so it is limited to kMaxFractional, as in neighbor_batch.
    // A free axis is not wrapped: its box is origin-based, with length extent
    // + cutoff, so the bin index is the coordinate over the cutoff, and only
    // the shift (and sums of up to three shifts) must stay in int32.
    for (std::size_t i = 0; i < n; ++i) {
        const double* r = positions + 3 * i;
        for (std::size_t k = 0; k < 3; ++k) {
            const double f = r[0] * inv(0, k) + r[1] * inv(1, k) + r[2] * inv(2, k);
            const double limit = pbc[k] ? kMaxFractional : kMaxFreeFractional;
            if (!(std::abs(f) <= limit)) {
                throw std::invalid_argument(
                    std::string("neighbor_pairs: an atom lies more than ") +
                    format_number(limit) + " cells from the origin along " +
                    (pbc[k] ? "a periodic" : "a free") + " axis " + std::to_string(k));
            }
        }
    }

    for (std::size_t k = 0; k < 3; ++k) {
        if (!pbc[k] && !(box.extent[k] <= kMaxExtentInCutoffs * cutoff)) {
            throw std::invalid_argument(
                "neighbor_pairs: the atoms span " + format_number(box.extent[k]) +
                " along non-periodic axis " + std::to_string(k) + ", more than 1e6 cutoffs (" +
                format_number(cutoff) + ")");
        }
    }

    // Predicted output. N atoms in a volume V give about N^2 * (4/3) pi c^3 / V
    // pairs in a full list, half that in a half list. V is |det| of the box
    // vesin searches: the periodic cell, times for each free axis the atoms'
    // extent plus the cutoff (twice the cutoff in mixed pbc, where vesin's box
    // is wider). That is a density estimate, not a bound: clustered atoms can
    // exceed it. Its job is to refuse requests whose output would be huge.
    constexpr double kFourThirdsPi = 4.18879020478639098;
    const double count = static_cast<double>(n);
    double predicted = count * count * kFourThirdsPi * cutoff * cutoff * cutoff /
                       std::abs(det);
    if (!full) {
        predicted *= 0.5;
    }
    if (!(predicted <= kMaxPredictedPairs)) {
        throw std::invalid_argument("neighbor_pairs: would give about " +
                                    format_number(predicted) + " pairs; at most " +
                                    format_number(kMaxPredictedPairs) + " are supported");
    }
}

/// The sort key of a pair after its i: (j, S). D and d are functions of
/// (i, j, S) alone, so they are computed once the order is known.
struct PairKey {
    std::int32_t j;
    std::array<std::int32_t, 3> S;

    friend bool operator<(const PairKey& a, const PairKey& b) {
        return std::tie(a.j, a.S[0], a.S[1], a.S[2]) < std::tie(b.j, b.S[0], b.S[1], b.S[2]);
    }
};

/// Final step for vesin's raw list: recompute D and d for each pair the way
/// ASE does, keep the pairs with d < cutoff (ASE's comparison), and sort by
/// (i, j, S) if requested. The sort buckets the pairs by i and sorts each
/// bucket by (j, S); as (i, j, S) fixes D and d, filtering after the sort
/// keeps the same pairs in the same order as filtering before it.
[[nodiscard]] NeighborPairs finalize_pairs(const double* positions, std::size_t n,
                                           const Mat3& cell, const std::array<bool, 3>& pbc,
                                           double cutoff, bool sorted,
                                           const VesinNeighborList& list) {
    const std::size_t m = list.length;
    NeighborPairs out;
    if (m == 0) {
        return out;
    }
    const auto key_of = [&](std::size_t k) {
        PairKey key{static_cast<std::int32_t>(list.pairs[k][1]), {0, 0, 0}};
        for (std::size_t a = 0; a < 3; ++a) {
            key.S[a] = pbc[a] ? static_cast<std::int32_t>(list.shifts[k][a]) : 0;
        }
        return key;
    };

    // S @ cell for every S in the range of the candidates.
    std::array<int, 3> lo{};
    std::array<int, 3> hi{};
    lo.fill(std::numeric_limits<int>::max());
    hi.fill(std::numeric_limits<int>::min());
    for (std::size_t k = 0; k < m; ++k) {
        const PairKey key = key_of(k);
        for (std::size_t a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], static_cast<int>(key.S[a]));
            hi[a] = std::max(hi[a], static_cast<int>(key.S[a]));
        }
    }
    ShiftTable shifts;
    shifts.reset(cell, lo, hi);

    out.i.resize(m);
    out.j.resize(m);
    out.S.resize(3 * m);
    out.d.resize(m);
    out.D.resize(3 * m);
    std::size_t kept = 0;
    const auto emit = [&](std::int32_t i, const PairKey& key) {
        const Image image = ase_image(positions, i, key.j, shifts(cell, key.S));
        if (!(image.d < cutoff)) {
            return;
        }
        out.i[kept] = i;
        out.j[kept] = key.j;
        for (std::size_t a = 0; a < 3; ++a) {
            out.S[3 * kept + a] = key.S[a];
            out.D[3 * kept + a] = image.D[a];
        }
        out.d[kept] = image.d;
        ++kept;
    };

    if (sorted) {
        // Counting sort by i, then each bucket by (j, S).
        std::vector<std::size_t> start(n + 1, 0);
        for (std::size_t k = 0; k < m; ++k) {
            ++start[static_cast<std::size_t>(list.pairs[k][0]) + 1];
        }
        std::partial_sum(start.begin(), start.end(), start.begin());
        const auto sort_and_emit = [&](const auto& encode, const auto& decode) {
            std::vector<decltype(encode(std::size_t{0}))> keys(m);
            std::vector<std::size_t> cursor(start.begin(), start.end() - 1);
            for (std::size_t k = 0; k < m; ++k) {
                keys[cursor[static_cast<std::size_t>(list.pairs[k][0])]++] = encode(k);
            }
            for (std::size_t i = 0; i < n; ++i) {
                const auto begin = keys.begin() + static_cast<std::ptrdiff_t>(start[i]);
                const auto end = keys.begin() + static_cast<std::ptrdiff_t>(start[i + 1]);
                std::sort(begin, end);
                for (auto it = begin; it != end; ++it) {
                    emit(static_cast<std::int32_t>(i), decode(*it));
                }
            }
        };

        // (j, S - lo) packed into one integer, field by field, has the order
        // of (j, S) and sorts several times faster; it fits unless the
        // shifts span a huge range.
        std::array<int, 3> width{};
        int total = std::bit_width(static_cast<std::uint64_t>(n));
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t span = static_cast<std::int64_t>(hi[a]) - lo[a];
            width[a] = std::bit_width(static_cast<std::uint64_t>(span));
            total += width[a];
        }
        if (total <= 64) {
            const auto encode = [&](std::size_t k) {
                const PairKey key = key_of(k);
                auto packed = static_cast<std::uint64_t>(key.j);
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::int64_t field = static_cast<std::int64_t>(key.S[a]) - lo[a];
                    packed = (packed << width[a]) | static_cast<std::uint64_t>(field);
                }
                return packed;
            };
            const auto decode = [&](std::uint64_t packed) {
                PairKey key{};
                for (std::size_t a = 3; a-- > 0;) {
                    const std::uint64_t field = packed & ((std::uint64_t{1} << width[a]) - 1);
                    key.S[a] = static_cast<std::int32_t>(static_cast<std::int64_t>(field) + lo[a]);
                    packed >>= width[a];
                }
                key.j = static_cast<std::int32_t>(packed);
                return key;
            };
            sort_and_emit(encode, decode);
        } else {
            sort_and_emit(key_of, [](const PairKey& key) { return key; });
        }
    } else {
        for (std::size_t k = 0; k < m; ++k) {
            emit(static_cast<std::int32_t>(list.pairs[k][0]), key_of(k));
        }
    }

    out.i.resize(kept);
    out.j.resize(kept);
    out.S.resize(3 * kept);
    out.d.resize(kept);
    out.D.resize(3 * kept);
    return out;
}

}  // namespace


NeighborPairs neighbor_pairs(const double* positions, std::size_t n, const Mat3& cell,
                             const std::array<bool, 3>& pbc, const NeighborOptions& options) {
    if (!std::isfinite(options.cutoff) || options.cutoff <= 0.0) {
        throw std::invalid_argument("neighbor_pairs: cutoff must be finite and positive");
    }
    check_periodic_cell(cell, pbc);

    NeighborPairs out;
    if (n == 0) {
        return out;
    }
    if (positions == nullptr) {
        throw std::invalid_argument("neighbor_pairs: positions is a null pointer");
    }
    check_far_input(positions, n, cell, pbc, options.cutoff, options.full);

    // Search geometry: the original, or a copy scaled so that the cutoff is
    // above vesin's minimum. Scaling every coordinate and the cell by the same
    // factor leaves the integer shifts unchanged.
    double max_abs = 0.0;
    for (std::size_t k = 0; k < 3 * n; ++k) {
        max_abs = std::max(max_abs, std::abs(positions[k]));
    }
    const double scale = options.cutoff < kScaleBelow ? kScaleBelow / options.cutoff : 1.0;
    const double search = search_cutoff(options.cutoff, max_abs) * scale;
    if (!std::isfinite(scale) || !std::isfinite(search) || search <= kMinCutoff) {
        throw std::invalid_argument("neighbor_pairs: cutoff is too small to search");
    }

    std::vector<double> scaled_positions;
    const double* search_positions = positions;
    Mat3 search_cell = cell;
    if (scale != 1.0) {
        scaled_positions.resize(3 * n);
        for (std::size_t k = 0; k < 3 * n; ++k) {
            scaled_positions[k] = positions[k] * scale;
        }
        search_positions = scaled_positions.data();
        search_cell = cell * scale;
    }

    const VesinBox search_box = vesin_box(search_positions, n, search_cell, pbc, search);
    double box_c[3][3];
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            box_c[r][c] = search_box.box(r, c);
        }
    }
    const bool periodic_c[3] = {search_box.periodic[0], search_box.periodic[1],
                                search_box.periodic[2]};

    VesinOptions vopts{};
    vopts.cutoff = search;
    vopts.full = options.full;
    vopts.sorted = false;  // finalize_pairs sorts by (i, j, S)
    vopts.algorithm = VesinAutoAlgorithm;
    vopts.skin = 0.0;
#if defined(__EMSCRIPTEN__)
    vopts.n_threads = 1;  // no pthreads in the default WASM build
#else
    vopts.n_threads = 0;  // vesin picks the thread count
#endif
    vopts.return_shifts = true;
    vopts.return_distances = false;
    vopts.return_vectors = false;

    const auto* points = reinterpret_cast<const double (*)[3]>(search_positions);
    VesinList result;
    const char* error = nullptr;
    const int status = vesin_neighbors(points, n, box_c, periodic_c, VesinDevice{VesinCPU, 0},
                                       vopts, &result.list, &error);
    if (status != EXIT_SUCCESS) {
        throw std::runtime_error(std::string("neighbor_pairs: vesin failed: ") +
                                 (error != nullptr ? error : "unknown error"));
    }
    return finalize_pairs(positions, n, cell, pbc, options.cutoff, options.sorted, result.list);
}

NeighborPairs neighbor_pairs(const Atoms& atoms, const NeighborOptions& options) {
    return neighbor_pairs(atoms.positions_data(), atoms.size(), atoms.cell().matrix(), atoms.pbc(),
                          options);
}

std::vector<std::int32_t> coordination_numbers(const NeighborPairs& pairs, std::size_t n) {
    // Counts the pairs whose first index is each atom. This is the coordination
    // for a full list; a half list stores each bond once, so use full=true.
    std::vector<std::int32_t> counts(n, 0);
    for (const std::int32_t i : pairs.i) {
        if (i < 0 || static_cast<std::size_t>(i) >= n) {
            throw std::out_of_range("coordination_numbers: pair index outside [0, n)");
        }
        ++counts[static_cast<std::size_t>(i)];
    }
    return counts;
}

}  // namespace fastatoms
