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
using neighbor_detail::format_number;
using neighbor_detail::kMaxFractional;
using neighbor_detail::kMaxPredictedPairs;
using neighbor_detail::predicted_pairs;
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

/// Unit directions of the free axes, one per free axis in increasing axis order.
/// vesin's box rows and the far-atom window both project onto these, so they
/// are computed in one place. Depends only on the cell and the periodic axes.
[[nodiscard]] std::array<Vec3, 3> free_directions(const Mat3& cell,
                                                  const std::vector<std::size_t>& periodic) {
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
    return replacement;
}

/// The same directions with the sign normalised: the largest-magnitude component
/// positive. The cross products above take their sign from the cell's handedness,
/// and the far-atom window breaks ties by the projection's sign, so windows use
/// this. vesin's box keeps the cell's own signs: its search order (for an
/// unsorted list) depends on them, and the extents and |fractional| are the same
/// either way.
[[nodiscard]] std::array<Vec3, 3> canonical_directions(std::array<Vec3, 3> dirs) {
    for (Vec3& v : dirs) {
        std::size_t big = 0;
        for (std::size_t k = 1; k < 3; ++k) {
            if (std::abs(v[k]) > std::abs(v[big])) {
                big = k;
            }
        }
        if (v[big] < 0.0) {
            v = v * -1.0;
        }
    }
    return dirs;
}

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

    const std::array<Vec3, 3> replacement = free_directions(cell, periodic);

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


/// Fractional coordinate limit on a free axis, in cells of its origin-based box
/// (see check_far_input). 2^28 keeps a shift, and the sum of three shifts in
/// vesin's cell arithmetic, within int32: 3 * 2^28 < 2^31.
constexpr double kMaxFreeFractional = 268435456.0;  // 2^28

/// Coordinate rounding: |x| * 2^-52 is the spacing of doubles at |x|, and a
/// distance between two coordinates is only resolved to about that. Input with
/// |x| * 2^-52 at or above this fraction of the cutoff is refused. At
/// |x| = 1e6 and a cutoff of 5 the ratio is 4.4e-11, far below 1e-3.
constexpr double kMaxRoundoffInCutoffs = 1e-3;


/// One atom that neighbor_pairs refuses per atom, and why.
struct FarReason {
    std::size_t atom;
    std::string text;
};

/// Start of the window of the given width that holds the most of `values`
/// (sorted in place, so the window bounds are the values themselves). Ties go
/// to the smallest start. A window [s, s + width] holds v when v >= s and
/// v - s <= width, the same expression as the extent check.
[[nodiscard]] double best_window_start(std::vector<double>& values, double width) {
    std::sort(values.begin(), values.end());
    const std::size_t m = values.size();
    std::size_t r = 0;  // one past the last value in the window starting at l
    std::size_t best_count = 0;
    double best_start = values.front();
    for (std::size_t l = 0; l < m; ++l) {
        if (r < l) {
            r = l;
        }
        while (r < m && values[r] - values[l] <= width) {
            ++r;
        }
        if (r - l > best_count) {  // strictly greater: ties keep the smaller start
            best_count = r - l;
            best_start = values[l];
        }
    }
    return best_start;
}

/// Every atom neighbor_pairs refuses per atom, with its reason, sorted by atom.
/// Whole-input problems (a non-finite or singular cell) throw instead.
///
/// The rules, in order:
///  1. Per atom, and independent of the other atoms: a non-finite coordinate,
///     a rounding error |x| * 2^-52 at or above 1e-3 of the cutoff, a projection
///     on a free axis that overflows.
///  2. A periodic fractional coordinate beyond 1e6 cells. It does not depend on
///     the free extents, so it is taken on the box with unit free rows.
///  Rules 1 and 2 come before the windows, so a window never counts an atom
///  that is refused anyway.
///  3. Free axes, in order 0, 1, 2: among the atoms still candidates, keep the
///     window of 1e6 cutoffs that holds the most of them (the two-pointer over
///     the sorted projections; ties take the smallest start). Atoms outside it
///     are refused. This is greedy, one axis at a time: with two or three free
///     axes the kept set is not the globally largest group. With one free axis
///     it is the largest group.
///  4. A free-axis fractional coordinate beyond 2^28 depends on the kept extent.
///     Atoms that fail it are refused for good, and rule 3 is run again on the
///     atoms left, so an atom that a refused one had pushed out of a window can
///     come back. Rounds repeat until no atom fails rule 4; each round refuses at
///     least one atom, so they end.
[[nodiscard]] std::vector<FarReason> find_far_atoms(const double* positions, std::size_t n,
                                                    const Mat3& cell,
                                                    const std::array<bool, 3>& pbc, double cutoff) {
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            if (!std::isfinite(cell(r, c))) {
                throw std::invalid_argument("neighbor_pairs: cell entries must be finite");
            }
        }
    }
    check_periodic_cell(cell, pbc);

    std::vector<FarReason> far;
    if (n == 0) {
        return far;
    }
    if (positions == nullptr) {
        throw std::invalid_argument("neighbor_pairs: positions is a null pointer");
    }

    std::vector<char> refused(n, 0);     // refused by rule 1 or 2
    std::vector<char> doomed(n, 0);      // refused by rule 4
    std::vector<std::string> reason(n);  // the reason of every refused atom
    const auto coords = [&](std::size_t i) { return positions + 3 * i; };
    const auto refuse = [&](std::size_t i, std::string text) {
        refused[i] = 1;
        reason[i] = std::move(text);
    };

    // Rule 1.
    const double roundoff_limit = kMaxRoundoffInCutoffs * cutoff;
    for (std::size_t i = 0; i < n; ++i) {
        const double* r = coords(i);
        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !std::isfinite(r[2])) {
            refuse(i, "has a non-finite coordinate");
            continue;
        }
        const double m = std::max({std::abs(r[0]), std::abs(r[1]), std::abs(r[2])});
        if (m * std::numeric_limits<double>::epsilon() >= roundoff_limit) {
            refuse(i, "has |x| = " + format_number(m) + ", too large for a cutoff of " +
                          format_number(cutoff) +
                          ": its rounding error |x| * 2^-52 must stay below 1e-3 * cutoff");
        }
    }

    std::vector<std::size_t> periodic;
    std::vector<std::size_t> free_axes;
    for (std::size_t k = 0; k < 3; ++k) {
        (pbc[k] ? periodic : free_axes).push_back(k);
    }
    // The window directions: canonical in sign, so the tie rule does not depend
    // on the cell's handedness. Unit-length, orthogonal to the periodic rows.
    const std::array<Vec3, 3> dirs = canonical_directions(free_directions(cell, periodic));
    for (std::size_t f = 0; f < free_axes.size(); ++f) {
        for (std::size_t i = 0; i < n; ++i) {
            if (refused[i]) {
                continue;
            }
            const double* r = coords(i);
            if (!std::isfinite(dot(dirs[f], Vec3{r[0], r[1], r[2]}))) {
                refuse(i, "has a projection on free axis " + std::to_string(free_axes[f]) +
                              " that overflows");
            }
        }
    }

    // Rule 2: periodic fractional coordinates, on the box with unit free rows.
    if (!periodic.empty()) {
        Mat3 unit_box = cell;
        for (std::size_t f = 0; f < free_axes.size(); ++f) {
            unit_box.set_row(free_axes[f], dirs[f]);
        }
        const double det = unit_box.determinant();
        if (det == 0.0 || !std::isfinite(det)) {
            throw std::invalid_argument("neighbor_pairs: the cell is singular");
        }
        const Mat3 inv = unit_box.inverse();
        for (std::size_t i = 0; i < n; ++i) {
            if (refused[i]) {
                continue;
            }
            const double* r = coords(i);
            for (const std::size_t k : periodic) {
                const double f = r[0] * inv(0, k) + r[1] * inv(1, k) + r[2] * inv(2, k);
                if (!(std::abs(f) <= kMaxFractional)) {
                    refuse(i, "lies more than " + format_number(kMaxFractional) +
                                  " cells from the origin along periodic axis " +
                                  std::to_string(k));
                    break;
                }
            }
        }
    }

    // Rules 3 and 4, in rounds.
    const double window = kMaxExtentInCutoffs * cutoff;
    std::vector<char> kept(n, 0);
    for (;;) {
        for (std::size_t i = 0; i < n; ++i) {
            kept[i] = !refused[i] && !doomed[i];
        }

        // Rule 3: the best window on each free axis, in order.
        for (std::size_t f = 0; f < free_axes.size(); ++f) {
            const std::size_t k = free_axes[f];
            std::vector<std::size_t> idx;
            std::vector<double> proj;
            for (std::size_t i = 0; i < n; ++i) {
                if (kept[i]) {
                    const double* r = coords(i);
                    idx.push_back(i);
                    proj.push_back(dot(dirs[f], Vec3{r[0], r[1], r[2]}));
                }
            }
            if (proj.empty()) {
                continue;
            }
            const auto [lo, hi] = std::minmax_element(proj.begin(), proj.end());
            if (*hi - *lo <= window) {
                continue;  // every candidate is within the window already
            }
            std::vector<double> sorted = proj;
            const double start = best_window_start(sorted, window);
            for (std::size_t j = 0; j < idx.size(); ++j) {
                if (!(proj[j] >= start && proj[j] - start <= window)) {
                    kept[idx[j]] = 0;
                    reason[idx[j]] = "lies outside a window of " +
                                     format_number(kMaxExtentInCutoffs) + " cutoffs (" +
                                     format_number(window) + ") along free axis " +
                                     std::to_string(k) + "; far_atoms() lists the atoms to drop";
                }
            }
        }

        std::vector<std::size_t> kept_list;
        for (std::size_t i = 0; i < n; ++i) {
            if (kept[i]) {
                kept_list.push_back(i);
            }
        }
        if (kept_list.empty()) {
            break;
        }

        // Rule 4: the free-axis fractional coordinates, on the box of the kept atoms.
        std::vector<double> compact(3 * kept_list.size());
        for (std::size_t j = 0; j < kept_list.size(); ++j) {
            const double* r = coords(kept_list[j]);
            std::copy(r, r + 3, compact.begin() + 3 * static_cast<std::ptrdiff_t>(j));
        }
        const VesinBox box = vesin_box(compact.data(), kept_list.size(), cell, pbc, cutoff);
        if (box.box.determinant() == 0.0) {
            throw std::invalid_argument("neighbor_pairs: the cell is singular");
        }
        const Mat3 inv = box.box.inverse();
        bool newly_doomed = false;
        for (const std::size_t i : kept_list) {
            const double* r = coords(i);
            for (const std::size_t k : free_axes) {
                const double f = r[0] * inv(0, k) + r[1] * inv(1, k) + r[2] * inv(2, k);
                if (!(std::abs(f) <= kMaxFreeFractional)) {
                    doomed[i] = 1;
                    reason[i] = "lies more than " + format_number(kMaxFreeFractional) +
                                " cells from the origin along free axis " + std::to_string(k);
                    newly_doomed = true;
                    break;
                }
            }
        }
        if (!newly_doomed) {
            break;
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (!kept[i]) {
            far.push_back({i, reason[i]});
        }
    }
    return far;
}

/// Rejects input that vesin cannot search with bounded memory and defined
/// integer arithmetic: the first far atom (see find_far_atoms), then the
/// whole-input limits (cutoff height, predicted output). Valid input is not
/// changed. Runs before any allocation that depends on the input's magnitude.
void check_far_input(const double* positions, std::size_t n, const Mat3& cell,
                     const std::array<bool, 3>& pbc, double cutoff, bool full) {
    const std::vector<FarReason> far = find_far_atoms(positions, n, cell, pbc, cutoff);
    if (!far.empty()) {
        throw std::invalid_argument("neighbor_pairs: atom " + std::to_string(far.front().atom) +
                                    " " + far.front().text);
    }
    if (n == 0) {
        return;
    }

    // Whole-input limits, on the box of all atoms (they are all valid now).
    const VesinBox box = vesin_box(positions, n, cell, pbc, cutoff);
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

    const double predicted = predicted_pairs(n, cutoff, std::abs(box.box.determinant()), full);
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


std::vector<std::size_t> far_atoms(const double* positions, std::size_t n, const Mat3& cell,
                                   const std::array<bool, 3>& pbc, double cutoff) {
    if (!std::isfinite(cutoff) || cutoff <= 0.0) {
        throw std::invalid_argument("neighbor_pairs: cutoff must be finite and positive");
    }
    check_periodic_cell(cell, pbc);
    std::vector<std::size_t> out;
    if (n == 0) {
        return out;
    }
    if (positions == nullptr) {
        throw std::invalid_argument("neighbor_pairs: positions is a null pointer");
    }
    for (const FarReason& f : find_far_atoms(positions, n, cell, pbc, cutoff)) {
        out.push_back(f.atom);
    }
    return out;
}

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
