// SPDX-License-Identifier: MIT
#include "fastatoms/core/neighbor_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/neighbor_internal.hpp"

namespace fastatoms {
namespace {

using neighbor_detail::ase_image;
using neighbor_detail::check_periodic_cell;
using neighbor_detail::ShiftTable;
using neighbor_detail::format_number;
using neighbor_detail::fractional_violation;
using neighbor_detail::kMaxPredictedPairs;
using neighbor_detail::predicted_pairs;
using Pbc = std::array<bool, 3>;
using Ints3 = std::array<int, 3>;
using Doubles3 = std::array<double, 3>;
using Shift = std::array<std::int32_t, 3>;

/// Relative slack on the search cutoff, so that a pair at d just below the
/// cutoff is never lost to rounding in the bin geometry.
constexpr double kSearchRelTol = 1e-10;

/// Largest per-kind bin table (entries). It has one run per (kind, bin), and
/// size_t is 32 bits in wasm, so the size is checked in 64 bits against this.
constexpr std::uint64_t kMaxBinTable = std::uint64_t{1} << 28;

/// kMaxFractional (neighbor_internal.hpp) bounds every int conversion of a wrap
/// count or a bin index.

/// Largest cutoff, in cell widths, the cell list searches. The search visits
/// (2 reach + 1)^3 bins per atom, so a larger ratio is refused.
constexpr double kMaxReach = 8.0;

/// A kind pair in slot form: a <= b are indices into the sorted listed kinds.
struct SlotPair {
    int a;
    int b;
    double cutoff;
};

/// What does not change between frames: the kinds, the pair list and the skin.
struct Plan {
    std::size_t n_atoms{0};
    Pbc pbc{};
    std::vector<int> slot_of_atom;                ///< -1 when the kind is not listed
    std::vector<int> used_atoms;                  ///< atoms whose kind is listed
    std::vector<std::vector<int>> atoms_of_slot;  ///< ascending atom indices
    std::vector<SlotPair> pairs;
    double cutoff_max{0.0};
    double skin{0.0};
    /// The skin a reused list can rely on: min over pairs of (cutoff + skin) -
    /// cutoff as stored, which rounding can make smaller than `skin`.
    double skin_usable{0.0};
};

/// A pair kept by a full search for the frames that reuse it. `S` is the image
/// shift relative to the raw positions of the build frame.
struct Candidate {
    std::int32_t i;
    std::int32_t j;
    std::int32_t pair;  ///< index into Plan::pairs
    Shift S;
};

/// The build frame of a list, and what later frames compare against.
struct Reference {
    bool valid{false};
    Mat3 box{};                       ///< box of the build frame
    std::vector<Doubles3> raw;        ///< raw fractional coordinates, per atom
    std::vector<Candidate> candidates;
};

/// Per-frame geometry, and the cell list when the frame is searched.
struct Geometry {
    std::size_t frame{0};              ///< index of the frame, for error messages
    Mat3 box{};                        ///< basis for fractional coordinates
    std::array<double, 3> width{};     ///< interplanar spacing of the box per axis
    std::vector<Doubles3> raw;         ///< fractional, unwrapped (per atom)
    std::vector<Doubles3> frac;        ///< fractional, wrapped on periodic axes
    std::vector<Ints3> wrap;           ///< floor of raw on periodic axes
    std::vector<Ints3> drift;          ///< periodic wraps since the build frame
    std::vector<Ints3> bin;
    std::array<int, 3> nb{};           ///< bins per axis
    std::array<int, 3> reach{};        ///< bins searched on each side
    std::vector<std::size_t> start;    ///< CSR over (slot, bin)
    std::vector<int> cell_atoms;
    ShiftTable shifts;                 ///< S @ cell for the shifts the frame can take
};

/// The periodic rows are the cell's own; each free axis gets a unit vector
/// orthogonal to the periodic ones (the same rule as the vesin box). Free
/// axes never take a shift, so only the basis matters there.
[[nodiscard]] Mat3 search_box(const Mat3& cell, const Pbc& pbc) {
    std::vector<std::size_t> periodic;
    std::vector<std::size_t> free_axes;
    for (std::size_t k = 0; k < 3; ++k) {
        (pbc[k] ? periodic : free_axes).push_back(k);
    }
    if (free_axes.empty()) {
        return cell;
    }

    std::vector<Vec3> unit;
    if (periodic.empty()) {
        unit = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    } else if (periodic.size() == 1) {
        const Vec3 a = cell.row(periodic[0]).normalized();
        std::size_t e = 0;
        for (std::size_t k = 1; k < 3; ++k) {
            if (std::abs(a[k]) < std::abs(a[e])) {
                e = k;
            }
        }
        Vec3 axis{};
        axis[e] = 1.0;
        const Vec3 u = cross(a, axis).normalized();
        unit = {u, cross(a, u)};
    } else {
        unit = {cross(cell.row(periodic[0]), cell.row(periodic[1])).normalized()};
    }

    std::array<Vec3, 3> rows{cell.row(0), cell.row(1), cell.row(2)};
    for (std::size_t f = 0; f < free_axes.size(); ++f) {
        rows[free_axes[f]] = unit[f];
    }
    return Mat3::from_rows(rows[0], rows[1], rows[2]);
}

[[nodiscard]] Mat3 multiply(const Mat3& a, const Mat3& b) {
    Mat3 c{};
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t k = 0; k < 3; ++k) {
            for (std::size_t col = 0; col < 3; ++col) {
                c(r, col) += a(r, k) * b(k, col);
            }
        }
    }
    return c;
}

/// Splits the unwrapped bin u into a bin q in [0, nb) and a shift s with
/// u = q + s * nb: an atom in bin q, seen with shift s, lies in bin u.
void split_bin(int u, int nb, int& q, int& s) {
    s = u >= 0 ? u / nb : -((-u + nb - 1) / nb);
    q = u - s * nb;
}

/// True when the first non-zero component of S is positive.
[[nodiscard]] bool lex_positive(const Shift& s) {
    for (std::int32_t c : s) {
        if (c != 0) {
            return c > 0;
        }
    }
    return false;
}

/// Error for a frame, in the type neighbor_pairs uses for bad input.
[[noreturn]] void frame_error(std::size_t frame, const std::string& what) {
    throw std::invalid_argument("neighbor_pairs_batch: frame " + std::to_string(frame) + ": " + what);
}

/// The inverse of a frame's search box, and the widths between its faces; a
/// width that is not finite and positive refuses the frame. Shared with
/// far_atoms_batch so that both see the same box.
[[nodiscard]] Mat3 frame_inverse_of(const Mat3& box, std::size_t frame, Doubles3& width) {
    const Mat3 inv = Cell(box).inverse_matrix();
    for (std::size_t k = 0; k < 3; ++k) {
        const double c0 = inv(0, k), c1 = inv(1, k), c2 = inv(2, k);
        width[k] = 1.0 / std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
        if (!std::isfinite(width[k]) || !(width[k] > 0.0)) {
            frame_error(frame, "the cell is too small or too large to search");
        }
    }
    return inv;
}

/// Fractional coordinates of every used atom in the frame's box.
void set_frame(const Plan& plan, const Mat3& cell, const double* x, Geometry& g) {
    check_periodic_cell(cell, plan.pbc);
    g.box = search_box(cell, plan.pbc);
    const Mat3 inv = frame_inverse_of(g.box, g.frame, g.width);
    g.raw.resize(plan.n_atoms);
    g.frac.resize(plan.n_atoms);
    g.wrap.resize(plan.n_atoms);
    for (const int i : plan.used_atoms) {
        const double* r = x + 3 * static_cast<std::size_t>(i);
        if (fractional_violation(inv, r) >= 0) {
            frame_error(g.frame, "an atom lies more than 1e6 cells from the origin");
        }
        for (std::size_t k = 0; k < 3; ++k) {
            const double f = r[0] * inv(0, k) + r[1] * inv(1, k) + r[2] * inv(2, k);
            g.raw[i][k] = f;
            g.frac[i][k] = f;
            g.wrap[i][k] = 0;
            if (plan.pbc[k]) {
                const double n = std::floor(f);
                g.wrap[i][k] = static_cast<int>(n);
                g.frac[i][k] = f - n;
            }
        }
    }
}

/// Refuses a frame whose predicted output is over kMaxPredictedPairs, before any
/// search. Only listed atoms count, at the largest kind-pair cutoff plus the
/// skin. The volume is |det| of the frame's search box, with each free row
/// scaled to the listed atoms' extent plus that cutoff (as neighbor_pairs
/// does with vesin's box). Half the full-list estimate: the batch emits each
/// pair once. Per frame only: the total over frames scales with their number.
void check_frame_output(const Plan& plan, const double* x, const Geometry& g) {
    const double cutoff = plan.cutoff_max + plan.skin;
    std::array<Vec3, 3> rows{g.box.row(0), g.box.row(1), g.box.row(2)};
    for (std::size_t k = 0; k < 3; ++k) {
        if (plan.pbc[k]) {
            continue;
        }
        // A free row of search_box is a unit vector along which the listed
        // atoms are projected.
        const Vec3 unit = rows[k];
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        for (const int i : plan.used_atoms) {
            const double* r = x + 3 * static_cast<std::size_t>(i);
            const double p = dot(unit, Vec3{r[0], r[1], r[2]});
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
        rows[k] = unit * (hi - lo + cutoff);
    }
    const double volume = std::abs(Mat3::from_rows(rows[0], rows[1], rows[2]).determinant());
    const double predicted = predicted_pairs(plan.used_atoms.size(), cutoff, volume, false);
    if (!(predicted <= kMaxPredictedPairs)) {
        frame_error(g.frame, "would give about " + format_number(predicted) + " pairs; at most " +
                                 format_number(kMaxPredictedPairs) + " are supported");
    }
}

/// Linear index of a bin.
[[nodiscard]] std::size_t bin_index(const Geometry& g, const Ints3& b) {
    return (static_cast<std::size_t>(b[0]) * g.nb[1] + b[1]) * g.nb[2] + b[2];
}

/// The cell list of the frame, for pairs up to the largest cutoff plus the
/// skin. A bin is at least the search cutoff wide across the box, so a partner
/// lies in the bin next to the atom's own, or `reach` bins away when the cell
/// is smaller than the cutoff.
void build_cells(const Plan& plan, const Mat3& cell, Geometry& g) {
    const double c_search = (plan.cutoff_max + plan.skin) * (1.0 + kSearchRelTol);
    // About 4 bins per atom, but with many kinds fewer: the table has a run
    // per (kind, bin), so its size stays near 16 entries per atom. Larger bins
    // only cost speed, never pairs.
    const double used = static_cast<double>(plan.used_atoms.size());
    const double slots = static_cast<double>(std::max<std::size_t>(1, plan.atoms_of_slot.size()));
    const double target_bins = std::max(1.0, std::min(4.0 * used, 16.0 * used / slots));

    Doubles3 fmin{}, fmax{};
    fmin.fill(std::numeric_limits<double>::infinity());
    fmax.fill(-std::numeric_limits<double>::infinity());
    Ints3 nlo{}, nhi{};
    nlo.fill(std::numeric_limits<int>::max());
    nhi.fill(std::numeric_limits<int>::min());
    for (const int i : plan.used_atoms) {
        for (std::size_t k = 0; k < 3; ++k) {
            fmin[k] = std::min(fmin[k], g.frac[i][k]);
            fmax[k] = std::max(fmax[k], g.frac[i][k]);
            nlo[k] = std::min(nlo[k], g.wrap[i][k]);
            nhi[k] = std::max(nhi[k], g.wrap[i][k]);
        }
    }

    // The budget is on the product of the three bin counts, not on each axis,
    // so an elongated cell gets its bins along its long axis. An axis's natural
    // count is extent / c_search. When the product of those is over the budget,
    // every count is scaled by one factor s (an axis that would fall below one
    // bin stays at one), and s is the largest that keeps the product within it.
    Doubles3 natural{};
    for (std::size_t k = 0; k < 3; ++k) {
        const double span = plan.pbc[k] ? 1.0 : fmax[k] - fmin[k];
        const double extent = span * g.width[k];
        natural[k] = std::clamp(std::min(std::floor(extent / c_search), 1e9), 1.0, 1e9);
    }
    const auto counts_at = [&natural](double s) {
        Ints3 nb{};
        for (std::size_t k = 0; k < 3; ++k) {
            nb[k] = static_cast<int>(std::max(1.0, std::floor(natural[k] * s)));
        }
        return nb;
    };
    const auto bins_at = [&counts_at](double s) {
        const Ints3 nb = counts_at(s);
        return static_cast<double>(nb[0]) * nb[1] * nb[2];
    };
    double scale = 1.0;
    if (bins_at(1.0) > target_bins) {
        double lo = 0.0;  // one bin in all: within the budget, since target_bins >= 1
        double hi = 1.0;
        for (int iter = 0; iter < 64; ++iter) {
            const double mid = 0.5 * (lo + hi);
            (bins_at(mid) <= target_bins ? lo : hi) = mid;
        }
        scale = lo;
    }
    const Ints3 counts = counts_at(scale);

    std::array<double, 3> h{};
    for (std::size_t k = 0; k < 3; ++k) {
        const double span = plan.pbc[k] ? 1.0 : fmax[k] - fmin[k];
        const int nbk = counts[k];
        g.nb[k] = nbk;
        h[k] = plan.pbc[k] ? 1.0 / nbk : (nbk > 1 ? span / nbk : 0.0);
        if (!plan.pbc[k] && nbk == 1) {
            g.reach[k] = 0;  // one bin holds every atom along this axis
        } else {
            const double reach = std::ceil(c_search / (g.width[k] * h[k]));
            if (!(reach <= kMaxReach)) {
                frame_error(g.frame, "a cutoff more than 8 cell widths long is not supported (repeat the cell)");
            }
            g.reach[k] = std::max(1, static_cast<int>(reach));
        }
    }

    g.bin.resize(plan.n_atoms);
    for (const int i : plan.used_atoms) {
        for (std::size_t k = 0; k < 3; ++k) {
            const double u = plan.pbc[k] ? g.frac[i][k] : g.frac[i][k] - fmin[k];
            const int b = g.nb[k] == 1 ? 0 : static_cast<int>(std::floor(u / h[k]));
            g.bin[i][k] = std::clamp(b, 0, g.nb[k] - 1);
        }
    }

    // Counting sort of the used atoms by (slot, bin).
    const std::size_t nbins = static_cast<std::size_t>(g.nb[0]) * g.nb[1] * g.nb[2];
    const std::size_t n_slots = plan.atoms_of_slot.size();
    if (static_cast<std::uint64_t>(n_slots) * nbins + 1 > kMaxBinTable) {
        frame_error(g.frame, "too many listed kinds for the bin table; list fewer kinds");
    }
    g.start.assign(n_slots * nbins + 1, 0);
    for (const int i : plan.used_atoms) {
        ++g.start[static_cast<std::size_t>(plan.slot_of_atom[i]) * nbins + bin_index(g, g.bin[i]) + 1];
    }
    for (std::size_t k = 1; k < g.start.size(); ++k) {
        g.start[k] += g.start[k - 1];
    }
    std::vector<std::size_t> cursor(g.start.begin(), g.start.end() - 1);
    g.cell_atoms.resize(plan.used_atoms.size());
    for (const int i : plan.used_atoms) {
        const std::size_t key =
            static_cast<std::size_t>(plan.slot_of_atom[i]) * nbins + bin_index(g, g.bin[i]);
        g.cell_atoms[cursor[key]++] = i;
    }

    // Every shift a pair can take is S' + n_i - n_j, with S' within reach + 1
    // of zero on a periodic axis and n_i - n_j within the spread of the wraps.
    Ints3 lo{}, hi{};
    for (std::size_t k = 0; k < 3; ++k) {
        const int margin = plan.pbc[k] ? g.reach[k] + 1 : 0;
        const int spread = plan.pbc[k] ? nhi[k] - nlo[k] : 0;
        lo[k] = -(margin + spread);
        hi[k] = margin + spread;
    }
    g.shifts.reset(cell, lo, hi);
}

/// Searches the cell list for the pairs of the listed kind pairs. A pair with
/// d < cutoff is emitted; with `store` set, every pair with d < cutoff + skin
/// is kept too, for the frames that reuse this search.
void cell_search(const Plan& plan, const Mat3& cell, const double* x, const Geometry& g,
                 std::vector<Candidate>* store, NeighborBatch& out) {
    const std::size_t nbins = static_cast<std::size_t>(g.nb[0]) * g.nb[1] * g.nb[2];
    for (std::size_t p = 0; p < plan.pairs.size(); ++p) {
        const SlotPair& pair = plan.pairs[p];
        const double keep_below = pair.cutoff + plan.skin;
        for (const int i : plan.atoms_of_slot[pair.a]) {
            const Ints3& bi = g.bin[i];
            const Ints3& ni = g.wrap[i];
            for (int ox = -g.reach[0]; ox <= g.reach[0]; ++ox) {
                int qx = 0, sx = 0;
                if (plan.pbc[0]) {
                    split_bin(bi[0] + ox, g.nb[0], qx, sx);
                } else {
                    qx = bi[0] + ox;
                    if (qx < 0 || qx >= g.nb[0]) continue;
                }
                for (int oy = -g.reach[1]; oy <= g.reach[1]; ++oy) {
                    int qy = 0, sy = 0;
                    if (plan.pbc[1]) {
                        split_bin(bi[1] + oy, g.nb[1], qy, sy);
                    } else {
                        qy = bi[1] + oy;
                        if (qy < 0 || qy >= g.nb[1]) continue;
                    }
                    for (int oz = -g.reach[2]; oz <= g.reach[2]; ++oz) {
                        int qz = 0, sz = 0;
                        if (plan.pbc[2]) {
                            split_bin(bi[2] + oz, g.nb[2], qz, sz);
                        } else {
                            qz = bi[2] + oz;
                            if (qz < 0 || qz >= g.nb[2]) continue;
                        }
                        const std::size_t key =
                            static_cast<std::size_t>(pair.b) * nbins + bin_index(g, {qx, qy, qz});
                        for (std::size_t c = g.start[key]; c < g.start[key + 1]; ++c) {
                            const int j = g.cell_atoms[c];
                            if (pair.a == pair.b && j < i) {
                                continue;
                            }
                            // (i, j, S) with S = S' + n_i - n_j, S' the shift of the wrapped j.
                            const Ints3& nj = g.wrap[j];
                            const Shift S{static_cast<std::int32_t>(sx + ni[0] - nj[0]),
                                          static_cast<std::int32_t>(sy + ni[1] - nj[1]),
                                          static_cast<std::int32_t>(sz + ni[2] - nj[2])};
                            if (pair.a == pair.b && j == i && !lex_positive(S)) {
                                continue;
                            }
                            const auto shift = g.shifts(cell, S);
                            const auto image = ase_image(x, i, j, shift);
                            if (store != nullptr && image.d < keep_below) {
                                store->push_back({i, j, static_cast<std::int32_t>(p), S});
                            }
                            if (image.d < pair.cutoff) {
                                out.i.push_back(i);
                                out.j.push_back(j);
                                out.S.insert(out.S.end(), S.begin(), S.end());
                                out.d.push_back(image.d);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// True when the candidates of the build frame can no longer be trusted for
/// this frame. Sets `drift` to the periodic wraps of each atom since the build
/// (raw coordinates, in the frame's box), which the reuse step needs.
///
/// Let D_b be a pair vector of the build frame and G = B_b^-1 B_f. In this
/// frame the same image is D_b G + (u_j - u_i), where u_a is the fractional
/// displacement of atom a since the build, taken modulo the lattice and
/// expressed in the frame's box. A pair left out of the list has |D_b| >=
/// cutoff + skin, so it stays at least cutoff away while
/// 2 max|u| + ||G - I|| (cutoff_max + skin) <= skin.
[[nodiscard]] bool must_rebuild(const Plan& plan, const Reference& ref, Geometry& g) {
    const Mat3 G = multiply(Cell(ref.box).inverse_matrix(), g.box);
    double strain2 = 0.0;
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const double diff = G(r, c) - (r == c ? 1.0 : 0.0);
            strain2 += diff * diff;
        }
    }
    const double strain = std::sqrt(strain2);

    g.drift.resize(plan.n_atoms);
    double max_u = 0.0;
    double scale = 1.0;  ///< largest |fractional coordinate| + 1, either frame
    for (const int i : plan.used_atoms) {
        Ints3 K{};
        Doubles3 df{};
        for (std::size_t k = 0; k < 3; ++k) {
            const double d = g.raw[i][k] - ref.raw[i][k];
            if (plan.pbc[k]) {
                K[k] = static_cast<int>(std::round(d));
                df[k] = d - K[k];
            } else {
                df[k] = d;
            }
        }
        g.drift[i] = K;
        const Vec3 u = df[0] * g.box.row(0) + df[1] * g.box.row(1) + df[2] * g.box.row(2);
        max_u = std::max(max_u, u.norm());
        for (std::size_t k = 0; k < 3; ++k) {
            scale = std::max(scale, std::abs(g.raw[i][k]) + std::abs(ref.raw[i][k]) + 1.0);
        }
    }
    // Distances carry rounding errors of a few ulps of the coordinates and of
    // the image shifts, so the skin the bound may use is reduced by a margin.
    const double extent = scale * (g.box.row(0).norm() + g.box.row(1).norm() + g.box.row(2).norm() +
                                   ref.box.row(0).norm() + ref.box.row(1).norm() + ref.box.row(2).norm()) +
                          plan.cutoff_max + plan.skin;
    const double margin = 64.0 * std::numeric_limits<double>::epsilon() * extent;
    return 2.0 * max_u + strain * (plan.cutoff_max + plan.skin) > plan.skin_usable - margin;
}

/// Re-measures the candidates of the build frame in this frame. The image of
/// (i, j, S_b) here is (i, j, S_b - K_j + K_i), with K the drift of each atom.
void measure(const Plan& plan, const Mat3& cell, const double* x, Geometry& g,
             const std::vector<Candidate>& candidates, NeighborBatch& out) {
    if (candidates.empty()) {
        return;
    }
    const auto frame_shift = [&](const Candidate& c) {
        const Ints3& Ki = g.drift[c.i];
        const Ints3& Kj = g.drift[c.j];
        Shift S{};
        for (std::size_t k = 0; k < 3; ++k) {
            S[k] = c.S[k] - Kj[k] + Ki[k];
        }
        return S;
    };

    Ints3 lo{}, hi{};
    lo.fill(std::numeric_limits<int>::max());
    hi.fill(std::numeric_limits<int>::min());
    for (const Candidate& c : candidates) {
        const Shift S = frame_shift(c);
        for (std::size_t k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], static_cast<int>(S[k]));
            hi[k] = std::max(hi[k], static_cast<int>(S[k]));
        }
    }
    g.shifts.reset(cell, lo, hi);

    for (const Candidate& c : candidates) {
        const Shift S = frame_shift(c);
        const auto shift = g.shifts(cell, S);
        const auto image = ase_image(x, c.i, c.j, shift);
        if (image.d < plan.pairs[static_cast<std::size_t>(c.pair)].cutoff) {
            out.i.push_back(c.i);
            out.j.push_back(c.j);
            out.S.insert(out.S.end(), S.begin(), S.end());
            out.d.push_back(image.d);
        }
    }
}

/// Kinds and kind pairs validated as neighbor_pairs_batch does, with repeated
/// kind pairs (either order) merged to the larger cutoff. Keys are (min, max).
[[nodiscard]] std::map<std::pair<std::int32_t, std::int32_t>, double> merge_kind_pairs(
    const std::vector<std::int32_t>& kinds, const std::vector<KindPair>& pairs) {
    for (const std::int32_t k : kinds) {
        if (k < 0) {
            throw std::invalid_argument("neighbor_pairs_batch: kinds must be non-negative");
        }
    }
    std::map<std::pair<std::int32_t, std::int32_t>, double> merged;
    for (const KindPair& p : pairs) {
        if (p.a < 0 || p.b < 0) {
            throw std::invalid_argument("neighbor_pairs_batch: kinds must be non-negative");
        }
        if (!std::isfinite(p.cutoff) || p.cutoff <= 0.0) {
            throw std::invalid_argument("neighbor_pairs_batch: cutoff must be finite and positive");
        }
        auto key = std::make_pair(std::min(p.a, p.b), std::max(p.a, p.b));
        auto [it, inserted] = merged.emplace(key, p.cutoff);
        if (!inserted) {
            it->second = std::max(it->second, p.cutoff);
        }
    }
    return merged;
}

}  // namespace

NeighborBatch neighbor_pairs_batch(const std::vector<std::int32_t>& kinds, const Pbc& pbc,
                                   const std::vector<KindPair>& pairs, const double* positions,
                                   const double* cells, std::size_t n_frames, double skin) {
    if (!std::isfinite(skin) || skin < 0.0) {
        throw std::invalid_argument("neighbor_pairs_batch: skin must be finite and not negative");
    }
    const auto merged = merge_kind_pairs(kinds, pairs);

    // Slots: the listed kinds in ascending order.
    std::vector<std::int32_t> listed;
    for (const auto& [key, cutoff] : merged) {
        listed.push_back(key.first);
        listed.push_back(key.second);
    }
    std::sort(listed.begin(), listed.end());
    listed.erase(std::unique(listed.begin(), listed.end()), listed.end());
    const auto slot_of = [&](std::int32_t kind) {
        return static_cast<int>(std::lower_bound(listed.begin(), listed.end(), kind) - listed.begin());
    };

    Plan plan;
    plan.n_atoms = kinds.size();
    plan.pbc = pbc;
    plan.skin = skin;
    plan.atoms_of_slot.resize(listed.size());
    plan.slot_of_atom.assign(kinds.size(), -1);
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        const auto it = std::lower_bound(listed.begin(), listed.end(), kinds[i]);
        if (it != listed.end() && *it == kinds[i]) {
            const int slot = slot_of(kinds[i]);
            plan.slot_of_atom[i] = slot;
            plan.atoms_of_slot[slot].push_back(static_cast<int>(i));
            plan.used_atoms.push_back(static_cast<int>(i));
        }
    }
    for (const auto& [key, cutoff] : merged) {
        plan.pairs.push_back({slot_of(key.first), slot_of(key.second), cutoff});
        plan.cutoff_max = std::max(plan.cutoff_max, cutoff);
    }
    plan.skin_usable = skin;
    for (const SlotPair& pair : plan.pairs) {
        plan.skin_usable = std::min(plan.skin_usable, (pair.cutoff + skin) - pair.cutoff);
    }

    NeighborBatch out;
    out.offsets.reserve(n_frames + 1);
    out.offsets.push_back(0);
    const std::size_t n = kinds.size();
    for (std::size_t f = 0; f < n_frames; ++f) {
        for (std::size_t k = 0; k < 9; ++k) {
            if (!std::isfinite(cells[9 * f + k])) {
                frame_error(f, "the cell must be finite");
            }
        }
        for (std::size_t k = 0; k < 3 * n; ++k) {
            if (!std::isfinite(positions[3 * n * f + k])) {
                frame_error(f, "the positions must be finite");
            }
        }
    }

    Geometry g;
    Reference ref;
    for (std::size_t f = 0; f < n_frames; ++f) {
        const double* x = positions + 3 * n * f;
        Mat3 cell{};
        for (std::size_t k = 0; k < 9; ++k) {
            cell.m[k] = cells[9 * f + k];
        }
        g.frame = f;
        if (!plan.pairs.empty() && !plan.used_atoms.empty()) {
            set_frame(plan, cell, x, g);
            check_frame_output(plan, x, g);
            if (plan.skin == 0.0 || !ref.valid || must_rebuild(plan, ref, g)) {
                build_cells(plan, cell, g);
                if (plan.skin > 0.0) {
                    ref.valid = true;
                    ref.box = g.box;
                    ref.raw = g.raw;
                    ref.candidates.clear();
                    cell_search(plan, cell, x, g, &ref.candidates, out);
                } else {
                    cell_search(plan, cell, x, g, nullptr, out);
                }
                ++out.rebuilds;
            } else {
                measure(plan, cell, x, g, ref.candidates, out);
            }
        }
        out.offsets.push_back(out.size());
    }
    return out;
}

FarAtomsBatch far_atoms_batch(const std::vector<std::int32_t>& kinds, const Pbc& pbc,
                              const std::vector<KindPair>& pairs, const double* positions,
                              const double* cells, std::size_t n_frames) {
    // The same checks, in the same order, as neighbor_pairs_batch, and the same
    // per-atom rules: a non-finite coordinate (any atom), and a fractional
    // coordinate beyond kMaxFractional (listed-kind atoms only, in frames that
    // have pairs and listed atoms, as set_frame checks them).
    const auto merged = merge_kind_pairs(kinds, pairs);
    std::vector<std::int32_t> listed;
    for (const auto& [key, cutoff] : merged) {
        listed.push_back(key.first);
        listed.push_back(key.second);
    }
    std::sort(listed.begin(), listed.end());
    listed.erase(std::unique(listed.begin(), listed.end()), listed.end());
    const std::size_t n = kinds.size();
    std::vector<char> is_listed(n, 0);
    bool any_listed = false;
    for (std::size_t i = 0; i < n; ++i) {
        is_listed[i] = std::binary_search(listed.begin(), listed.end(), kinds[i]) ? 1 : 0;
        any_listed = any_listed || is_listed[i] != 0;
    }
    for (std::size_t f = 0; f < n_frames; ++f) {
        for (std::size_t k = 0; k < 9; ++k) {
            if (!std::isfinite(cells[9 * f + k])) {
                frame_error(f, "the cell must be finite");
            }
        }
    }

    FarAtomsBatch out;
    out.offsets.reserve(n_frames + 1);
    out.offsets.push_back(0);
    for (std::size_t f = 0; f < n_frames; ++f) {
        const double* x = positions + 3 * n * f;
        std::vector<char> far(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const double* r = x + 3 * i;
            if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !std::isfinite(r[2])) {
                far[i] = 1;
            }
        }
        if (!merged.empty() && any_listed) {
            Mat3 cell{};
            for (std::size_t k = 0; k < 9; ++k) {
                cell.m[k] = cells[9 * f + k];
            }
            check_periodic_cell(cell, pbc);
            Doubles3 width{};
            const Mat3 inv = frame_inverse_of(search_box(cell, pbc), f, width);
            for (std::size_t i = 0; i < n; ++i) {
                if (is_listed[i] && !far[i] && fractional_violation(inv, x + 3 * i) >= 0) {
                    far[i] = 1;
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (far[i]) {
                out.indices.push_back(static_cast<std::int32_t>(i));
            }
        }
        out.offsets.push_back(out.indices.size());
    }
    return out;
}

}  // namespace fastatoms
