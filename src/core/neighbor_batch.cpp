// SPDX-License-Identifier: MIT
#include "fastatoms/core/neighbor_batch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "fastatoms/core/cell.hpp"
#include "fastatoms/core/neighbor_internal.hpp"

namespace fastatoms {
namespace {

using neighbor_detail::ase_image;
using neighbor_detail::ase_shift;
using neighbor_detail::check_periodic_cell;
using Pbc = std::array<bool, 3>;
using Ints3 = std::array<int, 3>;
using Shift = std::array<std::int32_t, 3>;

/// Relative slack on the search cutoff, so that a pair at d just below the
/// cutoff is never lost to rounding in the bin geometry.
constexpr double kSearchRelTol = 1e-10;

/// A kind pair in slot form: a <= b are indices into the sorted listed kinds.
struct SlotPair {
    int a;
    int b;
    double cutoff;
};

/// What does not change between frames: the kinds and the pair list.
struct Plan {
    std::size_t n_atoms{0};
    Pbc pbc{};
    std::vector<int> slot_of_atom;                 ///< -1 when the kind is not listed
    std::vector<int> used_atoms;                   ///< atoms whose kind is listed
    std::vector<std::vector<int>> atoms_of_slot;   ///< ascending atom indices
    std::vector<SlotPair> pairs;
    double cutoff_max{0.0};
};

/// Largest shift table built per frame; a frame with more shifts than this
/// (atoms wrapped far outside the cell) computes each shift on demand.
constexpr std::size_t kMaxShiftTable = 4096;

/// Scratch arrays, reused from frame to frame.
struct Scratch {
    std::vector<std::array<double, 3>> shifts;  ///< S @ cell for every S of the frame
    Ints3 shift_lo{};                           ///< smallest S component in the table
    Ints3 shift_width{};                        ///< table extent per axis
    bool shift_table{false};
    std::vector<std::array<double, 3>> frac;  ///< fractional coordinates, wrapped on periodic axes
    std::vector<Ints3> wrap;                  ///< floor of the raw fractional coordinates
    std::vector<Ints3> bin;
    std::vector<std::size_t> start;           ///< CSR over (slot, bin)
    std::vector<std::size_t> cursor;
    std::vector<int> cell_atoms;
};

/// The periodic rows are the cell's own; each free axis gets a unit vector
/// orthogonal to the periodic ones (the same rule as the vesin box), so that
/// the fractional coordinates exist for every axis. Only the directions
/// matter here: free axes never take a shift.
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

/// Splits the unwrapped bin u into a bin q in [0, nb) and a shift s, with
/// u = q + s * nb. An atom wrapped into bin q, seen with shift s, lies in bin u.
void split_bin(int u, int nb, int& q, int& s) {
    s = u >= 0 ? u / nb : -((-u + nb - 1) / nb);
    q = u - s * nb;
}

/// True when the first non-zero component of S is positive.
[[nodiscard]] bool lex_positive(const Shift& s) {
    for (int c : s) {
        if (c != 0) {
            return c > 0;
        }
    }
    return false;
}

void search_frame(const Plan& plan, const double* x, const double* cell9, NeighborBatch& out,
                  Scratch& s) {
    if (plan.pairs.empty() || plan.used_atoms.empty()) {
        return;
    }
    Mat3 cell{};
    for (std::size_t k = 0; k < 9; ++k) {
        cell.m[k] = cell9[k];
    }
    check_periodic_cell(cell, plan.pbc);
    const Mat3 box = search_box(cell, plan.pbc);
    const Mat3 inv = Cell(box).inverse_matrix();

    // Interplanar spacing of the box along each axis: a distance r moves the
    // fractional coordinate by at most r / width.
    std::array<double, 3> width{};
    for (std::size_t k = 0; k < 3; ++k) {
        const double c0 = inv(0, k), c1 = inv(1, k), c2 = inv(2, k);
        width[k] = 1.0 / std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
    }

    s.frac.resize(plan.n_atoms);
    s.wrap.resize(plan.n_atoms);
    s.bin.resize(plan.n_atoms);
    std::array<double, 3> fmin{}, fmax{};
    fmin.fill(1e300);
    fmax.fill(-1e300);
    Ints3 nlo{}, nhi{};
    nlo.fill(std::numeric_limits<int>::max());
    nhi.fill(std::numeric_limits<int>::min());
    for (const int i : plan.used_atoms) {
        const double* r = x + 3 * static_cast<std::size_t>(i);
        for (std::size_t k = 0; k < 3; ++k) {
            double f = r[0] * inv(0, k) + r[1] * inv(1, k) + r[2] * inv(2, k);
            s.wrap[i][k] = 0;
            if (plan.pbc[k]) {
                const double n = std::floor(f);
                s.wrap[i][k] = static_cast<int>(n);
                f -= n;
            }
            s.frac[i][k] = f;
            fmin[k] = std::min(fmin[k], f);
            fmax[k] = std::max(fmax[k], f);
            nlo[k] = std::min(nlo[k], s.wrap[i][k]);
            nhi[k] = std::max(nhi[k], s.wrap[i][k]);
        }
    }

    // Bins per axis: the bin size (Angstrom) is at least the search cutoff, so
    // a partner lies in the bin next to the atom's own, or `reach` bins away
    // when the cell is smaller than the cutoff.
    const double c_search = plan.cutoff_max * (1.0 + kSearchRelTol);
    const int cap = static_cast<int>(std::cbrt(4.0 * static_cast<double>(plan.used_atoms.size()))) + 1;
    std::array<int, 3> nb{}, reach{};
    std::array<double, 3> h{};
    for (std::size_t k = 0; k < 3; ++k) {
        const double span = plan.pbc[k] ? 1.0 : fmax[k] - fmin[k];
        const double extent = span * width[k];
        const int nbk = std::clamp(static_cast<int>(std::min(std::floor(extent / c_search), 1e9)), 1,
                                   std::max(1, cap));
        nb[k] = nbk;
        h[k] = plan.pbc[k] ? 1.0 / nbk : (nbk > 1 ? span / nbk : 0.0);
        if (!plan.pbc[k] && nbk == 1) {
            reach[k] = 0;  // one bin holds every atom along this axis
        } else {
            reach[k] = std::max(1, static_cast<int>(std::ceil(c_search / (width[k] * h[k]))));
        }
    }

    for (const int i : plan.used_atoms) {
        for (std::size_t k = 0; k < 3; ++k) {
            const double u = plan.pbc[k] ? s.frac[i][k] : s.frac[i][k] - fmin[k];
            const int b = nb[k] == 1 ? 0 : static_cast<int>(std::floor(u / h[k]));
            s.bin[i][k] = std::clamp(b, 0, nb[k] - 1);
        }
    }

    // Every shift the pairs below can take is S' + n_i - n_j, with S' within
    // reach + 1 of zero on a periodic axis and n_i - n_j within the spread of
    // the wrap counts. Each of those shifts is computed once here, with the
    // same arithmetic as ase_shift: the FMA chain is slow where fma is
    // emulated, and it would otherwise run for every candidate pair.
    s.shift_table = true;
    std::size_t total = 1;
    for (std::size_t k = 0; k < 3; ++k) {
        const int margin = plan.pbc[k] ? reach[k] + 1 : 0;
        const int spread = plan.pbc[k] ? nhi[k] - nlo[k] : 0;
        s.shift_lo[k] = -(margin + spread);
        s.shift_width[k] = 2 * (margin + spread) + 1;
        total *= static_cast<std::size_t>(s.shift_width[k]);
    }
    s.shift_table = total <= kMaxShiftTable;
    if (s.shift_table) {
        s.shifts.resize(total);
        for (std::size_t idx = 0; idx < total; ++idx) {
            std::size_t rest = idx;
            std::array<std::int32_t, 3> S{};
            for (std::size_t k = 3; k-- > 0;) {
                const auto w = static_cast<std::size_t>(s.shift_width[k]);
                S[k] = static_cast<std::int32_t>(rest % w) + s.shift_lo[k];
                rest /= w;
            }
            s.shifts[idx] = ase_shift(cell, S);
        }
    }

    // Counting sort of the atoms by (slot, bin).
    const std::size_t nbins = static_cast<std::size_t>(nb[0]) * nb[1] * nb[2];
    const auto bin_index = [&](const Ints3& b) {
        return (static_cast<std::size_t>(b[0]) * nb[1] + b[1]) * nb[2] + b[2];
    };
    const std::size_t n_slots = plan.atoms_of_slot.size();
    s.start.assign(n_slots * nbins + 1, 0);
    for (const int i : plan.used_atoms) {
        ++s.start[static_cast<std::size_t>(plan.slot_of_atom[i]) * nbins + bin_index(s.bin[i]) + 1];
    }
    for (std::size_t k = 1; k < s.start.size(); ++k) {
        s.start[k] += s.start[k - 1];
    }
    s.cursor.assign(s.start.begin(), s.start.end() - 1);
    s.cell_atoms.resize(plan.used_atoms.size());
    for (const int i : plan.used_atoms) {
        const std::size_t key = static_cast<std::size_t>(plan.slot_of_atom[i]) * nbins + bin_index(s.bin[i]);
        s.cell_atoms[s.cursor[key]++] = i;
    }

    for (const SlotPair& p : plan.pairs) {
        for (const int i : plan.atoms_of_slot[p.a]) {
            const Ints3& bi = s.bin[i];
            const Ints3& ni = s.wrap[i];
            for (int ox = -reach[0]; ox <= reach[0]; ++ox) {
                int qx = 0, sx = 0;
                if (plan.pbc[0]) {
                    split_bin(bi[0] + ox, nb[0], qx, sx);
                } else {
                    qx = bi[0] + ox;
                    if (qx < 0 || qx >= nb[0]) continue;
                }
                for (int oy = -reach[1]; oy <= reach[1]; ++oy) {
                    int qy = 0, sy = 0;
                    if (plan.pbc[1]) {
                        split_bin(bi[1] + oy, nb[1], qy, sy);
                    } else {
                        qy = bi[1] + oy;
                        if (qy < 0 || qy >= nb[1]) continue;
                    }
                    for (int oz = -reach[2]; oz <= reach[2]; ++oz) {
                        int qz = 0, sz = 0;
                        if (plan.pbc[2]) {
                            split_bin(bi[2] + oz, nb[2], qz, sz);
                        } else {
                            qz = bi[2] + oz;
                            if (qz < 0 || qz >= nb[2]) continue;
                        }
                        const std::size_t key = static_cast<std::size_t>(p.b) * nbins +
                                                bin_index({qx, qy, qz});
                        for (std::size_t c = s.start[key]; c < s.start[key + 1]; ++c) {
                            const int j = s.cell_atoms[c];
                            if (p.a == p.b && j < i) {
                                continue;
                            }
                            // The pair is (i, j, S) with S = S' + n_i - n_j, where S' is
                            // the shift of the wrapped j found above.
                            const Ints3& nj = s.wrap[j];
                            const Shift S{static_cast<std::int32_t>(sx + ni[0] - nj[0]),
                                          static_cast<std::int32_t>(sy + ni[1] - nj[1]),
                                          static_cast<std::int32_t>(sz + ni[2] - nj[2])};
                            if (p.a == p.b && j == i && !lex_positive(S)) {
                                continue;
                            }
                            std::array<double, 3> shift{};
                            const bool in_table = s.shift_table &&
                                                  S[0] >= s.shift_lo[0] &&
                                                  S[0] < s.shift_lo[0] + s.shift_width[0] &&
                                                  S[1] >= s.shift_lo[1] &&
                                                  S[1] < s.shift_lo[1] + s.shift_width[1] &&
                                                  S[2] >= s.shift_lo[2] &&
                                                  S[2] < s.shift_lo[2] + s.shift_width[2];
                            if (in_table) {
                                const auto idx =
                                    (static_cast<std::size_t>(S[0] - s.shift_lo[0]) * s.shift_width[1] +
                                     static_cast<std::size_t>(S[1] - s.shift_lo[1])) *
                                        s.shift_width[2] +
                                    static_cast<std::size_t>(S[2] - s.shift_lo[2]);
                                shift = s.shifts[idx];
                            } else {
                                shift = ase_shift(cell, S);
                            }
                            const auto image = ase_image(x, i, j, shift);
                            if (image.d < p.cutoff) {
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

}  // namespace

NeighborBatch neighbor_pairs_batch(const std::vector<std::int32_t>& kinds, const Pbc& pbc,
                                   const std::vector<KindPair>& pairs, const double* positions,
                                   const double* cells, std::size_t n_frames) {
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

    // Slots: the listed kinds in ascending order.
    std::vector<std::int32_t> listed;
    for (const auto& [key, cutoff] : merged) {
        listed.push_back(key.first);
        listed.push_back(key.second);
    }
    std::sort(listed.begin(), listed.end());
    listed.erase(std::unique(listed.begin(), listed.end()), listed.end());

    Plan plan;
    plan.n_atoms = kinds.size();
    plan.pbc = pbc;
    plan.atoms_of_slot.resize(listed.size());
    plan.slot_of_atom.assign(kinds.size(), -1);
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        const auto it = std::lower_bound(listed.begin(), listed.end(), kinds[i]);
        if (it != listed.end() && *it == kinds[i]) {
            const int slot = static_cast<int>(it - listed.begin());
            plan.slot_of_atom[i] = slot;
            plan.atoms_of_slot[slot].push_back(static_cast<int>(i));
            plan.used_atoms.push_back(static_cast<int>(i));
        }
    }
    for (const auto& [key, cutoff] : merged) {
        const auto slot_of = [&](std::int32_t kind) {
            return static_cast<int>(std::lower_bound(listed.begin(), listed.end(), kind) - listed.begin());
        };
        plan.pairs.push_back({slot_of(key.first), slot_of(key.second), cutoff});
        plan.cutoff_max = std::max(plan.cutoff_max, cutoff);
    }

    NeighborBatch out;
    out.offsets.reserve(n_frames + 1);
    out.offsets.push_back(0);
    Scratch scratch;
    const std::size_t n = kinds.size();
    for (std::size_t f = 0; f < n_frames; ++f) {
        search_frame(plan, positions + 3 * n * f, cells + 9 * f, out, scratch);
        out.offsets.push_back(out.size());
    }
    return out;
}

}  // namespace fastatoms
