// SPDX-License-Identifier: MIT
#pragma once

/// \file neighbor_internal.hpp
/// \brief Geometry shared by the neighbour searches in src/core. Not public API.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "fastatoms/core/atoms.hpp"

namespace fastatoms::neighbor_detail {

/// Relative tolerance for declaring a periodic part of the cell singular.
inline constexpr double kSingularTol = 1e-12;

/// Largest |fractional coordinate|, in cells, accepted for an atom. It keeps
/// every bin index and wrap count of a cell list in range: a count of at most
/// 1e5 bins per axis times 1e6 cells is 1e11, which vesin's double arithmetic
/// handles exactly, and the wrap count stays well inside int32.
inline constexpr double kMaxFractional = 1e6;

/// A number for an error message: "%.3g", so 1e100 prints as 1e+100.
[[nodiscard]] inline std::string format_number(double value) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3g", value);
    return buf;
}

/// Upper bound on the pairs one search may produce (per frame for the batch),
/// in pairs. About 60 bytes per pair, so 5e7 pairs is about 3 GB of output.
inline constexpr double kMaxPredictedPairs = 5e7;

/// Predicted pairs of a search over N atoms in a volume V, with cutoff c:
/// N^2 (4/3) pi c^3 / V for a full list, half that for a half list. A density
/// estimate, not a bound: clustered atoms can exceed it.
[[nodiscard]] inline double predicted_pairs(std::size_t n, double cutoff, double volume, bool full) {
    constexpr double kFourThirdsPi = 4.18879020478639098;
    const double count = static_cast<double>(n);
    double predicted = count * count * kFourThirdsPi * cutoff * cutoff * cutoff / volume;
    if (!full) {
        predicted *= 0.5;
    }
    return predicted;
}

/// The batch's per-atom fractional rule, shared by neighbor_pairs_batch and
/// far_atoms_batch so they cannot drift. `inv` is the inverse of the frame's
/// search box and `r` a Cartesian position. Returns the first axis whose
/// fractional coordinate exceeds kMaxFractional, or -1.
[[nodiscard]] inline int fractional_violation(const Mat3& inv, const double* r) {
    for (std::size_t k = 0; k < 3; ++k) {
        const double f = r[0] * inv(0, k) + r[1] * inv(1, k) + r[2] * inv(2, k);
        if (!(std::abs(f) <= kMaxFractional)) {
            return static_cast<int>(k);
        }
    }
    return -1;
}


/// Periodic rows must span the dimensions they claim: one non-zero vector,
/// two non-parallel vectors, or three independent vectors.
inline void check_periodic_cell(const Mat3& cell, const std::array<bool, 3>& pbc) {
    std::vector<Vec3> rows;
    for (std::size_t k = 0; k < 3; ++k) {
        if (pbc[k]) {
            rows.push_back(cell.row(k));
        }
    }

    bool ok = true;
    switch (rows.size()) {
        case 0:
            break;
        case 1:
            ok = rows[0].norm() > kSingularTol;
            break;
        case 2: {
            const double scale = rows[0].norm() * rows[1].norm();
            ok = scale > 0.0 && cross(rows[0], rows[1]).norm() > kSingularTol * scale;
            break;
        }
        default: {
            const double scale = rows[0].norm() * rows[1].norm() * rows[2].norm();
            ok = scale > 0.0 && std::abs(dot(rows[0], cross(rows[1], rows[2]))) > kSingularTol * scale;
            break;
        }
    }
    if (!ok) {
        throw std::invalid_argument("neighbor_pairs: the cell is singular along a periodic axis");
    }
}

/// D = r_j - r_i + S @ cell and d = |D|, evaluated the way ASE's
/// primitive_neighbor_list does it: S @ cell is a BLAS product, which on the
/// reference platform accumulates each component as an FMA chain over the cell
/// rows 0, 1, 2 (verified bit-for-bit against numpy); that shift is added to
/// r_j - r_i, and d = sqrt of the plain sum of squares in x, y, z order.
/// The squares and the sum are separate statements so that the compiler cannot
/// fuse them into FMAs.
struct Image {
    std::array<double, 3> D;
    double d;
};

/// S @ cell as the ASE primitive list computes it: each component is an FMA
/// chain over the cell rows 0, 1, 2 (see the note on ase_displacement).
[[nodiscard]] inline std::array<double, 3> ase_shift(const Mat3& cell,
                                                     const std::array<std::int32_t, 3>& S) {
    std::array<double, 3> shift{0.0, 0.0, 0.0};
    for (std::size_t c = 0; c < 3; ++c) {
        const double s = static_cast<double>(S[c]);
        for (std::size_t k = 0; k < 3; ++k) {
            shift[k] = std::fma(s, cell(c, k), shift[k]);
        }
    }
    return shift;
}

/// Largest shift table a search builds; a wider range of shifts (atoms far
/// outside the cell) is computed on demand.
inline constexpr std::size_t kMaxShiftTable = 4096;

/// ase_shift for every S in a box [lo, hi], computed once per search. WASM has
/// no hardware FMA, so std::fma is a software routine there, and a search sees
/// only a few distinct S; looking them up gives the same bits as ase_shift.
class ShiftTable {
public:
    /// Fills the table for [lo, hi], or leaves it off when the box has more
    /// than kMaxShiftTable entries (or is empty, hi < lo).
    void reset(const Mat3& cell, const std::array<int, 3>& lo, const std::array<int, 3>& hi) {
        // The widths are counted in 64 bits, and the product stops growing as
        // soon as it passes the limit, so it cannot wrap.
        std::size_t total = 1;
        on_ = true;
        for (std::size_t k = 0; k < 3; ++k) {
            const std::int64_t w = static_cast<std::int64_t>(hi[k]) - lo[k] + 1;
            if (w < 1 || w > static_cast<std::int64_t>(kMaxShiftTable / total)) {
                on_ = false;
                break;
            }
            lo_[k] = lo[k];
            width_[k] = w;
            total *= static_cast<std::size_t>(w);
        }
        if (!on_) {
            return;
        }
        shifts_.resize(total);
        for (std::size_t idx = 0; idx < total; ++idx) {
            std::size_t rest = idx;
            std::array<std::int32_t, 3> S{};
            for (std::size_t k = 3; k-- > 0;) {
                const auto w = static_cast<std::size_t>(width_[k]);
                S[k] = static_cast<std::int32_t>(static_cast<std::int64_t>(rest % w) + lo_[k]);
                rest /= w;
            }
            shifts_[idx] = ase_shift(cell, S);
        }
    }

    /// ase_shift(cell, S), from the table when S is inside it.
    [[nodiscard]] std::array<double, 3> operator()(const Mat3& cell,
                                                   const std::array<std::int32_t, 3>& S) const {
        if (on_) {
            std::size_t idx = 0;
            bool inside = true;
            for (std::size_t k = 0; k < 3; ++k) {
                const std::int64_t off = static_cast<std::int64_t>(S[k]) - lo_[k];
                inside = inside && off >= 0 && off < width_[k];
                idx = idx * static_cast<std::size_t>(width_[k]) + static_cast<std::size_t>(off);
            }
            if (inside) {
                return shifts_[idx];
            }
        }
        return ase_shift(cell, S);
    }

private:
    bool on_{false};
    std::array<std::int64_t, 3> lo_{};     ///< smallest S component of the table
    std::array<std::int64_t, 3> width_{};  ///< table extent per axis
    std::vector<std::array<double, 3>> shifts_;
};

/// D = r_j - r_i + shift, and d = |D| with the same operation order as ASE.
[[nodiscard]] inline Image ase_image(const double* positions, std::int32_t i, std::int32_t j,
                                     const std::array<double, 3>& shift) {
    const double* r_i = positions + 3 * static_cast<std::size_t>(i);
    const double* r_j = positions + 3 * static_cast<std::size_t>(j);

    Image image{};
    for (std::size_t k = 0; k < 3; ++k) {
        const double diff = r_j[k] - r_i[k];
        image.D[k] = diff + shift[k];
    }
    const double xx = image.D[0] * image.D[0];
    const double yy = image.D[1] * image.D[1];
    const double zz = image.D[2] * image.D[2];
    image.d = std::sqrt((xx + yy) + zz);
    return image;
}

[[nodiscard]] inline Image ase_displacement(const double* positions, const Mat3& cell,
                                            std::int32_t i, std::int32_t j,
                                            const std::array<std::int32_t, 3>& S) {
    return ase_image(positions, i, j, ase_shift(cell, S));
}

}  // namespace fastatoms::neighbor_detail
