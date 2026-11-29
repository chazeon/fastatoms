// SPDX-License-Identifier: MIT
#pragma once

/// \file neighbor_internal.hpp
/// \brief Geometry shared by the neighbour searches in src/core. Not public API.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fastatoms/core/atoms.hpp"

namespace fastatoms::neighbor_detail {

/// Relative tolerance for declaring a periodic part of the cell singular.
inline constexpr double kSingularTol = 1e-12;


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
