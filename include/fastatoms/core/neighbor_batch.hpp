// SPDX-License-Identifier: MIT
#pragma once

/// \file neighbor_batch.hpp
/// \brief Neighbour pairs for a batch of frames, restricted to chosen kind pairs.
///
/// One set of atom kinds (an integer per atom, fixed across the batch) and a
/// list of kind pairs, each with its own cutoff. For every frame the call
/// returns the periodic images (i, j, S) with d = |r_j - r_i + S @ cell| below
/// the cutoff of the kind pair they belong to, with the same D and d as
/// neighbor_pairs (the same arithmetic).
///
/// Each unordered pair of atoms appears once. For a kind pair (a, b) with
/// a != b the atom i has the kind a and j has the kind b, a being the smaller
/// kind value. For a == b, i <= j, and an image with i == j is kept only when
/// S is positive in the lexicographic order (so (i, i, S) and (i, i, -S) give
/// one entry). Listing a kind pair twice, in either order, merges the two into
/// one with the larger cutoff. Kind pairs that are not listed are never
/// searched. The order of the pairs within a frame is unspecified.
///
/// Memory: the cell list keeps one bin table per listed kind, about four
/// bins per atom each, so list only the kinds the pairs need. A cutoff more
/// than 8 cell widths long is refused (repeat the cell first).
///
/// Non-finite positions or cells, and positions more than 1e6 cells from the
/// origin, are refused.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastatoms {

/// A kind pair and its cutoff (Angstrom). Kinds are non-negative integers.
struct KindPair {
    std::int32_t a{0};
    std::int32_t b{0};
    double cutoff{0.0};
};

/// The pairs of a batch. Frame f owns pairs [offsets[f], offsets[f + 1]).
struct NeighborBatch {
    std::vector<std::size_t> offsets;  ///< n_frames + 1 entries, offsets[0] = 0
    std::vector<std::int32_t> i;
    std::vector<std::int32_t> j;
    std::vector<std::int32_t> S;       ///< 3 per pair
    std::vector<double> d;
    std::size_t rebuilds{0};           ///< full searches run (every frame when skin is 0, unless
                                       ///< no atom has a listed kind: then none)

    [[nodiscard]] std::size_t size() const noexcept { return i.size(); }
};

/// With a skin, the search is run once at cutoff + skin and the later frames
/// re-measure its pairs, until an atom has moved far enough (see
/// neighbor_batch.cpp). The result is the same as with skin 0.
///
/// \param kinds      one kind per atom (N entries).
/// \param pbc        periodic flags; rows of the cell along periodic axes only.
/// \param pairs      kind pairs with their cutoffs; may be empty.
/// \param positions  n_frames * N * 3 Cartesian coordinates, frame-major, row-major.
/// \param cells      n_frames * 9 cell matrices, frame-major, rows are lattice vectors.
/// \param skin       Verlet skin (Angstrom); 0 searches every frame.
/// \throws std::invalid_argument for a negative kind, a cutoff that is not
///         finite and positive, a negative skin, or a singular cell along a
///         periodic axis.
[[nodiscard]] NeighborBatch neighbor_pairs_batch(const std::vector<std::int32_t>& kinds,
                                                 const std::array<bool, 3>& pbc,
                                                 const std::vector<KindPair>& pairs,
                                                 const double* positions, const double* cells,
                                                 std::size_t n_frames, double skin = 0.0);

/// The atoms neighbor_pairs_batch refuses per atom, frame by frame.
struct FarAtomsBatch {
    std::vector<std::size_t> offsets;  ///< n_frames + 1 entries; frame f owns indices[offsets[f] : offsets[f+1]]
    std::vector<std::int32_t> indices; ///< sorted atom indices within each frame
};

/// The per-atom refusals of neighbor_pairs_batch, with the same arguments. An
/// atom is far in a frame when it has a non-finite coordinate, or when it is
/// listed (its kind is in a pair) and its fractional coordinate exceeds 1e6
/// cells on some axis. Removing the far atoms of a frame leaves the batch
/// without a per-atom refusal for that frame. The whole-frame refusals (a
/// singular cell, a cutoff over 8 cell widths, too many listed kinds, and the
/// predicted-output cap) are not reported here.
/// \throws std::invalid_argument as neighbor_pairs_batch does for a negative
///         kind, a bad cutoff, or a non-finite cell.
[[nodiscard]] FarAtomsBatch far_atoms_batch(const std::vector<std::int32_t>& kinds,
                                            const std::array<bool, 3>& pbc,
                                            const std::vector<KindPair>& pairs,
                                            const double* positions, const double* cells,
                                            std::size_t n_frames);

}  // namespace fastatoms
