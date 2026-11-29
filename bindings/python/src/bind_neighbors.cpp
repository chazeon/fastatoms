// SPDX-License-Identifier: MIT
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"

#ifdef FASTATOMS_WITH_NEIGHBORS
#include "fastatoms/core/neighbor_batch.hpp"
#include "fastatoms/core/neighbor_list.hpp"
#endif

namespace fastatoms::bindings {

#ifdef FASTATOMS_WITH_NEIGHBORS

namespace {

/// Kinds from a float array (the Python values are converted with forcecast,
/// which would truncate 1.5 or NaN silently): each value must be a whole number
/// in [0, 2**31 - 1].
std::vector<std::int32_t> whole_kinds(const py::array_t<double, py::array::c_style | py::array::forcecast>& values,
                                      const char* what) {
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(values.size()));
    const double* data = values.data();
    for (py::ssize_t k = 0; k < values.size(); ++k) {
        const double v = data[k];
        if (!std::isfinite(v) || v != std::floor(v) || v < 0.0 || v > 2147483647.0) {
            throw py::value_error(std::string("neighbor_list_batch: ") + what +
                                  " must be whole numbers in [0, 2**31 - 1]");
        }
        out.push_back(static_cast<std::int32_t>(v));
    }
    return out;
}

}  // namespace

void bind_neighbors(py::module_& m) {
    // Batched pairs over frames, for kind pairs with their own cutoffs
    // (fastatoms/core/neighbor_batch.hpp). Arrays are copied to C order.
    m.def(
        "neighbor_list_batch",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& kinds,
           const std::array<bool, 3>& pbc,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& pairs,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& cutoffs,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& positions,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& cells,
           double skin) {
            const auto n = static_cast<std::size_t>(kinds.size());
            const auto np = static_cast<std::size_t>(cutoffs.size());
            if (static_cast<std::size_t>(pairs.size()) != 2 * np) {
                throw py::value_error("neighbor_list_batch: pairs must have 2 kinds per cutoff");
            }
            const std::vector<std::int32_t> kind_of = whole_kinds(kinds, "kinds");
            const std::vector<std::int32_t> pair_kinds = whole_kinds(pairs, "pair kinds");
            if (cells.size() % 9 != 0) {
                throw py::value_error("neighbor_list_batch: cells must hold 9 values per frame");
            }
            const auto frames = static_cast<std::size_t>(cells.size()) / 9;
            if (static_cast<std::size_t>(positions.size()) != frames * n * 3) {
                throw py::value_error("neighbor_list_batch: positions must hold frames * N * 3 values");
            }
            std::vector<KindPair> kind_pairs(np);
            for (std::size_t p = 0; p < np; ++p) {
                kind_pairs[p] = {pair_kinds[2 * p], pair_kinds[2 * p + 1], cutoffs.data()[p]};
            }
            NeighborBatch batch;
            {
                py::gil_scoped_release release;
                batch = neighbor_pairs_batch(kind_of, pbc, kind_pairs, positions.data(), cells.data(),
                                             frames, skin);
            }
            const auto m = static_cast<py::ssize_t>(batch.size());
            std::vector<std::size_t> offsets = batch.offsets;
            const auto n_offsets = static_cast<py::ssize_t>(offsets.size());
            py::dict out;
            out["offsets"] = move_to_array(std::move(offsets), {n_offsets});
            out["i"] = move_to_array(std::move(batch.i), {m});
            out["j"] = move_to_array(std::move(batch.j), {m});
            out["S"] = move_to_array(std::move(batch.S), {m, 3});
            out["d"] = move_to_array(std::move(batch.d), {m});
            out["rebuilds"] = batch.rebuilds;
            return out;
        },
        py::arg("kinds"), py::arg("pbc"), py::arg("pairs"), py::arg("cutoffs"),
        py::arg("positions"), py::arg("cells"), py::kw_only(), py::arg("skin") = 0.0,
        R"doc(
Neighbour pairs of many frames for a few kind pairs, each with its own cutoff.

``kinds`` is one integer per atom, fixed across the trajectory; ``pairs`` is
``(npairs, 2)`` kind pairs with ``cutoffs`` one per pair; ``positions`` holds
every frame, ``(frames * natoms * 3)``, and ``cells`` ``(frames * 9)`` row-major.
``skin`` is the Verlet skin: with a skin the search is reused across frames
until it is no longer safe (the pairs are the same as with ``skin=0``).

``kinds`` and ``pairs`` must hold whole numbers in [0, 2**31 - 1]. For a kind
pair (a, b) with a < b, ``i`` is the atom of kind a and ``j`` the atom of kind b;
for a == b the pairs are the unordered ones with ``i <= j``. The cell
list keeps one bin table per listed kind, so list only the kinds you need.

Returns a dict with ``offsets`` (frames + 1, unsigned 64-bit: frame f owns
``offsets[f]:offsets[f + 1]``), ``i``, ``j`` (int32), ``S`` (n, 3, int32),
``d`` (float64) and ``rebuilds`` (full searches run). Each unordered pair is
returned once; see the C++ header for the canonical order.
)doc");

    // Same signature and tuple order as ase.neighborlist.neighbor_list, with
    // the full (both directions) pair list that ASE returns.
    m.def(
        "neighbor_list",
        [](const std::string& quantities, const Atoms& atoms, double cutoff) {
            if (quantities.empty()) {
                throw py::value_error("neighbor_list: quantities must not be empty");
            }
            for (char q : quantities) {
                if (std::string("ijSdD").find(q) == std::string::npos) {
                    throw py::value_error(std::string("neighbor_list: unknown quantity '") + q +
                                          "' (use characters from 'ijSdD')");
                }
            }
            NeighborOptions options;
            options.cutoff = cutoff;
            NeighborPairs pairs = neighbor_pairs(atoms, options);
            const auto n = static_cast<py::ssize_t>(pairs.size());

            // Each quantity is moved out of `pairs` on first use, so the arrays
            // take ownership of the buffers without a copy. A repeated letter
            // ("ii") reuses the same array object.
            py::list out;
            py::dict built;
            for (char q : quantities) {
                const std::string key(1, q);
                if (built.contains(key.c_str())) {
                    out.append(built[key.c_str()]);
                    continue;
                }
                py::object item;
                switch (q) {
                    case 'i': {
                        auto copy = std::move(pairs.i);
                        item = move_to_array(std::move(copy), {n});
                        break;
                    }
                    case 'j': {
                        auto copy = std::move(pairs.j);
                        item = move_to_array(std::move(copy), {n});
                        break;
                    }
                    case 'S': {
                        auto copy = std::move(pairs.S);
                        item = move_to_array(std::move(copy), {n, 3});
                        break;
                    }
                    case 'd': {
                        auto copy = std::move(pairs.d);
                        item = move_to_array(std::move(copy), {n});
                        break;
                    }
                    default: {  // 'D'
                        auto copy = std::move(pairs.D);
                        item = move_to_array(std::move(copy), {n, 3});
                        break;
                    }
                }
                built[key.c_str()] = item;
                out.append(item);
            }
            return py::tuple(out);
        },
        py::arg("quantities"), py::arg("atoms"), py::arg("cutoff"),
        "Neighbour pairs as a tuple in the order of `quantities` (ASE semantics).\n\n"
        "Characters: i, j (atom indices), S (cell shifts, (n, 3)), d (distances),\n"
        "D (vectors, (n, 3)). Pairs are sorted by (i, j, S); i and j are int32.");

    // The atoms neighbor_list refuses per atom (fastatoms/core/neighbor_list.hpp):
    // removing them lets neighbor_list run on the rest.
    m.def(
        "far_atoms",
        [](const Atoms& atoms, double cutoff) {
            std::vector<std::size_t> far;
            {
                py::gil_scoped_release release;
                far = far_atoms(atoms.positions_data(), atoms.size(), atoms.cell().matrix(),
                                atoms.pbc(), cutoff);
            }
            std::vector<std::int32_t> out(far.begin(), far.end());  // int32, as neighbor_list's i and j
            const auto m_far = static_cast<py::ssize_t>(out.size());
            return move_to_array(std::move(out), {m_far});
        },
        py::arg("atoms"), py::arg("cutoff"),
        R"doc(
Indices (int32) of the atoms that ``neighbor_list`` refuses per atom, sorted.

An atom is far when it has a non-finite coordinate, a rounding error
``|x| * 2**-52`` at or above ``1e-3 * cutoff``, a fractional coordinate beyond
``1e6`` cells on a periodic axis or ``2**28`` on a free one, or it lies outside
the best window of ``1e6`` cutoffs along a free axis (the window holding the most
atoms, the smallest start on ties). Removing these atoms and calling
``neighbor_list`` on the rest does not raise for any of them. Whole-input
limits still apply: a cutoff over 16 cell heights, predicted output over
``5e7`` pairs, and a non-finite or singular cell raise ``ValueError`` here too.
)doc");

    // The per-atom refusals of neighbor_list_batch, frame by frame. Takes the same
    // arguments: the listed kinds come from the pairs.
    m.def(
        "far_atoms_batch",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& kinds,
           const std::array<bool, 3>& pbc,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& pairs,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& cutoffs,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& positions,
           const py::array_t<double, py::array::c_style | py::array::forcecast>& cells) {
            const auto n = static_cast<std::size_t>(kinds.size());
            const auto np = static_cast<std::size_t>(cutoffs.size());
            if (static_cast<std::size_t>(pairs.size()) != 2 * np) {
                throw py::value_error("far_atoms_batch: pairs must have 2 kinds per cutoff");
            }
            const std::vector<std::int32_t> kind_of = whole_kinds(kinds, "kinds");
            const std::vector<std::int32_t> pair_kinds = whole_kinds(pairs, "pair kinds");
            if (cells.size() % 9 != 0) {
                throw py::value_error("far_atoms_batch: cells must hold 9 values per frame");
            }
            const auto frames = static_cast<std::size_t>(cells.size()) / 9;
            if (static_cast<std::size_t>(positions.size()) != frames * n * 3) {
                throw py::value_error("far_atoms_batch: positions must hold frames * N * 3 values");
            }
            std::vector<KindPair> kind_pairs(np);
            for (std::size_t p = 0; p < np; ++p) {
                kind_pairs[p] = {pair_kinds[2 * p], pair_kinds[2 * p + 1], cutoffs.data()[p]};
            }
            FarAtomsBatch batch;
            {
                py::gil_scoped_release release;
                batch = far_atoms_batch(kind_of, pbc, kind_pairs, positions.data(), cells.data(),
                                        frames);
            }
            const auto m_idx = static_cast<py::ssize_t>(batch.indices.size());
            std::vector<std::size_t> offsets = batch.offsets;
            const auto n_offsets = static_cast<py::ssize_t>(offsets.size());
            py::dict out;
            out["offsets"] = move_to_array(std::move(offsets), {n_offsets});
            out["indices"] = move_to_array(std::move(batch.indices), {m_idx});
            return out;
        },
        py::arg("kinds"), py::arg("pbc"), py::arg("pairs"), py::arg("cutoffs"),
        py::arg("positions"), py::arg("cells"),
        R"doc(
The atoms ``neighbor_list_batch`` refuses per atom, frame by frame.

Same arguments as ``neighbor_list_batch`` (the listed kinds come from ``pairs``).
An atom is far in a frame when it has a non-finite coordinate, or it is of a
listed kind and has a fractional coordinate beyond ``1e6`` cells on some axis.
Returns a dict with ``offsets`` (frames + 1, unsigned 64-bit: frame f owns
``indices[offsets[f]:offsets[f + 1]]``) and ``indices`` (int32, sorted within each
frame). Removing those atoms from a frame leaves that frame without a per-atom
refusal. Whole-frame limits (singular cell, cutoff over 8 cell widths, predicted
output over ``5e7`` pairs per frame) are not reported here.
)doc");
}

#else

void bind_neighbors(py::module_&) {}

#endif

}  // namespace fastatoms::bindings
