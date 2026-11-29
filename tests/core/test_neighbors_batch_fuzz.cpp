// SPDX-License-Identifier: MIT
//
// Randomized differential tests of neighbor_pairs_batch. Each seed makes one
// configuration, and every frame of it is checked against two references that
// share no code with the batch: a brute force written here (every ordered
// pair, every image in a window that provably holds all of them), and
// neighbor_pairs (vesin), filtered to the listed kind pairs. All three must
// give the same (i, j, S) set per frame, and d within kDistTol.
//
// Coverage: random triclinic cells with angles of 50 to 130 degrees and random
// rotations; all eight periodicity patterns; cutoffs up to 6.5 cell widths;
// atoms on faces, outside [0, 1), duplicated, and far out along free axes;
// one to four kinds in the frame, kind pairs listed twice, reversed, unlisted
// or with absent kinds; and, with a skin, frame sequences that move a little,
// move a lot, wrap across faces, strain and shear.
//
// FASTATOMS_FUZZ_SEEDS sets the number of configurations (default 200), and
// FASTATOMS_FUZZ_START the first seed. A failure prints the seed and the
// configuration; rerun it with FASTATOMS_FUZZ_START=<seed> FASTATOMS_FUZZ_SEEDS=1.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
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

/// Distances agree when |a - b| <= kDistTol * max(1, |a|, |b|): absolute for
/// short pairs, relative for pairs several cells long.
constexpr double kDistTol = 1e-12;

/// Cutoff plus skin stays below this many cell widths; the batch refuses more
/// than 8, so every generated configuration must be accepted.
constexpr double kMaxWidths = 6.5;

constexpr std::size_t kPatterns = 8;  // periodicity bits: 1 = x, 2 = y, 4 = z

using Rng = std::mt19937_64;
using Vec = std::array<double, 3>;
using Rows = std::array<double, 9>;  // lattice vectors as rows, row-major
using Pbc = std::array<bool, 3>;
using Image = std::array<std::int32_t, 3>;
using Key = std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t, std::int32_t>;

struct Entry {
    Key key;
    double d;
};

Key key_of(std::int32_t i, std::int32_t j, const Image& S) { return {i, j, S[0], S[1], S[2]}; }

bool lex_positive(const Image& S) {
    for (std::int32_t c : S) {
        if (c != 0) return c > 0;
    }
    return false;
}

bool by_key(const Entry& a, const Entry& b) { return a.key < b.key; }

// ---------------------------------------------------------------------------
// Small vector and lattice helpers, written out here so that the brute force
// does not depend on the library's cell code.

Vec row(const Rows& m, std::size_t k) { return {m[3 * k], m[3 * k + 1], m[3 * k + 2]}; }

double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vec cross(const Vec& a, const Vec& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec scaled(const Vec& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }

Vec plus(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }

Vec minus(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

/// Reciprocal vectors g_k (g_k . a_m = delta_km) and interplanar spacings
/// h_k = 1 / |g_k|, from cross products.
struct Lattice {
    std::array<Vec, 3> g{};
    Vec h{};
};

Lattice make_lattice(const Rows& m) {
    const Vec a = row(m, 0), b = row(m, 1), c = row(m, 2);
    const double volume = dot(a, cross(b, c));
    Lattice L;
    L.g[0] = scaled(cross(b, c), 1.0 / volume);
    L.g[1] = scaled(cross(c, a), 1.0 / volume);
    L.g[2] = scaled(cross(a, b), 1.0 / volume);
    for (std::size_t k = 0; k < 3; ++k) L.h[k] = 1.0 / std::sqrt(dot(L.g[k], L.g[k]));
    return L;
}

double min_height(const Rows& m) {
    const Vec h = make_lattice(m).h;
    return std::min({h[0], h[1], h[2]});
}

Vec to_cartesian(const Rows& m, const Vec& f) {
    Vec x{0.0, 0.0, 0.0};
    for (std::size_t k = 0; k < 3; ++k) x = plus(x, scaled(row(m, k), f[k]));
    return x;
}

/// Uniform random rotation, from a random unit quaternion.
std::array<double, 9> random_rotation(Rng& rng) {
    std::normal_distribution<double> gauss(0.0, 1.0);
    double w = gauss(rng), x = gauss(rng), y = gauss(rng), z = gauss(rng);
    const double norm = std::sqrt(w * w + x * x + y * y + z * z);
    w /= norm;
    x /= norm;
    y /= norm;
    z /= norm;
    return {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
            2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
}

double uniform(Rng& rng, double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); }

std::size_t below(Rng& rng, std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(rng); }

bool chance(Rng& rng, double p) { return uniform(rng, 0.0, 1.0) < p; }

/// A cell with random lengths around `size` and angles in [50, 130] degrees,
/// rejected when the angles make it degenerate, then rotated at random.
Rows random_cell(Rng& rng, double size) {
    constexpr double kPi = 3.14159265358979323846;
    for (;;) {
        const double a = uniform(rng, 0.7 * size, 1.3 * size);
        const double b = uniform(rng, 0.7 * size, 1.3 * size);
        const double c = uniform(rng, 0.7 * size, 1.3 * size);
        const double al = uniform(rng, 50.0, 130.0) * kPi / 180.0;
        const double be = uniform(rng, 50.0, 130.0) * kPi / 180.0;
        const double ga = uniform(rng, 50.0, 130.0) * kPi / 180.0;
        const double cy = (std::cos(al) - std::cos(be) * std::cos(ga)) / std::sin(ga);
        const double cz2 = 1.0 - std::cos(be) * std::cos(be) - cy * cy;
        if (cz2 < 0.04) continue;
        const Rows m{a, 0.0, 0.0,
                     b * std::cos(ga), b * std::sin(ga), 0.0,
                     c * std::cos(be), c * cy, c * std::sqrt(cz2)};
        const std::array<double, 9> R = random_rotation(rng);
        Rows out{};
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t col = 0; col < 3; ++col) {
                out[3 * r + col] = R[3 * col] * m[3 * r] + R[3 * col + 1] * m[3 * r + 1] +
                                   R[3 * col + 2] * m[3 * r + 2];
            }
        }
        return out;
    }
}

/// Fractional coordinates of one atom. Periodic axes mix the interior, the
/// faces, values outside [0, 1) and a wide spread; free axes are spread far.
Vec random_frac(Rng& rng, const Pbc& pbc) {
    constexpr std::array<double, 4> kOutside{-2.3, 3.7, -1.0, 2.0};
    Vec f{};
    for (std::size_t k = 0; k < 3; ++k) {
        if (!pbc[k]) {
            f[k] = chance(rng, 0.5) ? uniform(rng, 0.0, 1.0) : uniform(rng, -30.0, 30.0);
            continue;
        }
        const double u = uniform(rng, 0.0, 1.0);
        if (u < 0.5) {
            f[k] = uniform(rng, 0.0, 1.0);
        } else if (u < 0.6) {
            f[k] = 0.0;
        } else if (u < 0.7) {
            f[k] = 1.0;
        } else if (u < 0.8) {
            f[k] = uniform(rng, -3.0, 4.0);
        } else if (u < 0.9) {
            f[k] = kOutside[below(rng, kOutside.size())];
        } else {
            f[k] = uniform(rng, 0.0, 1.0);
        }
    }
    return f;
}

// ---------------------------------------------------------------------------
// References.

/// Brute force, written from the definition. For every ordered pair (i, j) of
/// listed kinds it searches every image S with d = |r_j - r_i + S @ cell| below
/// the pair's cutoff, then reduces to the batch's convention.
///
/// The search window. Let g_k be the reciprocal vector of lattice row k, so
/// f_k(x) = x . g_k are the fractional coordinates. With D = r_j - r_i + S @ cell
/// and Delta_k = (r_j - r_i) . g_k, f_k(D) = Delta_k + S_k, and
/// |f_k(D)| = |D . g_k| <= |D| |g_k| = d / h_k, where h_k = 1 / |g_k| is the
/// interplanar spacing. So d < c forces -c/h_k - Delta_k < S_k < c/h_k - Delta_k,
/// and the window below takes one image of slack on each side. Since
/// |Delta_k| <= span_k = max_i f_k(r_i) - min_i f_k(r_i), every window lies in
/// |S_k| <= B_k = ceil(c_max / h_k) + ceil(span_k) + 1; that global bound is
/// checked, and a window outside it is an error in this file, not in the batch.
/// Free axes have S_k = 0.
///
/// The reduction: an image is kept once per unordered pair. For different kinds
/// the atom of the smaller kind is i; for equal kinds i < j, or i == j with S
/// lexicographically positive.
std::vector<Entry> brute_frame(const std::vector<std::int32_t>& kinds, const Pbc& pbc,
                               const std::vector<KindPair>& pairs, const Rows& m,
                               const std::vector<double>& x) {
    std::map<std::pair<std::int32_t, std::int32_t>, double> cutoff;
    double cmax = 0.0;
    for (const KindPair& p : pairs) {
        const auto key = std::make_pair(std::min(p.a, p.b), std::max(p.a, p.b));
        const auto it = cutoff.find(key);
        if (it == cutoff.end()) {
            cutoff.emplace(key, p.cutoff);
        } else {
            it->second = std::max(it->second, p.cutoff);
        }
        cmax = std::max(cmax, p.cutoff);
    }
    std::vector<Entry> out;
    const std::size_t n = kinds.size();
    if (cutoff.empty() || n == 0) return out;

    const Lattice L = make_lattice(m);
    std::vector<Vec> r(n);
    for (std::size_t i = 0; i < n; ++i) r[i] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
    std::array<long long, 3> B{};
    for (std::size_t k = 0; k < 3; ++k) {
        if (!pbc[k]) continue;
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (const Vec& ri : r) {
            lo = std::min(lo, dot(ri, L.g[k]));
            hi = std::max(hi, dot(ri, L.g[k]));
        }
        B[k] = static_cast<long long>(std::ceil(cmax / L.h[k])) +
               static_cast<long long>(std::ceil(hi - lo)) + 1;
    }

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const std::int32_t ka = kinds[i], kb = kinds[j];
            const auto it = cutoff.find(std::make_pair(std::min(ka, kb), std::max(ka, kb)));
            if (it == cutoff.end()) continue;
            const double c = it->second;
            const Vec dr = minus(r[j], r[i]);
            std::array<long long, 3> lo{}, hi{};
            for (std::size_t k = 0; k < 3; ++k) {
                if (!pbc[k]) continue;  // lo = hi = 0
                const double delta = dot(dr, L.g[k]);
                const double t = c / L.h[k];
                lo[k] = static_cast<long long>(std::floor(-t - delta)) - 1;
                hi[k] = static_cast<long long>(std::ceil(t - delta)) + 1;
                if (lo[k] < -B[k] || hi[k] > B[k]) {
                    throw std::logic_error("brute force window outside the bound B_k");
                }
            }
            for (long long s0 = lo[0]; s0 <= hi[0]; ++s0) {
                for (long long s1 = lo[1]; s1 <= hi[1]; ++s1) {
                    for (long long s2 = lo[2]; s2 <= hi[2]; ++s2) {
                        const Image S{static_cast<std::int32_t>(s0), static_cast<std::int32_t>(s1),
                                      static_cast<std::int32_t>(s2)};
                        const Vec D = plus(dr, plus(plus(scaled(row(m, 0), s0), scaled(row(m, 1), s1)),
                                                    scaled(row(m, 2), s2)));
                        const double d = std::sqrt(dot(D, D));
                        if (!(d < c)) continue;
                        const bool keep = (ka == kb) ? (i < j || (i == j && lex_positive(S)))
                                                     : (ka < kb);
                        if (keep) {
                            out.push_back({key_of(static_cast<std::int32_t>(i),
                                                  static_cast<std::int32_t>(j), S),
                                           d});
                        }
                    }
                }
            }
        }
    }
    std::sort(out.begin(), out.end(), by_key);
    return out;
}

/// neighbor_pairs (vesin) with the largest cutoff, filtered to the listed kind
/// pairs and their cutoffs, and reduced to the same convention.
std::vector<Entry> vesin_frame(const std::vector<std::int32_t>& kinds, const Pbc& pbc,
                               const std::vector<KindPair>& pairs, const Rows& m,
                               const std::vector<double>& x) {
    std::map<std::pair<std::int32_t, std::int32_t>, double> cutoff;
    double cmax = 0.0;
    for (const KindPair& p : pairs) {
        const auto key = std::make_pair(std::min(p.a, p.b), std::max(p.a, p.b));
        const auto it = cutoff.find(key);
        if (it == cutoff.end()) {
            cutoff.emplace(key, p.cutoff);
        } else {
            it->second = std::max(it->second, p.cutoff);
        }
        cmax = std::max(cmax, p.cutoff);
    }
    std::vector<Entry> out;
    if (cutoff.empty()) return out;

    Mat3 box;
    box.m = m;
    const Cell cell(box, pbc);
    Atoms atoms(std::vector<int>(kinds.size(), 1), x, cell);
    NeighborOptions options;
    options.cutoff = cmax;
    options.full = true;
    const NeighborPairs full = neighbor_pairs(atoms, options);
    for (std::size_t k = 0; k < full.size(); ++k) {
        const std::int32_t i = full.i[k];
        const std::int32_t j = full.j[k];
        const Image S{full.S[3 * k], full.S[3 * k + 1], full.S[3 * k + 2]};
        const std::int32_t ka = kinds[i];
        const std::int32_t kb = kinds[j];
        const auto it = cutoff.find(std::make_pair(std::min(ka, kb), std::max(ka, kb)));
        if (it == cutoff.end() || !(full.d[k] < it->second)) continue;
        const bool keep = (ka == kb) ? (i < j || (i == j && lex_positive(S))) : (ka < kb);
        if (keep) out.push_back({key_of(i, j, S), full.d[k]});
    }
    std::sort(out.begin(), out.end(), by_key);
    return out;
}

// ---------------------------------------------------------------------------
// Configurations.

struct Config {
    std::uint64_t seed{0};
    std::size_t pattern{0};
    bool sequence{false};  ///< one skinned trajectory, else independent frames
    bool tiny{false};      ///< a sequence with no real motion: its list must be reused
    std::vector<std::int32_t> kinds;
    Pbc pbc{};
    std::vector<KindPair> pairs;
    double skin{0.0};
    std::size_t n{0};
    std::size_t frames{0};
    std::vector<double> positions;  ///< frames * n * 3
    std::vector<double> cells;      ///< frames * 9
};

/// Builds one configuration from a seed. Frame cells and positions come from
/// either independent random frames or a trajectory whose cell and atoms move.
Config make_config(std::uint64_t seed) {
    Rng rng(seed);
    Config c;
    c.seed = seed;
    c.pattern = below(rng, kPatterns);
    c.pbc = {(c.pattern & 1) != 0, (c.pattern & 2) != 0, (c.pattern & 4) != 0};
    c.n = chance(rng, 0.15) ? 40 + below(rng, 21) : 1 + below(rng, 40);
    c.sequence = chance(rng, 0.5);
    c.frames = c.sequence ? 2 + below(rng, 5) : 1 + below(rng, 3);

    // One to four kinds present in the frame; the pairs may use any of 0..5.
    std::array<std::int32_t, 6> order{0, 1, 2, 3, 4, 5};
    std::shuffle(order.begin(), order.end(), rng);
    const std::size_t n_present = 1 + below(rng, 4);
    for (std::size_t i = 0; i < c.n; ++i) c.kinds.push_back(order[below(rng, n_present)]);

    const double size = uniform(rng, 1.5, 5.0);
    std::vector<Rows> frame_cells;
    std::vector<std::vector<Vec>> frame_points;
    if (!c.sequence) {
        for (std::size_t f = 0; f < c.frames; ++f) {
            const Rows m = random_cell(rng, size);
            std::vector<Vec> frac(c.n);
            for (std::size_t i = 0; i < c.n; ++i) {
                frac[i] = (i > 0 && chance(rng, 0.1)) ? frac[i - 1] : random_frac(rng, c.pbc);
            }
            std::vector<Vec> x(c.n);
            for (std::size_t i = 0; i < c.n; ++i) x[i] = to_cartesian(m, frac[i]);
            frame_cells.push_back(m);
            frame_points.push_back(std::move(x));
        }
    } else {
        const Rows m0 = random_cell(rng, size);
        c.skin = uniform(rng, 0.05, 0.5) * min_height(m0);
        // Motion: 0 tiny (no strain, no crossing, noise 1e-3 skin), 1 small
        // (noise 0.1 skin), 2 large (noise 1.5 skin), 3 mixed per frame.
        const std::size_t mode = below(rng, 4);
        c.tiny = mode == 0;
        const bool strain = !c.tiny && chance(rng, 0.6);
        const bool crossing = !c.tiny && chance(rng, 0.5);
        const bool wrap_all = !c.tiny && chance(rng, 0.3);
        const std::size_t wrap_frame = 1 + below(rng, c.frames - 1);
        std::vector<Vec> frac(c.n);
        for (std::size_t i = 0; i < c.n; ++i) {
            frac[i] = (i > 0 && chance(rng, 0.1)) ? frac[i - 1] : random_frac(rng, c.pbc);
        }
        Rows m = m0;
        for (std::size_t f = 0; f < c.frames; ++f) {
            if (f > 0) {
                if (strain) {
                    // Growing, straining and shearing: every entry is perturbed.
                    const double s = uniform(rng, 0.98, 1.02);
                    for (double& v : m) v = s * v + uniform(rng, -0.003, 0.003) * size;
                }
                if (crossing) {
                    // An atom crosses a face: its fractional coordinate moves by one.
                    for (std::size_t i = 0; i < c.n; ++i) {
                        if (!chance(rng, 0.1)) continue;
                        const std::size_t k = below(rng, 3);
                        if (c.pbc[k]) frac[i][k] += chance(rng, 0.5) ? 1.0 : -1.0;
                    }
                }
                if (wrap_all && f == wrap_frame) {
                    // A wrapping MD code folds every atom back into the cell.
                    for (Vec& fr : frac) {
                        for (std::size_t k = 0; k < 3; ++k) {
                            if (c.pbc[k]) fr[k] -= std::floor(fr[k]);
                        }
                    }
                }
            }
            double amp = 0.0;
            switch (mode) {
                case 0: amp = 1e-3; break;
                case 1: amp = 0.1; break;
                case 2: amp = 1.5; break;
                default: amp = chance(rng, 0.5) ? 0.1 : 1.5; break;
            }
            std::vector<Vec> x(c.n);
            for (std::size_t i = 0; i < c.n; ++i) {
                x[i] = to_cartesian(m, frac[i]);
                for (double& v : x[i]) v += uniform(rng, -amp, amp) * c.skin;
            }
            frame_cells.push_back(m);
            frame_points.push_back(std::move(x));
        }
    }

    // Every frame's cell must be searchable: cutoff + skin below kMaxWidths
    // interplanar spacings of each frame.
    double H = std::numeric_limits<double>::infinity();
    for (const Rows& m : frame_cells) H = std::min(H, min_height(m));
    const double cap = kMaxWidths * H - c.skin;

    for (std::size_t f = 0; f < c.frames; ++f) {
        for (double v : frame_cells[f]) c.cells.push_back(v);
        for (const Vec& p : frame_points[f]) {
            c.positions.insert(c.positions.end(), p.begin(), p.end());
        }
    }

    auto draw_cutoff = [&]() {
        const double factor = chance(rng, 0.25) ? uniform(rng, 0.9, 1.0) : uniform(rng, 0.02, 1.0);
        return factor * cap;
    };
    const std::size_t n_pairs = 1 + below(rng, 5);
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::int32_t a = chance(rng, 0.6) ? order[below(rng, n_present)]
                                                : static_cast<std::int32_t>(below(rng, 6));
        const std::int32_t b = chance(rng, 0.3)   ? a
                               : chance(rng, 0.6) ? order[below(rng, n_present)]
                                                  : static_cast<std::int32_t>(below(rng, 6));
        c.pairs.push_back({a, b, draw_cutoff()});
    }
    if (chance(rng, 0.2)) {  // the same kind pair reversed, with another cutoff
        const KindPair p = c.pairs[below(rng, c.pairs.size())];
        c.pairs.push_back({p.b, p.a, draw_cutoff()});
    }
    if (chance(rng, 0.2)) {  // the same kind pair again, same order
        const KindPair p = c.pairs[below(rng, c.pairs.size())];
        c.pairs.push_back({p.a, p.b, draw_cutoff()});
    }
    return c;
}

std::string show(const Entry& e) {
    std::ostringstream os;
    os << std::setprecision(17) << "(" << std::get<0>(e.key) << ", " << std::get<1>(e.key) << ", ["
       << std::get<2>(e.key) << " " << std::get<3>(e.key) << " " << std::get<4>(e.key)
       << "]) d=" << e.d;
    return os.str();
}

/// "" when two sorted frames agree, else the first difference.
std::string diff_frames(const char* name_a, const std::vector<Entry>& a, const char* name_b,
                        const std::vector<Entry>& b) {
    std::size_t p = 0, q = 0;
    while (p < a.size() || q < b.size()) {
        if (q == b.size() || (p < a.size() && a[p].key < b[q].key)) {
            return std::string(name_a) + " has " + show(a[p]) + " that " + name_b + " lacks";
        }
        if (p == a.size() || b[q].key < a[p].key) {
            return std::string(name_b) + " has " + show(b[q]) + " that " + name_a + " lacks";
        }
        const double x = a[p].d, y = b[q].d;
        if (!(std::abs(x - y) <= kDistTol * std::max({1.0, std::abs(x), std::abs(y)}))) {
            std::ostringstream os;
            os << std::setprecision(17) << "d differs for pair " << show(a[p]) << " (" << name_b
               << " gives " << y << ")";
            return os.str();
        }
        ++p;
        ++q;
    }
    return {};
}

/// The frame's entries of a batch, sorted like the references.
std::vector<Entry> batch_frame(const NeighborBatch& batch, std::size_t f) {
    std::vector<Entry> out;
    for (std::size_t k = batch.offsets[f]; k < batch.offsets[f + 1]; ++k) {
        const Image S{batch.S[3 * k], batch.S[3 * k + 1], batch.S[3 * k + 2]};
        out.push_back({key_of(batch.i[k], batch.j[k], S), batch.d[k]});
    }
    std::sort(out.begin(), out.end(), by_key);
    return out;
}

std::string describe(const Config& c) {
    std::ostringstream os;
    os << std::setprecision(17);
    os << "configuration seed " << c.seed << " (rerun: FASTATOMS_FUZZ_START=" << c.seed
       << " FASTATOMS_FUZZ_SEEDS=1)\n";
    os << "  pbc " << c.pbc[0] << c.pbc[1] << c.pbc[2] << ", atoms " << c.n << ", frames " << c.frames
       << ", skin " << c.skin << (c.sequence ? " (trajectory" : " (independent frames")
       << (c.tiny ? ", tiny moves)" : ")") << "\n";
    os << "  kinds:";
    for (std::int32_t k : c.kinds) os << ' ' << k;
    os << "\n  pairs:";
    for (const KindPair& p : c.pairs) os << " (" << p.a << ", " << p.b << ", " << p.cutoff << ")";
    os << "\n";
    for (std::size_t f = 0; f < c.frames; ++f) {
        os << "  frame " << f << " cell:";
        for (std::size_t k = 0; k < 9; ++k) os << ' ' << c.cells[9 * f + k];
        os << "\n  frame " << f << " positions:";
        for (std::size_t k = 0; k < 3 * c.n; ++k) os << ' ' << c.positions[3 * c.n * f + k];
        os << "\n";
    }
    return os.str();
}

struct Totals {
    std::size_t frames{0};
    std::size_t pairs{0};
    std::size_t rebuilds{0};
    std::size_t reused{0};      ///< skinned sequences that rebuilt once and reused the list
    std::size_t rebuilt_more{0};  ///< skinned sequences that rebuilt again
    std::array<bool, kPatterns> patterns{};
};

/// Runs one configuration and checks every frame against both references.
void check_config(const Config& c, Totals& t) {
    const NeighborBatch batch = neighbor_pairs_batch(c.kinds, c.pbc, c.pairs, c.positions.data(),
                                                     c.cells.data(), c.frames, c.skin);
    t.patterns[c.pattern] = true;
    FA_CHECK(batch.offsets.size() == c.frames + 1);
    if (batch.offsets.size() != c.frames + 1) return;
    t.rebuilds += batch.rebuilds;
    // A search runs only when some atom has a listed kind; otherwise nothing is searched.
    bool searchable = false;
    for (std::int32_t k : c.kinds) {
        for (const KindPair& p : c.pairs) searchable = searchable || k == p.a || k == p.b;
    }
    if (!searchable) {
        FA_CHECK(batch.rebuilds == 0);
    } else if (c.skin == 0.0) {
        FA_CHECK(batch.rebuilds == c.frames);
    } else {
        FA_CHECK(batch.rebuilds >= 1 && batch.rebuilds <= c.frames);
        if (c.tiny) FA_CHECK(batch.rebuilds == 1);
        if (c.sequence && batch.rebuilds == 1) ++t.reused;
        if (c.sequence && batch.rebuilds >= 2) ++t.rebuilt_more;
    }

    for (std::size_t f = 0; f < c.frames; ++f) {
        std::vector<double> x(c.positions.begin() + static_cast<std::ptrdiff_t>(3 * c.n * f),
                              c.positions.begin() + static_cast<std::ptrdiff_t>(3 * c.n * (f + 1)));
        Rows m{};
        std::copy_n(c.cells.begin() + static_cast<std::ptrdiff_t>(9 * f), 9, m.begin());

        const std::vector<Entry> brute = brute_frame(c.kinds, c.pbc, c.pairs, m, x);
        const std::vector<Entry> vesin = vesin_frame(c.kinds, c.pbc, c.pairs, m, x);
        const std::vector<Entry> got = batch_frame(batch, f);
        t.frames += 1;
        t.pairs += got.size();

        const std::string prefix = "frame " + std::to_string(f) + ": ";
        const std::string bv = diff_frames("brute force", brute, "neighbor_pairs", vesin);
        const std::string gb = diff_frames("batch", got, "brute force", brute);
        const std::string gv = diff_frames("batch", got, "neighbor_pairs", vesin);
        if (!bv.empty()) ::fastatoms::testing::report(__FILE__, __LINE__, prefix + "references disagree: " + bv);
        if (!gb.empty()) ::fastatoms::testing::report(__FILE__, __LINE__, prefix + gb);
        if (!gv.empty()) ::fastatoms::testing::report(__FILE__, __LINE__, prefix + gv);
    }
}

std::uint64_t env_u64(const char* name, std::uint64_t fallback) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        throw std::invalid_argument(std::string(name) + " must be a whole number");
    }
    return value;
}

}  // namespace

FA_TEST(batch_fuzz_random_configurations) {
    // ~200 configurations run in a few seconds; FASTATOMS_FUZZ_SEEDS=5000 for a long run.
    const std::uint64_t count = env_u64("FASTATOMS_FUZZ_SEEDS", 200);
    const std::uint64_t first = env_u64("FASTATOMS_FUZZ_START", 0);
    if (count == 0) throw std::invalid_argument("FASTATOMS_FUZZ_SEEDS must be at least 1");

    Totals t;
    std::size_t bad = 0;
    for (std::uint64_t seed = first; seed < first + count; ++seed) {
        const Config c = make_config(seed);
        const int before = ::fastatoms::testing::failures();
        check_config(c, t);
        if (::fastatoms::testing::failures() > before) {
            ++bad;
            if (bad <= 3) std::fputs(describe(c).c_str(), stdout);
        }
    }
    std::printf("    %llu configurations, %zu frames, %zu pairs, %zu rebuilds; "
                "skinned sequences reusing their list: %zu, rebuilding more than once: %zu; "
                "configurations with failures: %zu\n",
                static_cast<unsigned long long>(count), t.frames, t.pairs, t.rebuilds, t.reused,
                t.rebuilt_more, bad);
    FA_CHECK(t.pairs > 0);
    if (count >= 50) {
        for (std::size_t p = 0; p < kPatterns; ++p) FA_CHECK(t.patterns[p]);
        FA_CHECK(t.reused > 0);
        FA_CHECK(t.rebuilt_more > 0);
    }
}

FA_TEST(batch_fuzz_cutoffs_beyond_eight_widths_are_refused) {
    // The batch refuses a cutoff more than 8 cell widths long, and accepts one
    // of 7 widths on the same random cells.
    Rng rng(99);
    const std::vector<std::int32_t> kinds{0, 1};
    const std::vector<double> positions{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    for (int trial = 0; trial < 20; ++trial) {
        const Rows m = random_cell(rng, uniform(rng, 1.5, 5.0));
        const std::vector<double> cells(m.begin(), m.end());
        const double H = min_height(m);
        FA_CHECK_THROWS(neighbor_pairs_batch(kinds, {true, true, true}, {{0, 1, 9.0 * H}},
                                             positions.data(), cells.data(), 1),
                        std::invalid_argument);
        bool threw = false;
        try {
            (void)neighbor_pairs_batch(kinds, {true, true, true}, {{0, 1, 7.0 * H}},
                                       positions.data(), cells.data(), 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        FA_CHECK(!threw);
    }
}

FA_TEST_MAIN()
