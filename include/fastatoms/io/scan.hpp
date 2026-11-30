// SPDX-License-Identifier: MIT
#pragma once

/// \file scan.hpp
/// \brief Resumable frame scanner: the byte range of each frame of a trajectory,
///        found in pushes of any size.
///
/// The scanner owns the plumbing only: the types, the resumable push, the
/// cursor and the line splitting. Each format is a Machine (see the internal
/// header src/io/scan_machine.hpp) fed whole lines. The machines for the three
/// multi-frame layouts (LAMMPS dump, extended XYZ, XDATCAR) are in
/// src/io/scan_layouts.cpp; sniff() and frame_text() are there too.
///
/// Format names: "lammps-dump" (alias "dump"), "extxyz" and "xdatcar" (alias
/// "vasp-xdatcar"), the names of the spec's Row type. A named scanner reads the
/// input as that layout only: it sniffs the input by its content, as the spec's
/// driver does, and an input that sniffs as another layout (or as none) has no
/// complete frame.
///
/// Contract:
///   - Offsets are file offsets: byte 0 is the first byte of the input, a
///     leading UTF-8 BOM included. The BOM is skipped, but its bytes count.
///   - push() takes the bytes that start at cursor().offset. Bytes after the
///     last complete line are not consumed, and neither is a line a machine
///     holds for lookahead (the lines after it are not in the push yet). The
///     caller feeds them again, in front of the next bytes. Stream does that for
///     you.
///   - A line ends at LF, CRLF or a lone CR. A CR that is the last byte of a
///     push is held until the next push says whether an LF follows, unless the
///     push is final.
///   - The final push ends the input. An unterminated last line (no line end
///     after it) never completes, opens or decides a frame: it cuts the frame it
///     belongs to. The one exception: a frame it completes that is the input's
///     only frame is read. A frame still open at the end is cut: it is dropped,
///     and end() reports it. Only an input with no complete frame at all is an
///     error at the final push.
///   - The refs of any split of the input equal the refs of one push of the
///     whole input, and a scanner restored from a serialised cursor gives the
///     same refs as the unbroken run.
///   - A dump, extended XYZ or XDATCAR frame's text is its canonical text
///     (frame_text); the refs carry the header of an XDATCAR frame (see FrameRef).
///   - An error stops the scanner for good. The refs a failing push emitted
///     before the error are still appended to `out`, but the cursor is rolled
///     back to where that push started, so the caller must discard those refs
///     and resume from the last good cursor (the one saved before the push).
///     Feeding that cursor the same bytes repeats the error. The cursor that the
///     scanner reports after an error carries Cursor::kFailed; a scanner resumed
///     from it re-runs the bytes it is given and must hit the same error again.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace fastatoms::io::scan {

/// A half-open byte range [start, end) of the input.
struct Span {
    std::uint64_t start{0};
    std::uint64_t end{0};

    bool operator==(const Span&) const = default;
};

/// One complete frame. Frames are numbered from 1 in file order, and only
/// complete frames are emitted.
struct FrameRef {
    std::uint32_t number{0};     ///< 1-based frame number
    Span span{};                 ///< first byte of the first line .. after the last terminator
    double timestep{0.0};        ///< the dump's TIMESTEP, the double nearest it, when has_timestep
    bool has_timestep{false};
    /// XDATCAR: the header that governs the frame, from its title line through
    /// its counts (or species) line, terminator included. For a variable-cell
    /// frame it lies inside the span, at its start.
    Span header{};
    bool has_header{false};
    std::uint64_t first_line{0}; ///< 1-based line number of the span's first line

    bool operator==(const FrameRef&) const = default;
};

/// A framing error. `frame` is the frame it names, 0 when it names none. `line` is the
/// 1-based file line the machine decided the error on (the line it was processing when
/// it raised it), or 0 when no line decides it (no complete frame, the frame-number limit,
/// a cursor problem). The text is the same whichever way the line is known.
struct ScanError {
    std::uint32_t frame{0};
    std::string text;
    std::uint64_t line{0};

    bool operator==(const ScanError&) const = default;
};

/// The outcome of a finished scan, from Scanner::end().
struct ScanEnd {
    bool dropped_tail{false};   ///< the final push cut a frame that was open, and dropped it
    std::uint64_t frames{0};    ///< complete frames emitted, numbered 1..frames

    bool operator==(const ScanEnd&) const = default;
};

/// Where a scanner stands, as plain data. Everything it holds is an integer,
/// so it serialises to a byte layout. A cursor is untrusted input: the Scanner
/// constructor validates it.
struct Cursor {
    static constexpr std::uint32_t kVersion = 3;
    /// Size of the fixed part of to_bytes(): 4 x u32, 3 x u64, then the count of
    /// scratch words (u64). Each scratch word adds 8 bytes after it.
    static constexpr std::size_t kHeaderBytes = 48;
    /// flags: the final push has been made.
    static constexpr std::uint32_t kFinished = 1;
    /// flags: an error stopped the scanner; this is the position before the failing push.
    static constexpr std::uint32_t kFailed = 2;
    /// flags: the final push dropped a frame that was still open (kFinished is set).
    static constexpr std::uint32_t kDroppedTail = 4;
    static constexpr std::uint32_t kKnownFlags = kFinished | kFailed | kDroppedTail;

    std::uint32_t version{kVersion};
    std::uint32_t format{0};  ///< format id, see scan.cpp; 0 = none
    std::uint32_t state{0};   ///< the machine's state
    std::uint32_t flags{0};   ///< kFinished, kFailed, kDroppedTail
    std::uint64_t frames{0};  ///< frames emitted so far
    std::uint64_t offset{0};  ///< first byte not yet consumed
    std::uint64_t line{1};    ///< 1-based number of the line at `offset`
    /// The machine's integers: an open frame, its counters, a header in force.
    std::vector<std::uint64_t> scratch;

    bool operator==(const Cursor&) const = default;

    /// Little-endian: version, format, state, flags (u32 each), frames, offset,
    /// line, the scratch count (u64 each), then the scratch words (u64 each).
    [[nodiscard]] std::string to_bytes() const;

    /// Reads to_bytes() output into `out`. False, with `err` set, when the size,
    /// the scratch count or the version is wrong; `out` is then untouched. The
    /// fields are not checked here: the Scanner constructor validates them.
    [[nodiscard]] static bool from_bytes(std::string_view bytes, Cursor& out, ScanError& err);
};

namespace detail {
class Machine;
}

/// A scanner over one input, fed in pushes.
class Scanner {
public:
    /// Starts at offset 0, or resumes from `resume` (then the bytes are fed from
    /// resume->offset on).
    /// \throws FormatError for an unknown format, or a cursor that is of another
    ///         format or version, or whose fields are not a state of that format.
    explicit Scanner(std::string_view format, const Cursor* resume = nullptr);
    ~Scanner();
    Scanner(Scanner&&) noexcept;
    Scanner& operator=(Scanner&&) noexcept;
    Scanner(const Scanner&) = delete;
    Scanner& operator=(const Scanner&) = delete;

    /// Consumes the complete lines of `bytes`, which start at cursor().offset,
    /// and appends the frames they complete to `out`. `final` says no more
    /// bytes follow: an unterminated last line then counts, and a frame still
    /// open is dropped (see end()). Returns false, with `err`, on an error, and
    /// then on every later call with the same error (see the contract above).
    bool push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err);

    /// The outcome of the final push.
    /// \throws FormatError before a final push has succeeded.
    [[nodiscard]] ScanEnd end() const;

    [[nodiscard]] const Cursor& cursor() const noexcept { return cursor_; }
    [[nodiscard]] bool failed() const noexcept { return (cursor_.flags & Cursor::kFailed) != 0; }

private:
    bool advance(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err);

    std::unique_ptr<detail::Machine> machine_;
    Cursor cursor_;
    bool has_error_{false};  ///< error_ is this scanner's own error, and push repeats it
    ScanError error_;
};

/// The layout of the input, from its first bytes (the spec's "Format by
/// content"): "lammps-dump", "extxyz" or "xdatcar" when decided; "none" when the
/// input is not a multi-frame layout; "undecided" when more bytes are needed
/// (only without `final`). A BOM is skipped.
[[nodiscard]] std::string_view sniff(std::string_view bytes, bool final);

/// The canonical text of one frame (the spec's FrameTextOf): each kept line as
/// its content and one LF, UTF-8 decoded with U+FFFD for invalid bytes. `bytes`
/// is the whole input (the ref's offsets are file offsets) and `format` the
/// layout name of the frame ("lammps-dump", "extxyz" or "xdatcar", or an alias).
/// \throws FormatError for an unknown format, or a ref that is not of that layout
///         or lies outside `bytes`.
[[nodiscard]] std::string frame_text(std::string_view bytes, const FrameRef& ref, std::string_view format);

/// A Scanner that holds the bytes it has not consumed, so the caller pushes the
/// bytes that come next, not the ones from cursor().offset. A resumed Stream
/// starts with nothing held: feed it from the cursor's offset on.
class Stream {
public:
    explicit Stream(std::string_view format, const Cursor* resume = nullptr);

    bool push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err);

    [[nodiscard]] ScanEnd end() const { return scanner_.end(); }
    [[nodiscard]] const Cursor& cursor() const noexcept { return scanner_.cursor(); }
    /// The bytes after cursor().offset that were pushed but not consumed.
    [[nodiscard]] std::string_view pending() const noexcept { return pending_; }

private:
    Scanner scanner_;
    std::string pending_;
};

#ifdef FASTATOMS_SCAN_TEST_FORMAT
/// Test-only work counter: the bytes the scanner has indexed (every push that is not
/// held in Stream adds its input), since the last reset.
std::uint64_t test_scanned_bytes();
void test_reset_scanned_bytes();
#endif

}  // namespace fastatoms::io::scan
