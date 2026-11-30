// SPDX-License-Identifier: MIT
#pragma once

/// \file scan.hpp
/// \brief Resumable frame scanner: the byte range of each frame of a trajectory,
///        found in pushes of any size.
///
/// The scanner owns the plumbing only: the types, the resumable push, the
/// cursor and the line splitting. Each format is a Machine (see the internal
/// header src/io/scan_machine.hpp) fed whole lines. The machines that find
/// LAMMPS dump, extended XYZ and XDATCAR frames are not in this file yet.
///
/// Contract:
///   - Offsets are file offsets: byte 0 is the first byte of the input, a
///     leading UTF-8 BOM included. The BOM is skipped, but its bytes count.
///   - push() takes the bytes that start at cursor().offset. Bytes after the
///     last complete line are not consumed; the caller feeds them again, in
///     front of the next bytes. Stream does that for you.
///   - A line ends at LF, CRLF or a lone CR. A CR that is the last byte of a
///     push is held until the next push says whether an LF follows, unless the
///     push is final.
///   - The refs of any split of the input equal the refs of one push of the
///     whole input, and a scanner restored from a serialised cursor gives the
///     same refs as the unbroken run.
///   - An error stops the scanner for good. Refs already produced by the same
///     push are kept in `out`.

#include <array>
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
    std::int64_t timestep{0};    ///< the dump's TIMESTEP, when has_timestep
    bool has_timestep{false};
    Span header{};               ///< xdatcar: the header that governs the frame, when has_header
    bool has_header{false};
    std::uint64_t first_line{0}; ///< 1-based line number of the span's first line

    bool operator==(const FrameRef&) const = default;
};

/// A framing error. `frame` is the frame it names, 0 when it names none.
struct ScanError {
    std::uint32_t frame{0};
    std::string text;

    bool operator==(const ScanError&) const = default;
};

struct ScanOptions {
    /// A frame longer than this many bytes is an error. 0 = no limit.
    std::uint64_t max_frame_bytes{0};
};

/// Where a scanner stands, as plain data. Everything it holds is an integer,
/// so it serialises to a fixed byte layout.
struct Cursor {
    static constexpr std::uint32_t kVersion = 1;
    /// Size of to_bytes(): 4 x u32, 3 x u64, 4 x u64 of machine scratch.
    static constexpr std::size_t kBytes = 72;
    /// flags: the final push has been made.
    static constexpr std::uint32_t kFinished = 1;

    std::uint32_t version{kVersion};
    std::uint32_t format{0};  ///< format id, see scan.cpp; 0 = none
    std::uint32_t state{0};   ///< the machine's state
    std::uint32_t flags{0};   ///< kFinished, ...
    std::uint64_t frames{0};  ///< frames emitted so far, cut ones included
    std::uint64_t offset{0};  ///< first byte not yet consumed
    std::uint64_t line{1};    ///< 1-based number of the line at `offset`
    std::array<std::uint64_t, 4> scratch{};  ///< the machine's integers

    bool operator==(const Cursor&) const = default;

    /// Little-endian, kBytes long: version, format, state, flags (u32 each),
    /// frames, offset, line (u64 each), then scratch[0..3] (u64 each).
    [[nodiscard]] std::string to_bytes() const;

    /// Reads to_bytes() output into `out`. False, with `err` set, when the size
    /// or the version is wrong; `out` is then untouched.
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
    /// \throws FormatError for an unknown format, or a cursor of another format or version.
    explicit Scanner(std::string_view format, ScanOptions options = {},
                     const Cursor* resume = nullptr);
    ~Scanner();
    Scanner(Scanner&&) noexcept;
    Scanner& operator=(Scanner&&) noexcept;
    Scanner(const Scanner&) = delete;
    Scanner& operator=(const Scanner&) = delete;

    /// Consumes the complete lines of `bytes`, which start at cursor().offset,
    /// and appends the frames they complete to `out`. `final` says no more
    /// bytes follow: an unterminated last line then counts, and a frame still
    /// open is an error. Returns false, with `err`, on an error, and then on
    /// every later call with the same error.
    bool push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err);

    [[nodiscard]] const Cursor& cursor() const noexcept { return cursor_; }
    [[nodiscard]] bool failed() const noexcept { return failed_; }

private:
    std::unique_ptr<detail::Machine> machine_;
    Cursor cursor_;
    bool failed_{false};
    ScanError error_;
};

/// A Scanner that holds the bytes it has not consumed, so the caller pushes the
/// bytes that come next, not the ones from cursor().offset. A resumed Stream
/// starts with nothing held: feed it from the cursor's offset on.
class Stream {
public:
    explicit Stream(std::string_view format, ScanOptions options = {},
                    const Cursor* resume = nullptr);

    bool push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err);

    [[nodiscard]] const Cursor& cursor() const noexcept { return scanner_.cursor(); }
    /// The bytes after cursor().offset that were pushed but not consumed.
    [[nodiscard]] std::string_view pending() const noexcept { return pending_; }

private:
    Scanner scanner_;
    std::string pending_;
};

}  // namespace fastatoms::io::scan
