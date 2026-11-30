// SPDX-License-Identifier: MIT
#pragma once

/// \file scan_machine.hpp
/// \brief Internal: the per-format machine behind io::scan::Scanner.
///
/// A machine is fed complete lines, in file order, and emits frames through a
/// Sink. Its state is plain integers: save() writes it into the cursor's
/// `state` and `scratch`, load() reads it back and validates it, so a scanner
/// resumed from a cursor continues the same machine. A cursor is untrusted:
/// load() rejects any state that the machine cannot be in. Adding a format
/// means one subclass, one id and one case in make_machine (scan.cpp).

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastatoms/io/scan.hpp"

namespace fastatoms::io::scan::detail {

/// One complete line. `text` has no terminator; `start` and `end` are file
/// offsets (end is the byte after the terminator); `number` is 1-based.
struct Line {
    std::string_view text;
    std::uint64_t start{0};
    std::uint64_t end{0};
    std::uint64_t number{0};
};

/// Where a machine sends its result. The frame count lives in the cursor, so
/// numbering continues across pushes and resumes.
class Sink {
public:
    /// Frame numbers are 32-bit: the last one is 2^32 - 1.
    static constexpr std::uint64_t kMaxFrames = 0xFFFFFFFFull;

    Sink(std::vector<FrameRef>& out, std::uint64_t& frames, ScanError& error)
        : out_(out), frames_(frames), error_(error) {}

    /// Numbers the frame and appends it. False, with the error recorded, when
    /// the frame numbers are used up.
    bool frame(FrameRef ref) {
        if (frames_ >= kMaxFrames) {
            error_ = ScanError{0, "scan: more frames than 32-bit frame numbers allow"};
            return false;
        }
        ++frames_;
        ref.number = static_cast<std::uint32_t>(frames_);
        out_.push_back(ref);
        return true;
    }

    /// Records an error naming the frame being read (the next one to be
    /// completed), and returns false for the caller to return.
    bool fail(std::string text) {
        const auto frame = frames_ < kMaxFrames ? static_cast<std::uint32_t>(frames_ + 1) : 0u;
        error_ = ScanError{frame, std::move(text)};
        return false;
    }

private:
    std::vector<FrameRef>& out_;
    std::uint64_t& frames_;
    ScanError& error_;
};

class Machine {
public:
    virtual ~Machine() = default;

    /// Feeds one complete line. False after Sink::fail.
    virtual bool line(const Line& line, Sink& sink) = 0;

    /// Called once, after the final push's last line. A frame still open is
    /// dropped: `dropped_tail` is set then. False after Sink::fail.
    virtual bool finish(Sink& sink, bool& dropped_tail) = 0;

    /// Writes the machine's state into cursor.state and cursor.scratch.
    virtual void save(Cursor& cursor) const = 0;

    /// Restores the state that save() wrote. Throws FormatError, with a
    /// "scan: " message, when the cursor holds a state the machine cannot be in.
    virtual void load(const Cursor& cursor) = 0;
};

/// Format id stored in Cursor::format; 0 for an unknown format.
[[nodiscard]] std::uint32_t format_id(std::string_view format);

/// A new machine for `format`, or nullptr for an unknown format.
[[nodiscard]] std::unique_ptr<Machine> make_machine(std::string_view format);

}  // namespace fastatoms::io::scan::detail
