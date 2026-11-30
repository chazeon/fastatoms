// SPDX-License-Identifier: MIT
#pragma once

/// \file scan_machine.hpp
/// \brief Internal: the per-format machine behind io::scan::Scanner.
///
/// A machine is fed lines, in file order, and emits frames through a Sink. Its
/// state is plain integers: save() writes it into the cursor's `state` and
/// `scratch`, load() reads it back and validates it, so a scanner resumed from a
/// cursor continues the same machine. A cursor is untrusted: load() rejects any
/// state that the machine cannot be in. Adding a format means one subclass, one
/// id and one case in make_machine (scan.cpp).
///
/// Three rules shape a machine:
///   - A line is decided by the lines after it only when it needs them. The
///     machine asks the Sink for them (Sink::ahead) and, when this push does
///     not hold them yet, returns Step::held: the line is then fed again, first,
///     in the next push (or after a resume), so a held line must change nothing.
///   - The unterminated last line of the final push (T1) is never a complete
///     line: it goes to tail(), which may only cut or, for the file's only frame,
///     complete a frame.
///   - An error is recorded with Sink::fail, which returns Step::failed, or
///     thrown as a ScanFault from inside a layout's machine (Scanner::push
///     catches it and reports the same error).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastatoms/io/scan.hpp"
#include "fastatoms/util/line_index.hpp"

namespace fastatoms::io::scan::detail {

/// One line of the input. `text` has no terminator; `start` and `end` are file
/// offsets (end is the byte after the terminator); `number` is 1-based.
/// `terminated` is false only for the unterminated last line of the final push.
struct Line {
    std::string_view text;
    std::uint64_t start{0};
    std::uint64_t end{0};
    std::uint64_t number{0};
    bool terminated{true};
};

/// A framing error thrown from inside a machine. Scanner::push catches it and
/// reports `error`, so a layout can raise an error from deep in its state change.
struct ScanFault {
    ScanError error;
};

/// What a machine did with a line.
enum class Step : std::uint8_t {
    consumed,  ///< the line is decided; the machine's state has moved past it
    held,      ///< the line is not decided: state unchanged, and the line is fed again later
    failed,    ///< an error was recorded with Sink::fail
};

/// The lines of one push and where the frames go. The frame count lives in the
/// cursor, so numbering continues across pushes and resumes.
class Sink {
public:
    /// Frame numbers are 32-bit: the last one is 2^32 - 1.
    static constexpr std::uint64_t kMaxFrames = 0xFFFFFFFFull;

    /// `lines` indexes the bytes that start at file offset `base`; its first line
    /// is numbered `first_number`. `final` is set for the final push.
    Sink(std::vector<FrameRef>& out, std::uint64_t& frames, ScanError& error,
         const util::LineIndex& lines, std::uint64_t base, std::uint64_t first_number, bool final)
        : out_(out), frames_(frames), error_(error), lines_(lines), base_(base),
          first_number_(first_number), final_(final) {}

    /// Makes line `index` of this push the current line.
    void seek(std::size_t index) noexcept { at_ = index; }

    /// Line `index` of this push.
    [[nodiscard]] Line line(std::size_t index) const {
        Line ln;
        ln.text = lines_[index];
        ln.start = base_ + lines_.begin(index);
        ln.end = base_ + lines_.next(index);
        ln.number = first_number_ + index;
        ln.terminated = !(lines_.unterminated_last() && index + 1 == lines_.size());
        return ln;
    }

    /// The line `k` after the current one (k >= 1), if this push holds it. False
    /// when the line is in a later push, or when the input ends before it (at the
    /// final push only).
    [[nodiscard]] bool ahead(std::size_t k, Line& out) const {
        if (at_ + k >= lines_.size()) {
            return false;
        }
        out = line(at_ + k);
        return true;
    }

    /// The current line (the one seek() made current).
    [[nodiscard]] Line current() const { return line(at_); }

    /// True in the final push: no bytes follow this one.
    [[nodiscard]] bool final() const noexcept { return final_; }

    /// True when no frame has been emitted yet, so a frame that is completed now
    /// is the file's only frame (T1: an unterminated last line may complete it).
    [[nodiscard]] bool first_frame() const noexcept { return frames_ == 0; }

    /// Numbers the frame and appends it. Step::failed, with the error recorded,
    /// when the frame numbers are used up.
    Step frame(FrameRef ref) {
        if (frames_ >= kMaxFrames) {
            error_ = ScanError{0, "scan: more frames than 32-bit frame numbers allow"};
            return Step::failed;
        }
        ++frames_;
        ref.number = static_cast<std::uint32_t>(frames_);
        out_.push_back(ref);
        return Step::consumed;
    }

    /// The error the last failed frame() or fail() recorded.
    [[nodiscard]] const ScanError& error() const noexcept { return error_; }

    /// Records an error naming the frame being read (the next one to be
    /// completed), and returns Step::failed for the caller to return.
    Step fail(std::string text) {
        const auto frame = frames_ < kMaxFrames ? static_cast<std::uint32_t>(frames_ + 1) : 0u;
        error_ = ScanError{frame, std::move(text)};
        return Step::failed;
    }

private:
    std::vector<FrameRef>& out_;
    std::uint64_t& frames_;
    ScanError& error_;
    const util::LineIndex& lines_;
    std::uint64_t base_;
    std::uint64_t first_number_;
    bool final_;
    std::size_t at_{0};
};

class Machine {
public:
    virtual ~Machine() = default;

    /// Feeds one terminated line, the current line of `sink`. Returns Step::held
    /// when the line needs lines after it that this push does not hold (see the
    /// header comment); the machine must then have changed nothing.
    virtual Step line(const Line& line, Sink& sink) = 0;

    /// Feeds the unterminated last line of the final push (T1). The default sets
    /// `cut`, which drops the frame the line belongs to (droppedTail): the line
    /// never completes, opens or decides anything. A machine overrides this to be
    /// exact about the frame: it may complete a frame with the line only when
    /// sink.first_frame() (the file's only frame, T1), and then it emits it and
    /// `cut` stays false. Otherwise it leaves the frame open and sets `cut`.
    /// Never returns Step::held.
    virtual Step tail(const Line& line, Sink& sink, bool& cut);

    /// Called once, after the final push's last line (and its tail). A frame
    /// still open is dropped: `dropped_tail` is set then.
    virtual Step finish(Sink& sink, bool& dropped_tail) = 0;

    /// Writes the machine's state into cursor.state and cursor.scratch.
    virtual void save(Cursor& cursor) const = 0;

    /// Restores the state that save() wrote. Throws FormatError, with a
    /// "scan: " message, when the cursor holds a state the machine cannot be in.
    virtual void load(const Cursor& cursor) = 0;
};

inline Step Machine::tail(const Line& /*line*/, Sink& /*sink*/, bool& cut) {
    cut = true;
    return Step::consumed;
}

/// The three multi-frame layouts (the spec's Row type). Each is a machine in
/// src/io/scan_layouts.cpp.
enum class Row : std::uint8_t { lammps_dump, extxyz, xdatcar };

/// A new machine for a layout. It sniffs its input first and is a "no complete
/// frame" machine for an input of another layout.
[[nodiscard]] std::unique_ptr<Machine> make_row_machine(Row row);

/// Format id stored in Cursor::format; 0 for an unknown format.
[[nodiscard]] std::uint32_t format_id(std::string_view format);

/// A new machine for `format`, or nullptr for an unknown format.
[[nodiscard]] std::unique_ptr<Machine> make_machine(std::string_view format);

}  // namespace fastatoms::io::scan::detail
