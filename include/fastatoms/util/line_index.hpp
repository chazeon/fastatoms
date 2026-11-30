// SPDX-License-Identifier: MIT
#pragma once

/// \file line_index.hpp
/// \brief Line offsets of a text, without copying it.
///
/// Two line rules:
///   - legacy (the default): LF ends a line, one CR before it is dropped, and
///     a lone CR is not a line end. A last line without LF is a line.
///   - scan: LF, CRLF and a lone CR end a line. A CR that is the last byte of
///     the text is pending (its LF may come in the next chunk) unless `final`.
///     An unterminated last line counts only at `final`, and then
///     unterminated_last() is true.
///
/// Line i is text[begin(i), end(i)); the next line starts at next(i). The
/// index holds offsets only, so it is valid while the text it was built from
/// is alive. A BOM is not stripped: that is the caller's business.

#include <cstddef>
#include <string_view>
#include <vector>

namespace fastatoms::util {

enum class LineRule { legacy, scan };

class LineIndex {
public:
    /// Indexes `text`. `final` only matters for LineRule::scan. With
    /// `keep_final_empty` (legacy only), a text that is empty or ends in LF also
    /// gets an empty last line, as `str.split('\n')` gives; the LAMMPS readers
    /// rely on that count.
    /// \throws std::invalid_argument for scan with keep_final_empty.
    explicit LineIndex(std::string_view text, LineRule rule = LineRule::legacy,
                       bool final = true, bool keep_final_empty = false);

    [[nodiscard]] std::size_t size() const noexcept { return spans_.size(); }
    [[nodiscard]] bool empty() const noexcept { return spans_.empty(); }

    /// Line `i` without its terminator. Requires i < size().
    [[nodiscard]] std::string_view operator[](std::size_t i) const noexcept {
        return text_.substr(spans_[i].begin, spans_[i].end - spans_[i].begin);
    }
    [[nodiscard]] std::size_t begin(std::size_t i) const noexcept { return spans_[i].begin; }
    [[nodiscard]] std::size_t end(std::size_t i) const noexcept { return spans_[i].end; }
    /// First byte after line `i`'s terminator (the text size when there is none).
    [[nodiscard]] std::size_t next(std::size_t i) const noexcept { return spans_[i].next; }

    /// The indexed text.
    [[nodiscard]] std::string_view text() const noexcept { return text_; }

    /// Scan mode: the first byte not yet in a complete line, where the next push
    /// resumes (a pending CR, or an unterminated tail, starts here). Legacy: the
    /// text size.
    [[nodiscard]] std::size_t consumed() const noexcept { return consumed_; }

    /// Scan mode, final text only: the last line is the text's unterminated tail
    /// (no LF, CR or CRLF follows it). Always false in legacy mode.
    [[nodiscard]] bool unterminated_last() const noexcept { return unterminated_last_; }

private:
    struct Span {
        std::size_t begin;
        std::size_t end;
        std::size_t next;
    };

    std::string_view text_;
    std::vector<Span> spans_;
    std::size_t consumed_{0};
    bool unterminated_last_{false};
};

}  // namespace fastatoms::util
