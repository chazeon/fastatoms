// SPDX-License-Identifier: MIT
#include "framing.hpp"

#include <string>
#include <vector>

namespace fastatoms::io::detail {

namespace {

/// The number of line ends in `text` (LF, CRLF, a lone CR): the 1-based number of
/// the line that ends last in `text`.
std::uint64_t line_ends(std::string_view text) noexcept {
    std::uint64_t n = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\n' || (text[i] == '\r' && (i + 1 == text.size() || text[i + 1] != '\n'))) {
            ++n;
        }
    }
    return n;
}

/// The file line at which the scanner decided the error `message`, or 0 when it
/// cannot be placed. The scanner's decisions for a prefix pushed as final are the
/// decisions of the whole input for every line in the prefix (only the end differs),
/// so a prefix gives `message` exactly when it reaches the deciding line, and the
/// shortest such prefix ends at that line. Only the error path pays for this search.
std::uint64_t error_line(std::string_view text, std::string_view layout,
                         const std::string& message) {
    const auto decided_within = [&](std::size_t length) {
        scan::Scanner scanner{std::string(layout)};
        std::vector<scan::FrameRef> refs;
        scan::ScanError error;
        return !scanner.push(text.substr(0, length), true, refs, error) && error.text == message;
    };
    if (!decided_within(text.size())) {
        return 0;
    }
    std::size_t lo = 0;
    std::size_t hi = text.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (decided_within(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    // The deciding line ends at byte hi-1 (its terminator), or is the unterminated tail.
    const bool terminated = hi > 0 && (text[hi - 1] == '\n' || text[hi - 1] == '\r');
    return line_ends(text.substr(0, hi)) + (terminated || hi == 0 ? 0 : 1);
}

}  // namespace

Framing scan_frames(std::string_view text, std::string_view layout, std::string_view prefix) {
    scan::Scanner scanner{std::string(layout)};
    Framing framed;
    scan::ScanError error;
    if (!scanner.push(text, true, framed.refs, error)) {
        const std::uint64_t line = error_line(text, layout, error.text);
        const std::string where = line == 0 ? std::string() : "line " + std::to_string(line) + ": ";
        throw FormatError(std::string(prefix) + where + error.text);
    }
    framed.dropped_tail = scanner.end().dropped_tail;
    return framed;
}

std::size_t resolve_index(std::size_t count, std::int64_t index) {
    const auto n = static_cast<std::int64_t>(count);
    const std::int64_t k = index < 0 ? n + index : index;
    if (k < 0 || k >= n) {
        throw FormatError("frame index " + std::to_string(index) + " is out of range for " +
                          std::to_string(n) + " frames");
    }
    return static_cast<std::size_t>(k);
}

std::string_view span_text(std::string_view text, const scan::Span& span) {
    if (span.start > span.end || span.end > text.size()) {
        throw FormatError("frame span [" + std::to_string(span.start) + ", " +
                          std::to_string(span.end) + ") lies outside the input");
    }
    return text.substr(static_cast<std::size_t>(span.start),
                       static_cast<std::size_t>(span.end - span.start));
}

}  // namespace fastatoms::io::detail
