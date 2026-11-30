// SPDX-License-Identifier: MIT
#include "framing.hpp"

#include <string>

namespace fastatoms::io::detail {

Framing scan_frames(std::string_view text, std::string_view layout, std::string_view prefix) {
    scan::Scanner scanner{std::string(layout)};
    Framing framed;
    scan::ScanError error;
    if (!scanner.push(text, true, framed.refs, error)) {
        throw FormatError(std::string(prefix) + error.text);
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
