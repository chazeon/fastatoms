// SPDX-License-Identifier: MIT
#include "fastatoms/util/line_index.hpp"

#include <stdexcept>

namespace fastatoms::util {

LineIndex::LineIndex(std::string_view text, LineRule rule, bool final, bool keep_final_empty)
    : text_(text) {
    const std::size_t size = text.size();
    if (rule == LineRule::legacy) {
        std::size_t start = 0;
        while (start < size) {
            std::size_t stop = text.find('\n', start);
            const bool terminated = stop != std::string_view::npos;
            if (!terminated) {
                stop = size;
            }
            std::size_t end = stop;
            if (end > start && text[end - 1] == '\r') {
                --end;
            }
            spans_.push_back({start, end, terminated ? stop + 1 : size});
            start = terminated ? stop + 1 : size;
        }
        consumed_ = size;
        if (keep_final_empty && (size == 0 || text[size - 1] == '\n')) {
            spans_.push_back({size, size, size});
        }
        return;
    }

    if (keep_final_empty) {
        throw std::invalid_argument("LineIndex: keep_final_empty is for the legacy rule");
    }
    std::size_t start = 0;
    while (start < size) {
        const std::size_t stop = text.find_first_of("\r\n", start);
        if (stop == std::string_view::npos) {
            break;  // an unterminated tail counts only at `final`, below
        }
        if (text[stop] == '\n') {
            spans_.push_back({start, stop, stop + 1});
            start = stop + 1;
        } else if (stop + 1 == size) {
            if (!final) {
                break;  // the CR may be the first byte of a CRLF
            }
            spans_.push_back({start, stop, size});
            start = size;
        } else if (text[stop + 1] == '\n') {
            spans_.push_back({start, stop, stop + 2});
            start = stop + 2;
        } else {
            spans_.push_back({start, stop, stop + 1});
            start = stop + 1;
        }
    }
    if (final && start < size) {
        spans_.push_back({start, size, size});
        start = size;
        unterminated_last_ = true;
    }
    consumed_ = start;
}

}  // namespace fastatoms::util
