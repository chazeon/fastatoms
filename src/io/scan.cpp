// SPDX-License-Identifier: MIT
#include "fastatoms/io/scan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "fastatoms/io/format.hpp"
#include "fastatoms/util/line_index.hpp"
#include "scan_machine.hpp"

namespace fastatoms::io::scan {

// ---------------------------------------------------------------------------
// Cursor bytes
// ---------------------------------------------------------------------------

namespace {

constexpr std::uint32_t kLinesTestId = 1;

void put_u32(std::string& out, std::uint32_t v) {
    for (int k = 0; k < 4; ++k) {
        out.push_back(static_cast<char>((v >> (8 * k)) & 0xFFu));
    }
}

void put_u64(std::string& out, std::uint64_t v) {
    for (int k = 0; k < 8; ++k) {
        out.push_back(static_cast<char>((v >> (8 * k)) & 0xFFu));
    }
}

std::uint32_t get_u32(std::string_view in, std::size_t at) {
    std::uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        v |= static_cast<std::uint32_t>(static_cast<unsigned char>(in[at + k])) << (8 * k);
    }
    return v;
}

std::uint64_t get_u64(std::string_view in, std::size_t at) {
    std::uint64_t v = 0;
    for (int k = 0; k < 8; ++k) {
        v |= static_cast<std::uint64_t>(static_cast<unsigned char>(in[at + k])) << (8 * k);
    }
    return v;
}

}  // namespace

std::string Cursor::to_bytes() const {
    std::string out;
    out.reserve(kBytes);
    put_u32(out, version);
    put_u32(out, format);
    put_u32(out, state);
    put_u32(out, flags);
    put_u64(out, frames);
    put_u64(out, offset);
    put_u64(out, line);
    for (const std::uint64_t s : scratch) {
        put_u64(out, s);
    }
    return out;
}

bool Cursor::from_bytes(std::string_view bytes, Cursor& out, ScanError& err) {
    if (bytes.size() != kBytes) {
        err = ScanError{0, "cursor is " + std::to_string(bytes.size()) + " bytes, expected " +
                               std::to_string(kBytes)};
        return false;
    }
    const std::uint32_t ver = get_u32(bytes, 0);
    if (ver != kVersion) {
        err = ScanError{0, "cursor version " + std::to_string(ver) +
                               " is not supported (expected " + std::to_string(kVersion) + ")"};
        return false;
    }
    Cursor c;
    c.version = ver;
    c.format = get_u32(bytes, 4);
    c.state = get_u32(bytes, 8);
    c.flags = get_u32(bytes, 12);
    c.frames = get_u64(bytes, 16);
    c.offset = get_u64(bytes, 24);
    c.line = get_u64(bytes, 32);
    for (std::size_t k = 0; k < c.scratch.size(); ++k) {
        c.scratch[k] = get_u64(bytes, 40 + 8 * k);
    }
    out = c;
    return true;
}

// ---------------------------------------------------------------------------
// Machines
// ---------------------------------------------------------------------------

namespace detail {
namespace {

/// The test machine, "lines-test": a frame is the lines up to a line that is
/// exactly "---" (inclusive). A line starting with '!' is an error, and so is
/// a "---" with no lines before it, or a frame still open at the final push.
/// It exercises the plumbing (partial lines, CR, errors, cursors) without a
/// format grammar.
class LinesTest final : public Machine {
public:
    explicit LinesTest(const ScanOptions& options) : max_frame_bytes_(options.max_frame_bytes) {}

    bool line(const Line& ln, Sink& sink) override {
        const bool closes = ln.text == "---";
        if (closes && !open_) {
            return sink.fail("line " + std::to_string(ln.number) +
                             ": '---' with no lines before it");
        }
        if (!closes && !ln.text.empty() && ln.text.front() == '!') {
            return sink.fail("line " + std::to_string(ln.number) + ": bad line");
        }
        if (!open_) {
            open_ = true;
            start_ = ln.start;
            first_line_ = ln.number;
        }
        if (max_frame_bytes_ != 0 && ln.end - start_ > max_frame_bytes_) {
            return sink.fail("line " + std::to_string(ln.number) +
                             ": frame is longer than max_frame_bytes");
        }
        if (closes) {
            open_ = false;
            FrameRef ref;
            ref.span = Span{start_, ln.end};
            ref.first_line = first_line_;
            sink.frame(ref);
        }
        return true;
    }

    bool finish(Sink& sink) override {
        if (open_) {
            return sink.fail("line " + std::to_string(first_line_) +
                             ": frame is cut short, its '---' line is missing");
        }
        return true;
    }

    void save(Cursor& cursor) const override {
        cursor.state = open_ ? 1 : 0;
        cursor.scratch[0] = start_;
        cursor.scratch[1] = first_line_;
    }

    void load(const Cursor& cursor) override {
        open_ = cursor.state == 1;
        start_ = cursor.scratch[0];
        first_line_ = cursor.scratch[1];
    }

private:
    std::uint64_t max_frame_bytes_;
    bool open_{false};
    std::uint64_t start_{0};
    std::uint64_t first_line_{0};
};

}  // namespace

std::uint32_t format_id(std::string_view format) {
    return format == "lines-test" ? kLinesTestId : 0;
}

std::unique_ptr<Machine> make_machine(std::string_view format, const ScanOptions& options) {
    if (format == "lines-test") {
        return std::make_unique<LinesTest>(options);
    }
    return nullptr;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Scanner
// ---------------------------------------------------------------------------

Scanner::Scanner(std::string_view format, ScanOptions options, const Cursor* resume)
    : machine_(detail::make_machine(format, options)) {
    if (!machine_) {
        throw FormatError("scan: unknown format '" + std::string(format) + "'");
    }
    const std::uint32_t id = detail::format_id(format);
    if (resume == nullptr) {
        cursor_.format = id;
        return;
    }
    if (resume->version != Cursor::kVersion) {
        throw FormatError("scan: cursor version " + std::to_string(resume->version) +
                          " is not supported");
    }
    if (resume->format != id) {
        throw FormatError("scan: the cursor is for another format than '" + std::string(format) +
                          "'");
    }
    if ((resume->flags & ~Cursor::kFinished) != 0) {
        throw FormatError("scan: the cursor has unknown flags");
    }
    cursor_ = *resume;
    machine_->load(cursor_);
}

Scanner::~Scanner() = default;
Scanner::Scanner(Scanner&&) noexcept = default;
Scanner& Scanner::operator=(Scanner&&) noexcept = default;

bool Scanner::push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err) {
    const auto stop = [this, &err]() {
        failed_ = true;
        err = error_;
        return false;
    };
    if (failed_) {
        err = error_;
        return false;
    }
    if ((cursor_.flags & Cursor::kFinished) != 0) {
        error_ = ScanError{0, "push after the final push"};
        return stop();
    }

    // A leading UTF-8 BOM is skipped, and its bytes still count. A BOM that
    // might be complete in the next push waits for it.
    if (cursor_.offset == 0) {
        constexpr std::string_view kBom = "\xEF\xBB\xBF";
        const std::size_t n = std::min(bytes.size(), kBom.size());
        if (bytes.substr(0, n) == kBom.substr(0, n)) {
            if (n < kBom.size()) {
                if (!final) {
                    return true;
                }
            } else {
                bytes.remove_prefix(kBom.size());
                cursor_.offset = kBom.size();
            }
        }
    }

    const std::uint64_t base = cursor_.offset;
    const util::LineIndex lines(bytes, util::LineRule::scan, final);
    detail::Sink sink(out, cursor_.frames, error_);
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const detail::Line line{lines[i], base + lines.begin(i), base + lines.next(i),
                                cursor_.line + i};
        if (!machine_->line(line, sink)) {
            return stop();
        }
    }
    cursor_.line += lines.size();
    cursor_.offset = base + lines.consumed();
    if (final) {
        if (!machine_->finish(sink)) {
            return stop();
        }
        cursor_.flags |= Cursor::kFinished;
    }
    machine_->save(cursor_);
    return true;
}

// ---------------------------------------------------------------------------
// Stream
// ---------------------------------------------------------------------------

Stream::Stream(std::string_view format, ScanOptions options, const Cursor* resume)
    : scanner_(format, options, resume) {}

bool Stream::push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err) {
    std::string joined;
    std::string_view input = bytes;
    if (!pending_.empty()) {
        joined.reserve(pending_.size() + bytes.size());
        joined.append(pending_).append(bytes);
        input = joined;
    }
    const std::uint64_t before = scanner_.cursor().offset;
    const bool ok = scanner_.push(input, final, out, err);
    if (ok) {
        pending_.assign(input.substr(static_cast<std::size_t>(scanner_.cursor().offset - before)));
    }
    return ok;
}

}  // namespace fastatoms::io::scan
