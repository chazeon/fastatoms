// SPDX-License-Identifier: MIT
#include "fastatoms/io/scan.hpp"

#include <algorithm>
#include <array>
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

namespace {
/// The most input bytes one line index covers (see Scanner::advance). A line index costs 24 bytes
/// a line, so a window keeps the index to a bounded size however large the push is.
constexpr std::size_t kWindowBytes = std::size_t{1} << 16;
}  // namespace

#ifdef FASTATOMS_SCAN_TEST_FORMAT
namespace {
std::uint64_t scanned_bytes_count = 0;
}  // namespace

std::uint64_t test_scanned_bytes() { return scanned_bytes_count; }
void test_reset_scanned_bytes() { scanned_bytes_count = 0; }
#endif

// ---------------------------------------------------------------------------
// Cursor bytes
// ---------------------------------------------------------------------------

namespace {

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
    out.reserve(kHeaderBytes + 8 * scratch.size());
    put_u32(out, version);
    put_u32(out, format);
    put_u32(out, state);
    put_u32(out, flags);
    put_u64(out, frames);
    put_u64(out, offset);
    put_u64(out, line);
    put_u64(out, scratch.size());
    for (const std::uint64_t s : scratch) {
        put_u64(out, s);
    }
    return out;
}

bool Cursor::from_bytes(std::string_view bytes, Cursor& out, ScanError& err) {
    if (bytes.size() < kHeaderBytes) {
        err = ScanError{0, "cursor is " + std::to_string(bytes.size()) + " bytes, shorter than its " +
                               std::to_string(kHeaderBytes) + "-byte header"};
        return false;
    }
    const std::uint32_t ver = get_u32(bytes, 0);
    if (ver != kVersion) {
        err = ScanError{0, "cursor version " + std::to_string(ver) +
                               " is not supported (expected " + std::to_string(kVersion) + ")"};
        return false;
    }
    const std::size_t words_bytes = bytes.size() - kHeaderBytes;
    const std::uint64_t words = get_u64(bytes, 40);
    if (words_bytes % 8 != 0 || words != words_bytes / 8) {
        err = ScanError{0, "cursor is " + std::to_string(bytes.size()) +
                               " bytes, which does not hold the " + std::to_string(words) +
                               " scratch words it names"};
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
    c.scratch.resize(static_cast<std::size_t>(words));
    for (std::size_t k = 0; k < c.scratch.size(); ++k) {
        c.scratch[k] = get_u64(bytes, kHeaderBytes + 8 * k);
    }
    out = c;
    return true;
}

// ---------------------------------------------------------------------------
// Machines
// ---------------------------------------------------------------------------

namespace detail {

#ifdef FASTATOMS_SCAN_TEST_FORMAT
namespace {

constexpr std::uint32_t kLinesTestId = 1;

/// The test machine, "lines-test": a frame is the lines up to a line that is
/// exactly "---" (inclusive). A line starting with '!' is an error, and so is
/// a "---" with no lines before it. A frame still open at the final push is
/// dropped. Two test-only rules exercise the plumbing: a "..." line is held
/// until the line after it is in the window (or the input ends), and an
/// unterminated last line never closes a frame, except that a "---" closes the
/// file's only frame (T1). Built only with FASTATOMS_SCAN_TEST_FORMAT.
class LinesTest final : public Machine {
public:
    Step line(const Line& ln, Sink& sink) override {
        if (ln.text == "...") {
            Line next;
            if (!sink.final() && !sink.ahead(1, next)) {
                return Step::held;  // the next line decides it
            }
        }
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
        if (closes) {
            open_ = false;
            return sink.frame(frame_ending_at(ln));
        }
        return Step::consumed;
    }

    Step tail(const Line& ln, Sink& sink, bool& cut) override {
        if (open_ && ln.text == "---" && sink.first_frame()) {
            open_ = false;
            return sink.frame(frame_ending_at(ln));
        }
        cut = true;  // the open frame, or the frame this line would start, is cut
        return Step::consumed;
    }

    Step finish(Sink& /*sink*/, bool& dropped_tail) override {
        dropped_tail = open_;
        open_ = false;
        return Step::consumed;
    }

    void save(Cursor& cursor) const override {
        cursor.state = open_ ? 1 : 0;
        cursor.scratch = open_ ? std::vector<std::uint64_t>{start_, first_line_, 0, 0}
                               : std::vector<std::uint64_t>{0, 0, 0, 0};
    }

    void load(const Cursor& cursor) override {
        const auto reject = [](const char* why) {
            throw FormatError(std::string("scan: the cursor is not a lines-test state: ") + why);
        };
        if (cursor.state > 1) {
            reject("the state is neither 0 nor 1");
        }
        if (cursor.scratch.size() != 4) {
            reject("the scratch is not four words");
        }
        if (cursor.state == 0) {
            if (cursor.scratch != std::vector<std::uint64_t>{0, 0, 0, 0}) {
                reject("a closed frame has scratch values");
            }
            open_ = false;
            start_ = 0;
            first_line_ = 0;
            return;
        }
        if ((cursor.flags & Cursor::kFinished) != 0) {
            reject("a finished scan has no open frame");
        }
        if (cursor.scratch[2] != 0 || cursor.scratch[3] != 0) {
            reject("unused scratch values are not zero");
        }
        const std::uint64_t start = cursor.scratch[0];
        const std::uint64_t first_line = cursor.scratch[1];
        if (first_line < 1 || first_line > cursor.line) {
            reject("the open frame starts on a line that is not consumed");
        }
        if (start > cursor.offset) {
            reject("the open frame starts after the offset");
        }
        open_ = true;
        start_ = start;
        first_line_ = first_line;
    }

private:
    /// The open frame, ending after `ln`.
    FrameRef frame_ending_at(const Line& ln) const {
        FrameRef ref;
        ref.span = Span{start_, ln.end};
        ref.first_line = first_line_;
        return ref;
    }

    bool open_{false};
    std::uint64_t start_{0};
    std::uint64_t first_line_{0};
};

}  // namespace
#endif  // FASTATOMS_SCAN_TEST_FORMAT

// The ids of the layouts are the Row values plus this offset (1 is the test machine).
constexpr std::uint32_t kLayoutIdBase = 2;

std::uint32_t format_id([[maybe_unused]] std::string_view format) {
#ifdef FASTATOMS_SCAN_TEST_FORMAT
    if (format == "lines-test") {
        return kLinesTestId;
    }
#endif
    if (format == "lammps-dump" || format == "dump") {
        return kLayoutIdBase + static_cast<std::uint32_t>(Row::lammps_dump);
    }
    if (format == "extxyz") {
        return kLayoutIdBase + static_cast<std::uint32_t>(Row::extxyz);
    }
    if (format == "xdatcar" || format == "vasp-xdatcar") {
        return kLayoutIdBase + static_cast<std::uint32_t>(Row::xdatcar);
    }
    return 0;
}

std::unique_ptr<Machine> make_machine(std::string_view format) {
    const std::uint32_t id = format_id(format);
#ifdef FASTATOMS_SCAN_TEST_FORMAT
    if (id == kLinesTestId) {
        return std::make_unique<LinesTest>();
    }
#endif
    if (id >= kLayoutIdBase) {
        return make_row_machine(static_cast<Row>(id - kLayoutIdBase));
    }
    return nullptr;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Scanner
// ---------------------------------------------------------------------------

Scanner::Scanner(std::string_view format, const Cursor* resume)
    : machine_(detail::make_machine(format)) {
    if (!machine_) {
        throw FormatError("scan: unknown format '" + std::string(format) + "'");
    }
    const std::uint32_t id = detail::format_id(format);
    cursor_.format = id;
    if (resume == nullptr) {
        machine_->save(cursor_);  // the start state, as the machine writes it
        return;
    }
    // The cursor is untrusted: every field is checked before it is used.
    const Cursor& c = *resume;
    if (c.version != Cursor::kVersion) {
        throw FormatError("scan: cursor version " + std::to_string(c.version) +
                          " is not supported");
    }
    if (c.format != id) {
        throw FormatError("scan: the cursor is for another format than '" + std::string(format) +
                          "'");
    }
    if ((c.flags & ~Cursor::kKnownFlags) != 0) {
        throw FormatError("scan: the cursor has unknown flags");
    }
    if ((c.flags & Cursor::kFinished) != 0 && (c.flags & Cursor::kFailed) != 0) {
        throw FormatError("scan: the cursor is both finished and failed");
    }
    if ((c.flags & Cursor::kDroppedTail) != 0 && (c.flags & Cursor::kFinished) == 0) {
        throw FormatError("scan: the cursor has a dropped tail but no final push");
    }
    if (c.frames > detail::Sink::kMaxFrames) {
        throw FormatError("scan: the cursor counts more frames than 32-bit frame numbers allow");
    }
    if (c.line == 0) {
        throw FormatError("scan: the cursor's line is 0; lines are numbered from 1");
    }
    cursor_ = c;
    machine_->load(cursor_);  // validates the machine's state and scratch
}

Scanner::~Scanner() = default;
Scanner::Scanner(Scanner&&) noexcept = default;
Scanner& Scanner::operator=(Scanner&&) noexcept = default;

bool Scanner::push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err) {
    if (has_error_) {
        err = error_;
        return false;
    }
    // A scanner resumed from a failed cursor has no error of its own: it re-runs
    // the bytes, and must hit the failing push again to stop with that error.
    const bool resumed_failed = failed();
    const Cursor start = cursor_;
    const std::size_t mark = out.size();
    cursor_.flags &= ~Cursor::kFailed;

    ScanError e;
    bool ok = advance(bytes, final, out, e);
    if (ok && resumed_failed) {
        out.resize(mark);
        const std::uint32_t frame =
            start.frames < detail::Sink::kMaxFrames ? static_cast<std::uint32_t>(start.frames + 1)
                                                    : 0u;
        e = ScanError{frame,
                      "scan: the cursor was saved after an error, and these bytes do not repeat "
                      "it; resume from the last cursor saved before the error"};
        ok = false;
    }
    if (ok) {
        return true;
    }
    // Roll back: the cursor, and the machine's state with it, go to where this
    // push started. Refs the push emitted before the error stay in `out`.
    cursor_ = start;
    cursor_.flags |= Cursor::kFailed;
    machine_->load(cursor_);
    has_error_ = true;
    error_ = e;
    err = e;
    return false;
}

bool Scanner::advance(std::string_view bytes, bool final, std::vector<FrameRef>& out,
                      ScanError& err) {
#ifdef FASTATOMS_SCAN_TEST_FORMAT
    scanned_bytes_count += bytes.size();
#endif
    if ((cursor_.flags & Cursor::kFinished) != 0) {
        err = ScanError{0, "scan: push after the final push"};
        return false;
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

    // Decided 27: a blank (spaces and tabs only) unterminated last line of the final push is no line.
    // The input ends at its last line end: every machine judges the lines before it as at a clean end,
    // and the blank bytes change nothing. A split or resumed input gives the same result, because the
    // blank bytes are held until this final push, which sees all of them.
    if (final) {
        std::size_t end = bytes.size();
        while (end > 0 && (bytes[end - 1] == ' ' || bytes[end - 1] == '\t')) {
            --end;
        }
        const bool at_line_start = end == 0 || bytes[end - 1] == '\n' || bytes[end - 1] == '\r';
        if (end < bytes.size() && at_line_start) {
            bytes = bytes.substr(0, end);
        }
    }

    // The push is indexed in windows of at most kWindowBytes, so the line index holds one window's
    // lines, not the push's. A window that is not the last is not final: its unterminated tail (and
    // a CR at its end) is left to the next window, exactly as a split push leaves it. A window that
    // decides no line (one line is longer than the window, or the first line is held) is retried
    // with a doubled window. The lines a machine sees are those of one push, and a window that is
    // not last reports final = false to its machine, as a split push does.
    // The 1-based line the machine is deciding, for the error it raises (0 outside a line).
    std::uint64_t at_line = 0;
    try {
        std::size_t pos = 0;
        std::size_t window = kWindowBytes;
        bool cut = false;
        for (;;) {
            const std::string_view rest = bytes.substr(pos);
            const bool last = rest.size() <= window;
            const std::string_view part = last ? rest : rest.substr(0, window);
            const bool part_final = final && last;
            const std::uint64_t base = cursor_.offset;
            const util::LineIndex lines(part, util::LineRule::scan, part_final);
            detail::Sink sink(out, cursor_.frames, err, lines, base, cursor_.line, part_final);
            const std::size_t count = lines.size();
            // Only the final window can end on an unterminated line (T1); it is fed to tail().
            const std::size_t terminated = lines.unterminated_last() ? count - 1 : count;

            // Lines are decided in order. A held line stops the window: it and the lines after it
            // are fed again, in the next window or the next push.
            std::size_t done = 0;
            for (; done < terminated; ++done) {
                sink.seek(done);
                at_line = cursor_.line + done;
                const detail::Step step = machine_->line(sink.line(done), sink);
                if (step == detail::Step::failed) {
                    err.line = at_line;
                    return false;
                }
                if (step == detail::Step::held) {
                    if (part_final) {
                        sink.fail("scan: internal: a machine held a line of the final push");
                        return false;
                    }
                    break;
                }
            }
            if (done == terminated && lines.unterminated_last()) {
                sink.seek(done);
                at_line = cursor_.line + done;
                if (machine_->tail(sink.line(done), sink, cut) == detail::Step::failed) {
                    err.line = at_line;
                    return false;
                }
                ++done;
            }

            cursor_.line += done;
            cursor_.offset = done < count ? base + lines.begin(done) : base + lines.consumed();
            if (last) {
                if (final) {
                    bool dropped_tail = false;
                    at_line = 0;  // the end of the input decides no line
                    if (machine_->finish(sink, dropped_tail) == detail::Step::failed) {
                        return false;
                    }
                    if (cursor_.frames == 0) {
                        err = ScanError{0, "no complete frame"};
                        return false;
                    }
                    if (dropped_tail || cut) {
                        cursor_.flags |= Cursor::kDroppedTail;
                    }
                    cursor_.flags |= Cursor::kFinished;
                }
                break;
            }
            if (cursor_.offset == base) {
                window *= 2;  // nothing decided in this window: a longer one is needed
            } else {
                pos += static_cast<std::size_t>(cursor_.offset - base);
            }
        }
        machine_->save(cursor_);
        return true;
    } catch (const detail::ScanFault& fault) {
        err = fault.error;
        err.line = at_line;
        return false;
    }
}

ScanEnd Scanner::end() const {
    if ((cursor_.flags & Cursor::kFinished) == 0) {
        throw FormatError("scan: end() before the final push");
    }
    return ScanEnd{(cursor_.flags & Cursor::kDroppedTail) != 0, cursor_.frames};
}

// ---------------------------------------------------------------------------
// Stream
// ---------------------------------------------------------------------------

Stream::Stream(std::string_view format, const Cursor* resume) : scanner_(format, resume) {}

bool Stream::push(std::string_view bytes, bool final, std::vector<FrameRef>& out, ScanError& err) {
    // Bytes without a line end only extend the unterminated tail, or a held line
    // (one that waits for the line after it). A non-final push never reads an
    // unterminated tail, so the scanner would decide the same lines again and
    // leave the same cursor: the bytes are only held. The exception is a pending
    // CR, whose line end the next byte decides. Without this, every small push
    // rescans the whole held window, and a long line in small pushes would cost
    // quadratic work.
    const Cursor& c = scanner_.cursor();
    const bool can_hold = !final && !scanner_.failed() && (c.flags & Cursor::kFinished) == 0;
    const bool pending_cr = !pending_.empty() && pending_.back() == '\r';
    if (can_hold && !pending_cr && bytes.find_first_of("\r\n") == std::string_view::npos) {
        pending_.append(bytes);
        return true;
    }

    const std::uint64_t before = c.offset;
    if (pending_.empty()) {
        // Nothing is held, so the input is read in place (no copy of it): only the unconsumed
        // tail is kept.
        if (!scanner_.push(bytes, final, out, err)) {
            return false;
        }
        pending_.assign(bytes.substr(static_cast<std::size_t>(scanner_.cursor().offset - before)));
        return true;
    }
    const std::size_t held = pending_.size();
    pending_.append(bytes);
    if (!scanner_.push(pending_, final, out, err)) {
        pending_.resize(held);
        return false;
    }
    pending_.erase(0, static_cast<std::size_t>(scanner_.cursor().offset - before));
    return true;
}

}  // namespace fastatoms::io::scan
