// SPDX-License-Identifier: MIT
/// \file scan_throughput.cpp
/// \brief The C++ side of bench/scan_throughput.py: frame scanner throughput on one file.
///
///   scan_throughput <format> <file> whole|chunk <chunk-bytes>
///
/// Prints one line, "<seconds> <frames> <bytes>". `whole` pushes the mmap'd file once. `chunk` reads the file in
/// pieces of <chunk-bytes> and pushes each with the unconsumed tail carried in front of the next piece, as a streaming
/// caller does. The timing covers push() and end() (and the reads and tail copies of chunk mode). Build it with
/// -DFASTATOMS_BUILD_BENCH=ON; it is off by default.

#include <fastatoms/io/scan.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace scan = fastatoms::io::scan;

namespace {

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "scan_throughput: %s\n", what);
    std::exit(1);
}

using Clock = std::chrono::steady_clock;

struct Result {
    double seconds{0};
    std::size_t frames{0};
};

// Pushes `bytes` through `scanner`, collecting the frames into `out`. Exits on a framing error (a bench input must scan).
void push_or_die(scan::Scanner& scanner, std::string_view bytes, bool final, std::vector<scan::FrameRef>& out) {
    scan::ScanError err;
    if (!scanner.push(bytes, final, out, err)) {
        std::fprintf(stderr, "scan_throughput: frame %u: %s\n", err.frame, err.text.c_str());
        std::exit(2);
    }
}

Result run_whole(const char* format, const char* path) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) fail("cannot open the file");
    struct stat st{};
    if (::fstat(fd, &st) != 0) fail("cannot stat the file");
    const auto size = static_cast<std::size_t>(st.st_size);
    void* map = size > 0 ? ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    if (size > 0 && map == MAP_FAILED) fail("mmap failed");
    ::close(fd);

    std::vector<scan::FrameRef> out;
    scan::Scanner scanner(format);
    const std::string_view bytes(static_cast<const char*>(map), size);
    const auto t0 = Clock::now();
    push_or_die(scanner, bytes, true, out);
    (void)scanner.end();
    const auto t1 = Clock::now();
    if (size > 0) ::munmap(map, size);
    return {std::chrono::duration<double>(t1 - t0).count(), out.size()};
}

Result run_chunk(const char* format, const char* path, std::size_t chunk) {
    std::FILE* fh = std::fopen(path, "rb");
    if (fh == nullptr) fail("cannot open the file");
    if (chunk == 0) fail("chunk size must be positive");

    std::vector<scan::FrameRef> out;
    scan::Scanner scanner(format);
    std::string pending;
    std::string piece(chunk, '\0');
    const auto t0 = Clock::now();
    for (;;) {
        const std::size_t got = std::fread(piece.data(), 1, chunk, fh);
        const bool final = got == 0;
        std::string buf = pending;
        buf.append(piece.data(), got);
        const std::uint64_t base = scanner.cursor().offset;
        push_or_die(scanner, buf, final, out);
        pending = buf.substr(static_cast<std::size_t>(scanner.cursor().offset - base));
        if (final) break;
    }
    (void)scanner.end();
    const auto t1 = Clock::now();
    std::fclose(fh);
    return {std::chrono::duration<double>(t1 - t0).count(), out.size()};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: scan_throughput <format> <file> whole|chunk <chunk-bytes>\n");
        return 1;
    }
    const std::string mode = argv[3];
    const std::size_t chunk = std::strtoull(argv[4], nullptr, 10);

    Result result;
    if (mode == "whole") {
        result = run_whole(argv[1], argv[2]);
    } else if (mode == "chunk") {
        result = run_chunk(argv[1], argv[2], chunk);
    } else {
        fail("mode must be whole or chunk");
    }

    struct stat st{};
    if (::stat(argv[2], &st) != 0) fail("cannot stat the file");
    std::printf("%.9f %zu %lld\n", result.seconds, result.frames, static_cast<long long>(st.st_size));
    return 0;
}
