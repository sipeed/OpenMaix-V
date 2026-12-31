// Shared part: one device buffer, one compiled graph, one synchronous call. Public engine API only.
#pragma once
#include <maix_engine_api.h>
#include <maix_sys_api.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>
static double us() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
#ifndef CHECK
#define CHECK(x, ...)                             \
    do {                                          \
        if (!(x)) {                               \
            fprintf(stderr, "FAIL " __VA_ARGS__); \
            fputc('\n', stderr);                  \
            exit(1);                              \
        }                                         \
    } while (0)
#endif
// A stop request (SIGTERM, SIGINT, SIGHUP) that arrives during a call of the NPU can be held back until the call has
// returned, but never longer than NPU_SIGNAL_GRACE_MS milliseconds. Without that variable nothing changes.
// SIGKILL is never held back, so whoever supervises the program can always end it.
static std::atomic<bool> in_call{false};
static long grace_ms = 0;
static sigset_t stop_signals;
static std::atomic<int> stop_asked{0};
static void stop_now(int s) {                         // ends the program as the signal would have done
    signal(s, SIG_DFL);
    sigset_t one;
    sigemptyset(&one), sigaddset(&one, s);
    pthread_sigmask(SIG_UNBLOCK, &one, nullptr);
    raise(s);
}
static void *watch_signals(void *) {
    for (;;) {
        int s = 0;
        if (sigwait(&stop_signals, &s)) continue;
        stop_asked = s;                               // the call sees this when it returns
        for (long waited = 0; in_call && waited < grace_ms; waited += 5) usleep(5000);
        stop_now(s);
    }
    return nullptr;
}
static void hold_signals() {
    const char *g = getenv("NPU_SIGNAL_GRACE_MS");
    if (!g || (grace_ms = atol(g)) <= 0) return;
    sigemptyset(&stop_signals), sigaddset(&stop_signals, SIGTERM), sigaddset(&stop_signals, SIGINT), sigaddset(&stop_signals, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);   // threads made later inherit this
    pthread_t t;
    if (pthread_create(&t, nullptr, watch_signals, nullptr)) fprintf(stderr, "no thread for signals\n"), exit(1);
    pthread_detach(t);
}
const unsigned char GUARD = 0xA5;
struct Buf {
    MAIX_ENGINE_IO_BUFFER_T b{};
    size_t room = 0;                                  // bytes of device memory behind b; the part after b.nSize is a guard
    std::string name;
    MAIX_ENGINE_DATA_TYPE_T type;
    std::vector<int> shape;
    float *f() { return (float *)b.pVirAddr; }
    size_t n() { return b.nSize; }
    void flush(size_t off = 0, size_t len = 0) {
        if (!len) len = b.nSize;
        CHECK(!MAIX_SYS_MflushCache(b.phyAddr + off, (char *)b.pVirAddr + off, len), "flush %s", name.c_str());
    }
    void inval() { CHECK(!MAIX_SYS_MinvalidateCache(b.phyAddr, b.pVirAddr, b.nSize), "invalidate %s", name.c_str()); }
    // Did anything write behind the end of the tensor? Only for memory from alloc().
    bool intact() {
        if (room <= b.nSize) return true;
        unsigned char *g = (unsigned char *)b.pVirAddr + b.nSize;
        CHECK(!MAIX_SYS_MinvalidateCache(b.phyAddr + b.nSize, g, room - b.nSize), "invalidate the guard of %s", name.c_str());
        for (size_t i = 0; i < room - b.nSize; ++i)
            if (g[i] != GUARD) return false;
        return true;
    }
};
static void alloc(Buf &x, size_t size) {
    x.b.nSize = size;
    x.room = (size + 64 + 4095) & ~4095ull;           // at least 64 guard bytes behind the tensor
    CHECK(!MAIX_SYS_MemAllocCached(&x.b.phyAddr, &x.b.pVirAddr, x.room, 4096, (const MAIX_S8 *)"maixrun"), "device memory %zu", size);
    memset(x.b.pVirAddr, 0, size);
    memset((char *)x.b.pVirAddr + size, GUARD, x.room - size);
    x.flush(0, x.room);
}
struct Model {
    MAIX_ENGINE_HANDLE h = nullptr;
    std::vector<Buf> in, out;
    void *blob = nullptr;
    size_t size = 0;
    std::string path;
    void load(const std::string &p) {
        path = p;
        int fd = open(p.c_str(), O_RDONLY);
        CHECK(fd >= 0, "open %s", p.c_str());
        struct stat s;
        fstat(fd, &s);
        size = s.st_size;
        blob = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        CHECK(blob != MAP_FAILED, "map %s", p.c_str());
        close(fd);
        int rc = MAIX_ENGINE_CreateHandle(&h, blob, (MAIX_U32)size);
        CHECK(!rc, "create %s 0x%x", p.c_str(), rc);
        rc = MAIX_ENGINE_CreateContext(h);
        CHECK(!rc, "context %s 0x%x", p.c_str(), rc);
        MAIX_ENGINE_IO_INFO_T *io = nullptr;
        CHECK(!MAIX_ENGINE_GetIOInfo(h, &io), "io info");
        auto take = [](MAIX_ENGINE_IOMETA_T *m, unsigned n, std::vector<Buf> &v) {
            v.resize(n);
            for (unsigned i = 0; i < n; ++i) {
                v[i].name = m[i].pName;
                v[i].type = m[i].eDataType;
                v[i].b.nSize = m[i].nSize;
                for (int d = 0; d < m[i].nShapeSize; ++d) v[i].shape.push_back(m[i].pShape[d]);
            }
        };
        take(io->pInputs, io->nInputSize, in);
        take(io->pOutputs, io->nOutputSize, out);
    }
    Buf &at(std::vector<Buf> &v, const char *n) {
        for (auto &b : v)
            if (b.name == n) return b;
        CHECK(false, "%s has no tensor %s", path.c_str(), n);
        return v[0];
    }
    double run() {
        std::vector<MAIX_ENGINE_IO_BUFFER_T> a, b;
        for (auto &x : in) a.push_back(x.b);
        for (auto &x : out) b.push_back(x.b);
        MAIX_ENGINE_IO_T io{};
        io.pInputs = a.data();
        io.nInputSize = a.size();
        io.pOutputs = b.data();
        io.nOutputSize = b.size();
        io.nBatchSize = 1;
        in_call = true;
        double t = us();
        int rc = MAIX_ENGINE_RunSync(h, &io);
        t = us() - t;
        in_call = false;
        if (stop_asked) stop_now(stop_asked), pause();
        CHECK(!rc, "run %s 0x%x", path.c_str(), rc);
        return t;
    }
    // Call after a run, outside the timed part: stops if the graph wrote behind the end of one of its tensors.
    void guards() {
        for (auto *v : {&in, &out})
            for (auto &x : *v) CHECK(x.intact(), "%s wrote after the end of %s", path.c_str(), x.name.c_str());
    }
};
static std::vector<char> slurp(const std::string &p) {
    FILE *f = fopen(p.c_str(), "rb");
    CHECK(f, "open %s", p.c_str());
    fseek(f, 0, SEEK_END);
    std::vector<char> d(ftell(f));
    rewind(f);
    CHECK(fread(d.data(), 1, d.size(), f) == d.size(), "read %s", p.c_str());
    fclose(f);
    return d;
}
static inline void spit(const std::string &p, const void *d, size_t n) {
    FILE *f = fopen(p.c_str(), "wb");
    CHECK(f && fwrite(d, 1, n, f) == n && !fclose(f), "write %s", p.c_str());
}
static void npu_open() {
    CHECK(!MAIX_SYS_Init(), "sys init");
    MAIX_ENGINE_NPU_ATTR_T at{};
    at.eHardMode = MAIX_ENGINE_VIRTUAL_NPU_DISABLE;
    CHECK(!MAIX_ENGINE_Init(&at), "engine init");
    hold_signals();
}
