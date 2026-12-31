// The engine functions for a PC. A C++ program written for MaixStation is built with this file instead of the SDK libraries;
// its graphs run wherever NPU_SERVER points: stand_in.py on this PC, or npu_serve on a MaixStation.
//
// Cached memory is modelled on purpose. Each buffer has two copies, one for the CPU and one for the NPU. Only a flush carries
// data to the NPU, only an invalidate brings results back. New memory is filled with garbage. A program that forgets
// one of the calls gives wrong numbers here every time; on the real machine it would only do so now and then.
#include <maix_engine_api.h>
#include <arpa/inet.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <netdb.h>
#include <netinet/tcp.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

static std::mutex lock_;
typedef std::lock_guard<std::mutex> Lock;
static int say(const std::string &why) {
    fprintf(stderr, "pc engine: %s\n", why.c_str());
    return -1;
}

// ---- memory ----
struct Block {
    char *cpu, *npu;
    size_t size;
};
static std::map<MAIX_U64, Block> blocks;
static MAIX_U64 top = 0x100000000ull;
static Block *find(MAIX_U64 phy, size_t size, size_t &offset) {
    auto i = blocks.upper_bound(phy);
    if (i == blocks.begin()) return nullptr;
    --i;
    offset = phy - i->first;
    return offset <= i->second.size && size <= i->second.size - offset ? &i->second : nullptr;
}
static int allocate(MAIX_U64 *phy, void **vir, MAIX_U64 size, MAIX_U32 align, bool cached) {
    if (!phy || !vir || !size || (align & (align - 1))) return say("bad arguments for an allocation");
    Lock l(lock_);
    MAIX_U64 a = align < 4096 ? 4096 : align;
    top = (top + a - 1) & ~(a - 1);
    Block b{(char *)aligned_alloc(4096, (size + 4095) & ~4095ull), nullptr, size};
    b.npu = cached ? (char *)malloc(size) : b.cpu;
    if (!b.cpu || !b.npu) return say("out of memory");
    memset(b.cpu, 0xAB, size), memset(b.npu, 0xAB, size);
    blocks[*phy = top] = b, *vir = b.cpu;
    top += size + 4096;  // a gap, so that running over the end hits nothing
    return 0;
}
static int copy(MAIX_U64 phy, void *vir, MAIX_U64 size, bool to_npu) {
    Lock l(lock_);
    size_t o;
    Block *b = find(phy, size, o);
    if (!b || b->cpu + o != vir) return say(to_npu ? "flush outside a buffer" : "invalidate outside a buffer");
    if (b->cpu != b->npu) to_npu ? memcpy(b->npu + o, vir, size) : memcpy(vir, b->npu + o, size);
    return 0;
}

// ---- connection, see client.py for the messages ----
static int fd = -1;
static bool send_all(const void *p, size_t n) {
    for (const char *c = (const char *)p; n;) {
        ssize_t k = send(fd, c, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        c += k, n -= k;
    }
    return true;
}
static bool receive(void *p, size_t n) {
    for (char *c = (char *)p; n;) {
        ssize_t k = recv(fd, c, n, 0);
        if (k <= 0) return false;
        c += k, n -= k;
    }
    return true;
}
template <class T> static void put(std::string &s, T v) { s.append((char *)&v, sizeof v); }
static void put_text(std::string &s, const char *t) { put<uint32_t>(s, strlen(t)), s += t; }
struct Answer {
    std::string data;
    size_t at = 0;
    bool ok = true;
    const char *take(size_t n) {
        static const char none[8] = {};
        if (n > data.size() - at) return ok = false, none;
        at += n;
        return data.data() + at - n;
    }
    template <class T> T num() {
        T v;
        memcpy(&v, take(sizeof v), sizeof v);
        return v;
    }
    std::string text() {
        uint32_t n = num<uint32_t>();
        const char *p = take(n);
        return ok ? std::string(p, n) : "";
    }
};
struct Part {
    const void *p;
    size_t n;
};
static int ask(uint32_t kind, const std::vector<Part> &parts, Answer &a) {
    uint64_t n = 0;
    for (auto &p : parts) n += p.n;
    char h[16];
    memcpy(h, "NPU1", 4), memcpy(h + 4, &kind, 4), memcpy(h + 8, &n, 8);
    bool ok = fd >= 0 && send_all(h, 16);
    for (auto &p : parts) ok = ok && send_all(p.p, p.n);
    ok = ok && receive(h, 16) && !memcmp(h, "NPU1", 4);
    if (!ok) return say("the connection to NPU_SERVER is lost");
    memcpy(&kind, h + 4, 4), memcpy(&n, h + 8, 8);
    a.data.resize(n);
    if (!receive(&a.data[0], n)) return say("the connection to NPU_SERVER is lost");
    return kind ? say(a.data) : 0;
}
static int dial() {
    if (fd >= 0) return 0;
    std::string where = getenv("NPU_SERVER") ? getenv("NPU_SERVER") : "127.0.0.1:8861";
    size_t colon = where.rfind(':');
    if (colon == std::string::npos) return say("NPU_SERVER must be HOST:PORT");
    addrinfo hint{}, *list = nullptr;
    hint.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(where.substr(0, colon).c_str(), where.substr(colon + 1).c_str(), &hint, &list)) return say("no address for " + where);
    for (addrinfo *i = list; i && fd < 0; i = i->ai_next) {
        fd = socket(i->ai_family, i->ai_socktype, 0);
        if (connect(fd, i->ai_addr, i->ai_addrlen)) close(fd), fd = -1;
    }
    freeaddrinfo(list);
    if (fd < 0) return say("nothing answers at " + where + ". Start stand_in.py there, or npu_serve on MaixStation");
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return 0;
}

// ---- engine ----
struct Loaded {
    uint32_t id;
    std::deque<std::string> names;
    std::deque<std::vector<MAIX_S32>> shapes;
    std::vector<MAIX_ENGINE_IOMETA_T> in, out;
    MAIX_ENGINE_IO_INFO_T io{};
};
static void tensors(Answer &a, Loaded &g, std::vector<MAIX_ENGINE_IOMETA_T> &v) {
    for (uint32_t n = a.num<uint32_t>(); n-- && a.ok;) {
        MAIX_ENGINE_IOMETA_T m{};
        g.names.push_back(a.text()), g.shapes.emplace_back();
        m.eDataType = (MAIX_ENGINE_DATA_TYPE_T)a.num<uint32_t>();
        for (uint32_t d = a.num<uint32_t>(); d-- && a.ok;) g.shapes.back().push_back(a.num<int64_t>());
        m.nSize = a.num<uint64_t>();
        m.pName = &g.names.back()[0], m.pShape = g.shapes.back().data(), m.nShapeSize = g.shapes.back().size();
        v.push_back(m);
    }
}
extern "C" {
MAIX_S32 MAIX_SYS_Init() { return 0; }
MAIX_S32 MAIX_SYS_Deinit() { return 0; }
MAIX_S32 MAIX_SYS_MemAlloc(MAIX_U64 *p, void **v, MAIX_U64 s, MAIX_U32 a, const MAIX_S8 *) { return allocate(p, v, s, a, false); }
MAIX_S32 MAIX_SYS_MemAllocCached(MAIX_U64 *p, void **v, MAIX_U64 s, MAIX_U32 a, const MAIX_S8 *) { return allocate(p, v, s, a, true); }
MAIX_S32 MAIX_SYS_MemFree(MAIX_U64 p, void *) {
    Lock l(lock_);
    auto i = blocks.find(p);
    if (i == blocks.end()) return say("free of something that is not a buffer");
    if (i->second.npu != i->second.cpu) free(i->second.npu);
    free(i->second.cpu), blocks.erase(i);
    return 0;
}
MAIX_S32 MAIX_SYS_MflushCache(MAIX_U64 p, void *v, MAIX_U64 s) { return copy(p, v, s, true); }
MAIX_S32 MAIX_SYS_MinvalidateCache(MAIX_U64 p, void *v, MAIX_U64 s) { return copy(p, v, s, false); }
const MAIX_CHAR *MAIX_ENGINE_GetVersion() { return "pc engine"; }
MAIX_S32 MAIX_ENGINE_Init(MAIX_ENGINE_NPU_ATTR_T *) {
    Lock l(lock_);
    return dial();
}
MAIX_S32 MAIX_ENGINE_Deinit() {
    Lock l(lock_);
    if (fd >= 0) close(fd), fd = -1;
    return 0;
}
MAIX_S32 MAIX_ENGINE_CreateHandle(MAIX_ENGINE_HANDLE *h, const void *data, MAIX_U32 size) {
    Lock l(lock_);
    Answer a;
    if (ask(2, {{data, size}}, a)) return -1;
    Loaded *g = new Loaded;
    g->id = a.num<uint32_t>();
    tensors(a, *g, g->in), tensors(a, *g, g->out);
    if (!a.ok) return delete g, say("the answer is too short");
    g->io.pInputs = g->in.data(), g->io.nInputSize = g->in.size();
    g->io.pOutputs = g->out.data(), g->io.nOutputSize = g->out.size();
    *h = g;
    return 0;
}
MAIX_S32 MAIX_ENGINE_CreateContext(MAIX_ENGINE_HANDLE h) { return h ? 0 : -1; }
MAIX_S32 MAIX_ENGINE_GetIOInfo(MAIX_ENGINE_HANDLE h, MAIX_ENGINE_IO_INFO_T **io) { return h ? *io = &((Loaded *)h)->io, 0 : -1; }
MAIX_S32 MAIX_ENGINE_DestroyHandle(MAIX_ENGINE_HANDLE h) {
    Lock l(lock_);
    Loaded *g = (Loaded *)h;
    if (!g) return -1;
    std::string q;
    put(q, g->id), delete g;
    Answer a;
    return fd >= 0 ? ask(6, {{q.data(), q.size()}}, a) : 0;
}
MAIX_S32 MAIX_ENGINE_RunSync(MAIX_ENGINE_HANDLE h, MAIX_ENGINE_IO_T *io) {
    Lock l(lock_);
    Loaded &g = *(Loaded *)h;
    if (io->nInputSize != g.in.size() || io->nOutputSize != g.out.size()) return say("the call has another number of tensors than the graph");
    size_t o;
    std::deque<std::string> texts(1);
    put<uint32_t>(texts[0], g.id), put<uint32_t>(texts[0], 1), put<uint32_t>(texts[0], g.in.size());
    std::vector<Part> parts;
    for (size_t i = 0; i < g.in.size(); ++i) {
        put_text(texts.back(), g.in[i].pName), put<uint64_t>(texts.back(), g.in[i].nSize);
        Block *b = find(io->pInputs[i].phyAddr, g.in[i].nSize, o);
        if (!b) return say(std::string(g.in[i].pName) + " is not in device memory, or too small");
        parts.push_back({texts.back().data(), texts.back().size()}), parts.push_back({b->npu + o, g.in[i].nSize});
        texts.emplace_back();
    }
    put<uint32_t>(texts.back(), g.out.size());
    for (auto &m : g.out) put_text(texts.back(), m.pName);
    parts.push_back({texts.back().data(), texts.back().size()});
    Answer a;
    if (ask(4, parts, a)) return -1;
    for (uint32_t n = a.num<uint32_t>(); n-- && a.ok;) a.num<double>();
    a.num<uint32_t>(), a.num<uint32_t>();
    for (size_t i = 0; i < g.out.size(); ++i) {
        std::string name = a.text();
        uint64_t n = a.num<uint64_t>();
        const char *p = a.take(n);
        Block *b = find(io->pOutputs[i].phyAddr, g.out[i].nSize, o);
        if (!a.ok || name != g.out[i].pName || n != g.out[i].nSize) return say("the answer does not fit the graph");
        if (!b) return say(name + " is not in device memory, or too small");
        memcpy(b->npu + o, p, n);
        if (getenv("NPU_PC_OVERRUN") && b->size > o + n) b->npu[o + n] ^= 0xFF;   // for tests: one byte behind the tensor
    }
    return 0;
}
}
