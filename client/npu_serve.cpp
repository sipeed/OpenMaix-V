// Offer the NPU of this MaixStation to programs on this or another computer.
//   npu_serve [PORT [ADDRESS [FOLDER]]]      default: 8861 127.0.0.1 .
// One client at a time, the next one waits. FOLDER is where a client may load graphs from by name.
// There is no password: keep the default address and use "ssh -L 8861:127.0.0.1:8861 root@maixstation" from outside.
// The messages are described in client.py, which is the other side.
#include <stdexcept>
static void fail(const char *format, ...);
#define CHECK(x, ...)                  \
    do {                               \
        if (!(x)) fail(__VA_ARGS__);   \
    } while (0)
#pragma GCC diagnostic ignored "-Wunused-function"
#include "npu.h"
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <cstdarg>
#include <map>
#include <memory>
#include <signal.h>
#include <sys/socket.h>

// a request that went wrong: tell the client, go on with the next request
static void fail(const char *format, ...) {
    char text[600];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof text, format, a);
    va_end(a);
    throw std::runtime_error(text);
}
struct Gone {};  // the connection is closed or out of step

struct Wire {
    int fd;
    uint64_t left = 0;  // bytes of the present request that are not read yet
    std::string out;
    void raw(void *p, size_t n) {
        for (char *c = (char *)p; n;) {
            ssize_t k = recv(fd, c, n, 0);
            if (k <= 0) throw Gone();
            c += k, n -= k;
        }
    }
    void get(void *p, size_t n) {
        CHECK(n <= left, "the request is too short");
        raw(p, n);
        left -= n;
    }
    template <class T> T num() {
        T v;
        get(&v, sizeof v);
        return v;
    }
    std::string str() {
        uint32_t n = num<uint32_t>();
        CHECK(n <= 4096, "a name of %u bytes", n);
        std::string s(n, 0);
        get(&s[0], n);
        return s;
    }
    void skip() {
        char trash[65536];
        while (left) get(trash, std::min<uint64_t>(left, sizeof trash));
    }
    template <class T> void put(T v) { out.append((char *)&v, sizeof v); }
    void put(const std::string &s) {
        put<uint32_t>(s.size());
        out += s;
    }
    void send_all(const void *p, size_t n) {
        for (const char *c = (const char *)p; n;) {
            ssize_t k = send(fd, c, n, MSG_NOSIGNAL);
            if (k <= 0) throw Gone();
            c += k, n -= k;
        }
    }
    void head(uint32_t kind, uint64_t n) {
        char h[16];
        memcpy(h, "NPU1", 4), memcpy(h + 4, &kind, 4), memcpy(h + 8, &n, 8);
        send_all(h, 16);
    }
    void reply(uint32_t kind) {
        head(kind, out.size());
        send_all(out.data(), out.size());
        out.clear();
    }
};

struct Graph {
    Model m;
    std::vector<char> own;  // is this input buffer ours, or the output of another graph?
    std::vector<uint32_t> users;
    int file = -1;
    ~Graph() {
        for (size_t i = 0; i < m.in.size(); ++i)
            if (i < own.size() && own[i]) release(m.in[i]);
        for (auto &x : m.out) release(x);
        if (m.h) MAIX_ENGINE_DestroyHandle(m.h);
        if (m.blob && m.blob != MAP_FAILED) munmap(m.blob, m.size);
        if (file >= 0) close(file);
    }
    static void release(Buf &x) {
        if (x.b.pVirAddr) MAIX_SYS_MemFree(x.b.phyAddr, x.b.pVirAddr);
        x.b.pVirAddr = nullptr;
    }
    void open(const std::string &path) {
        m.load(path);
        for (auto &x : m.in) alloc(x, x.b.nSize), own.push_back(1);
        for (auto &x : m.out) alloc(x, x.b.nSize);
    }
};

struct Session {
    Wire &w;
    std::string folder;
    std::map<uint32_t, std::unique_ptr<Graph>> graphs;
    uint32_t next = 1;
    Graph &at(uint32_t id) {
        auto i = graphs.find(id);
        CHECK(i != graphs.end(), "no graph %u", id);
        return *i->second;
    }
    void tensors(std::vector<Buf> &v) {
        w.put<uint32_t>(v.size());
        for (auto &x : v) {
            w.put(x.name), w.put<uint32_t>(x.type), w.put<uint32_t>(x.shape.size());
            for (int d : x.shape) w.put<int64_t>(d);
            w.put<uint64_t>(x.b.nSize);
        }
    }
    void load(bool by_name) {
        std::unique_ptr<Graph> g(new Graph);
        std::string path;
        if (by_name) {
            path = w.str();
            CHECK(path[0] != '/' && path.find("..") == std::string::npos, "%s is outside the folder", path.c_str());
            path = folder + "/" + path;
        } else {
            g->file = memfd_create("graph", 0);
            CHECK(g->file >= 0, "memory for the graph");
            std::vector<char> part(1 << 20);
            while (w.left) {
                size_t n = std::min<uint64_t>(w.left, part.size());
                w.get(part.data(), n);
                CHECK(write(g->file, part.data(), n) == (ssize_t)n, "memory for the graph");
            }
            path = "/proc/self/fd/" + std::to_string(g->file);
        }
        g->open(path);
        w.put<uint32_t>(next), tensors(g->m.in), tensors(g->m.out);
        graphs[next++] = std::move(g);
    }
    void run() {
        Graph &g = at(w.num<uint32_t>());
        uint32_t times = w.num<uint32_t>(), n = w.num<uint32_t>();
        CHECK(times <= 1000000, "%u calls", times);
        while (n--) {
            Buf &x = g.m.at(g.m.in, w.str().c_str());
            CHECK(g.own[&x - g.m.in.data()], "%s is joined to another graph", x.name.c_str());
            uint64_t size = w.num<uint64_t>();
            CHECK(size == x.b.nSize, "%s needs %llu bytes, got %llu", x.name.c_str(), (unsigned long long)x.b.nSize,
                  (unsigned long long)size);
            w.get(x.b.pVirAddr, size);
            x.flush();
        }
        std::vector<Buf *> want;
        for (n = w.num<uint32_t>(); n--;) want.push_back(&g.m.at(g.m.out, w.str().c_str()));
        CHECK(!w.left, "%llu bytes too many", (unsigned long long)w.left);
        std::vector<std::vector<char>> first;
        uint32_t differ = 0;
        w.put<uint32_t>(times);
        for (uint32_t i = 0; i < times; ++i) {
            w.put<double>(g.m.run());
            if (times == 1) break;
            bool same = true;
            for (size_t k = 0; k < g.m.out.size(); ++k) {
                Buf &x = g.m.out[k];
                x.inval();
                const char *p = (const char *)x.b.pVirAddr;
                if (!i)
                    first.emplace_back(p, p + x.b.nSize);
                else
                    same &= !memcmp(first[k].data(), p, x.b.nSize);
            }
            differ += !same;
        }
        g.m.guards();  // after the timed calls: nothing may have been written behind the end of a tensor
        w.put<uint32_t>(differ), w.put<uint32_t>(want.size());
        uint64_t total = w.out.size();
        for (Buf *x : want) total += 12 + x->name.size() + x->b.nSize, x->inval();
        w.head(0, total);
        for (Buf *x : want) {
            w.put(x->name), w.put<uint64_t>(x->b.nSize);
            w.send_all(w.out.data(), w.out.size()), w.out.clear();
            w.send_all(x->b.pVirAddr, x->b.nSize);
        }
        if (want.empty()) w.send_all(w.out.data(), w.out.size()), w.out.clear();
    }
    // the output of one graph becomes the input of another without a copy
    void join() {
        Graph &to = at(w.num<uint32_t>());
        Buf &x = to.m.at(to.m.in, w.str().c_str());
        uint32_t id = w.num<uint32_t>();
        Graph &from = at(id);
        Buf &y = from.m.at(from.m.out, w.str().c_str());
        size_t i = &x - to.m.in.data();
        CHECK(&to != &from, "a graph cannot feed itself");
        CHECK(to.own[i], "%s is joined already", x.name.c_str());
        CHECK(x.b.nSize == y.b.nSize && x.type == y.type, "%s and %s have different types or sizes", y.name.c_str(),
              x.name.c_str());
        Graph::release(x);
        x.b = y.b, to.own[i] = 0, to.users.push_back(id);
    }
    // several graphs in a row; joined outputs stay in device memory
    void series() {
        uint32_t rounds = w.num<uint32_t>(), n = w.num<uint32_t>();
        CHECK(n && n <= 4096 && rounds && uint64_t(rounds) * n <= 1000000, "%u rounds of %u graphs", rounds, n);
        std::vector<Graph *> list;
        while (n--) list.push_back(&at(w.num<uint32_t>()));
        CHECK(!w.left, "%llu bytes too many", (unsigned long long)w.left);
        w.put<uint32_t>(rounds * list.size());
        while (rounds--)
            for (Graph *g : list) w.put<double>(g->m.run());
    }
    void drop() {
        uint32_t id = w.num<uint32_t>();
        at(id);
        for (auto &g : graphs)
            for (uint32_t u : g.second->users) CHECK(u != id, "graph %u still reads from graph %u", g.first, id);
        graphs.erase(id);
    }
    void serve() {
        for (;;) {
            char h[16];
            w.raw(h, 16);
            uint32_t kind;
            memcpy(&kind, h + 4, 4), memcpy(&w.left, h + 8, 8);
            if (memcmp(h, "NPU1", 4)) throw Gone();
            try {
                w.out.clear();
                if (kind == 1)
                    w.put("NPU of this MaixStation, engine " + std::string(MAIX_ENGINE_GetVersion()));
                else if (kind == 2 || kind == 3)
                    load(kind == 3);
                else if (kind == 4) {
                    run();
                    continue;
                } else if (kind == 5)
                    join();
                else if (kind == 6)
                    drop();
                else if (kind == 7)
                    series();
                else
                    CHECK(false, "unknown request %u", kind);
                w.reply(0);
            } catch (std::exception &e) {
                fprintf(stderr, "request %u: %s\n", kind, e.what());
                w.skip();
                w.out = e.what();
                w.reply(1);
            }
        }
    }
    ~Session() {
        while (!graphs.empty()) graphs.erase(std::prev(graphs.end()));
    }
};

int main(int argc, char **argv) {
    int port = argc > 1 ? atoi(argv[1]) : 8861;
    const char *address = argc > 2 ? argv[2] : "127.0.0.1";
    std::string folder = argc > 3 ? argv[3] : ".";
    try {
        npu_open();
        int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in a{};
        a.sin_family = AF_INET, a.sin_port = htons(port);
        CHECK(inet_pton(AF_INET, address, &a.sin_addr) == 1, "address %s", address);
        CHECK(!bind(s, (sockaddr *)&a, sizeof a) && !listen(s, 8), "cannot listen on %s:%d", address, port);
        printf("ready on %s:%d\n", address, port), fflush(stdout);
        for (;;) {
            Wire w{accept(s, nullptr, nullptr)};
            if (w.fd < 0) continue;
            setsockopt(w.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);   // an answer goes out in several pieces
            try {
                Session{w, folder, {}}.serve();
            } catch (Gone &) {
            }
            close(w.fd);
        }
    } catch (std::exception &e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
