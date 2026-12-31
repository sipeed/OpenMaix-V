// A language model on the NPU with nothing generic in it: every model below has its layer order, shapes, position
// encoding, cache layout and end word written down.  Shared: read words, call graphs, keep the cache, pick, time, stop.
//   gen MODEL DIR IDS N OUT [all]     OUT must not exist; "all" also saves every input and output of every step
#include "npu.h"
struct Fixed {
    const char *name;
    int graphs;
    bool head;
    int width, head_dim, kv_heads, slots, vocab, end;
    double theta;
    bool pairs;
    bool bf16;
};
static const Fixed MODELS[] = {
    // 5 layers and the word scores in one graph; float32 word table; each angle written twice side by side (llama2.c
    // order)
    {"story260k", 1, false, 64, 8, 4, 7, 512, -1, 1e4, true, false},
    // 36 graphs with one layer each, then a graph for the word scores; BF16 word table; angles 0..63 then again 0..63
    {"qwen3-4b", 36, true, 2560, 128, 8, 255, 151936, 151645, 1e6, false, true},
};
struct Table {
    const char *p;
    const Fixed &f;
    Table(const std::string &dir, const Fixed &m) : f(m) {
        std::string n = dir + (m.bf16 ? "/embed.f16b" : "/embed.f32");
        size_t want = (size_t)m.vocab * m.width * (m.bf16 ? 2 : 4);
        int fd = open(n.c_str(), O_RDONLY);
        struct stat s;
        CHECK(fd >= 0 && !fstat(fd, &s) && (size_t)s.st_size == want, "%s missing or not %zu bytes", n.c_str(), want);
        p = (const char *)mmap(nullptr, want, PROT_READ, MAP_PRIVATE, fd, 0);
        CHECK(p != MAP_FAILED, "map %s", n.c_str());
        close(fd);
    }
    void row(int w, float *x) const {
        size_t d = f.width;
        if (!f.bf16) {
            memcpy(x, p + w * d * 4, d * 4);
            return;
        }
        auto *h = (const uint16_t *)p + w * d;
        for (size_t i = 0; i < d; ++i) {
            uint32_t u = (uint32_t)h[i] << 16;
            memcpy(x + i, &u, 4);
        }
    }
};
struct Link {
    Buf *from, *to;
};  // one step's key/value row -> its slot in the cache input

int main(int argc, char **argv) {
    const Fixed *f = nullptr;
    for (auto &m : MODELS)
        if (argc >= 6 && !strcmp(argv[1], m.name)) f = &m;
    bool all = argc == 7 && !strcmp(argv[6], "all");
    if (!f || (argc != 6 && !all)) {
        fprintf(stderr, "gen story260k|qwen3-4b DIR IDS N OUT [all]\n");
        return 2;
    }
    std::string dir = argv[2], out = argv[5];
    int n = atoi(argv[4]);
    auto t = slurp(argv[3]);
    t.push_back(0);
    std::vector<int> ids;
    for (char *p = strtok(t.data(), " ,\n"); p; p = strtok(nullptr, " ,\n")) ids.push_back(atoi(p));
    int P = ids.size(), C = f->slots;
    CHECK(P > 0 && n > 0 && P + n - 1 <= C + 1, "%d words in, %d to write: only %d positions", P, n, C + 1);
    for (int w : ids) CHECK(w >= 0 && w < f->vocab, "word %d", w);
    CHECK(!mkdir(out.c_str(), 0755), "%s exists", out.c_str());
    Table table(dir, *f);
    npu_open();
    double t0 = us();

    // graphs and buffers: layer i reads x[i%2] and writes x[1-i%2], so nothing is copied between layers
    int G = f->graphs + f->head;
    std::vector<Model> g(G);
    std::vector<Link> kv;
    Buf x[2], co, si, mask;
    size_t row = (size_t)f->kv_heads * f->head_dim * 4;
    alloc(x[0], f->width * 4);
    alloc(x[1], f->width * 4);
    alloc(co, f->head_dim * 4);
    alloc(si, f->head_dim * 4);
    alloc(mask, (C + 1) * 4);
    for (int i = 0; i < G; ++i) {
        g[i].load(dir +
                  (f->graphs == 1  ? "/model"
                   : i < f->graphs ? "/layer" + std::to_string(i)
                                   : std::string("/head")) +
                  ".axmodel");
        for (auto &b : g[i].in) {
            size_t s = b.b.nSize;
            CHECK(b.type == MAIX_ENGINE_DT_FLOAT32, "%s is not float32", b.name.c_str());
            Buf *q = b.name == "X"      ? &x[i % 2]
                     : b.name == "cos"  ? &co
                     : b.name == "sin"  ? &si
                     : b.name == "mask" ? &mask
                                        : nullptr;
            if (q) {
                CHECK(q->b.nSize == s, "%s is %zu bytes", b.name.c_str(), s);
                b.b = q->b;
            } else {
                CHECK(b.name.rfind("past_", 0) == 0 && s == row * C, "unexpected input %s", b.name.c_str());
                alloc(b, s);
            }
        }
        for (auto &b : g[i].out) {
            size_t s = b.b.nSize;
            CHECK(b.type == MAIX_ENGINE_DT_FLOAT32, "%s is not float32", b.name.c_str());
            if (b.name == "Y") {
                CHECK(s == x[0].b.nSize, "Y is %zu bytes", s);
                b.b = x[1 - i % 2].b;
                continue;
            }
            alloc(b, s);
            if (b.name == "logits") {
                CHECK(i == G - 1 && s == (size_t)f->vocab * 4, "logits");
                continue;
            }
            CHECK(s == row, "%s is %zu bytes", b.name.c_str(), s);
            kv.push_back({&b, &g[i].at(g[i].in, ("past_" + b.name).c_str())});
        }
    }
    size_t past = 0;
    for (auto &m : g)
        for (auto &b : m.in) past += b.name.rfind("past_", 0) == 0;
    CHECK(kv.size() == past, "%zu key/value rows for %zu caches", kv.size(), past);
    Buf &score = g[G - 1].at(g[G - 1].out, "logits");
    printf("loaded %d graphs, %zu caches, %.0f ms\n", G, kv.size(), (us() - t0) / 1e3);
    fflush(stdout);
    for (int i = 0; i <= C; ++i) mask.f()[i] = i == C ? 0 : -10000.f;  // empty slots closed, own position open

    FILE *log = fopen((out + "/steps.csv").c_str(), "w");
    CHECK(log, "steps.csv");
    fprintf(log, "position,word_in,word_out,total_us,npu_us,best,second\n");
    auto save = [&](int pos, const char *way, const Buf &b) {
        spit(out + "/" + std::to_string(pos) + "_" + way + "_" + b.name + ".f32le", b.b.pVirAddr, b.b.nSize);
    };
    for (int pos = 0; pos < P + n - 1; ++pos) {
        double t1 = us(), npu = 0;
        bool pick = pos >= P - 1;
        table.row(ids[pos], x[0].f());
        for (int d = 0, h = f->head_dim / 2; d < h; ++d) {
            double a = pos / pow(f->theta, 2. * d / f->head_dim);
            int p = f->pairs ? 2 * d : d, q = f->pairs ? p + 1 : d + h;
            co.f()[p] = co.f()[q] = cos(a);
            si.f()[p] = si.f()[q] = sin(a);
        }
        x[0].flush();
        co.flush();
        si.flush();
        mask.flush();
        if (all)
            for (auto &b : g[0].in) save(pos, "in", b);
        for (int i = 0; i < (f->head && !pick ? G - 1 : G); ++i) npu += g[i].run();
        for (auto &l : kv) {
            l.from->inval();
            if (pos < C) {
                memcpy((char *)l.to->b.pVirAddr + pos * row, l.from->b.pVirAddr, row);
                l.to->flush(pos * row, row);
            }
        }
        if (pos < C) mask.f()[pos] = 0;  // this row can be read from the next step on
        if (!pick && !all) {
            fprintf(log, "%d,%d,,%.1f,%.1f,,\n", pos, ids[pos], us() - t1, npu);
            continue;
        }
        score.inval();
        float *l = score.f();
        int b = 0;
        for (int v = 0; v < f->vocab; ++v) {
            CHECK(std::isfinite(l[v]), "score of word %d is not a number at position %d", v, pos);
            if (l[v] > l[b]) b = v;
        }
        float second = -INFINITY;
        for (int v = 0; v < f->vocab; ++v)
            if (v != b && l[v] > second) second = l[v];
        fprintf(log, "%d,%d,%d,%.1f,%.1f,%.6g,%.6g\n", pos, ids[pos], pick ? b : -1, us() - t1, npu, l[b], second);
        fflush(log);
        if (all)
            for (auto &o : g[0].out) save(pos, "out", o);
        else
            save(pos, "out", score);
        if (pick) {
            ids.push_back(b);
            if (b == f->end) break;
        }
    }
    CHECK(!fclose(log), "steps.csv");
    printf("ids");
    for (size_t i = P; i < ids.size(); ++i) printf(" %d", ids[i]);
    printf("\n");
    return 0;
}
