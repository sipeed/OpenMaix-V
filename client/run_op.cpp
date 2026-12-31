// Call one compiled graph many times on the NPU: every call timed, every output compared with the first call.
//   run_op MODEL INDIR OUTDIR [WARM N]     INDIR holds NAME.bin for each input (float32, little endian) and,
//                                          if you want the check, want_NAME.bin for each output
#include "npu.h"
#include <algorithm>
int main(int argc, char **argv) {
    if (argc != 4 && argc != 6) {
        fprintf(stderr, "run_op MODEL INDIR OUTDIR [WARM N]\n");
        return 2;
    }
    std::string in = argv[2], out = argv[3];
    int warm = argc == 6 ? atoi(argv[4]) : 3, n = argc == 6 ? atoi(argv[5]) : 200;
    CHECK(warm >= 0 && n > 0, "counts");
    CHECK(!mkdir(out.c_str(), 0755), "%s exists", out.c_str());
    npu_open();
    Model m;
    m.load(argv[1]);
    for (auto &x : m.in) {
        size_t want = x.b.nSize;
        auto file = slurp(in + "/" + x.name + ".bin");
        CHECK(file.size() == want, "%s: file has %zu bytes, graph wants %zu", x.name.c_str(), file.size(), want);
        alloc(x, want);
        memcpy(x.b.pVirAddr, file.data(), want);
        x.flush();  // hand the input to the NPU
    }
    for (auto &x : m.out) alloc(x, x.b.nSize);

    FILE *log = fopen((out + "/calls.csv").c_str(), "w");
    CHECK(log, "calls.csv");
    fprintf(log, "call,kind,us,same_as_first\n");
    std::vector<std::vector<char>> first;
    std::vector<double> ms;
    int differ = 0;
    for (int i = 0; i < warm + n; ++i) {
        double t = m.run();  // the clock covers the synchronous call only
        bool same = true;
        for (size_t k = 0; k < m.out.size(); ++k) {
            Buf &x = m.out[k];
            x.inval();  // read what the NPU wrote, not an old cache line
            const char *p = (const char *)x.b.pVirAddr;
            if (i == 0)
                first.emplace_back(p, p + x.b.nSize);
            else
                same &= !memcmp(first[k].data(), p, x.b.nSize);
        }
        differ += !same;
        if (i >= warm) ms.push_back(t / 1e3);
        fprintf(log, "%d,%s,%.3f,%d\n", i, i < warm ? "warm" : "timed", t, same);
    }
    CHECK(!fclose(log), "calls.csv");
    m.guards();  // nothing may have been written behind the end of a tensor

    std::sort(ms.begin(), ms.end());
    double median = (ms[(n - 1) / 2] + ms[n / 2]) / 2, p95 = ms[(95 * n + 99) / 100 - 1];
    printf("%d calls: min %.3f  median %.3f  P95 %.3f  max %.3f ms; outputs unlike the first call: %d\n", n, ms[0],
           median, p95, ms[n - 1], differ);
    for (auto &x : m.out) {
        spit(out + "/" + x.name + ".bin", x.b.pVirAddr, x.b.nSize);
        std::string w = in + "/want_" + x.name + ".bin";
        if (access(w.c_str(), R_OK)) continue;
        auto file = slurp(w);
        CHECK(file.size() == x.b.nSize && x.type == MAIX_ENGINE_DT_FLOAT32, "%s does not match %s", w.c_str(),
              x.name.c_str());
        const float *a = x.f(), *r = (const float *)file.data();
        double worst = 0, top = 0, ar = 0, aa = 0, rr = 0;
        for (size_t i = 0; i < x.b.nSize / 4; ++i) {
            CHECK(std::isfinite(a[i]), "%s[%zu] is not a number", x.name.c_str(), i);
            worst = std::max(worst, std::abs((double)a[i] - r[i]));
            top = std::max(top, std::abs((double)r[i]));
            ar += (double)a[i] * r[i], aa += (double)a[i] * a[i], rr += (double)r[i] * r[i];
        }
        printf("%s: largest difference from the CPU %.6g (largest value %.6g), cosine %.6f\n", x.name.c_str(), worst,
               top, ar / sqrt(aa * rr));
    }
    return differ != 0;
}
