// One call of any graph with the inputs of one folder, every output compared byte by byte with the answer in that folder.
//   check_once GRAPH FOLDER        FOLDER holds NAME.bin for every input and want_NAME.bin for every output
// A line is printed before every stage, so a call that does not come back shows where it stopped.
// Returns 0 only if every output has exactly the wanted bytes and nothing was written behind the end of a tensor.
#include "npu.h"
static void stage(const char *s) { printf("stage %s\n", s), fflush(stdout); }
int main(int argc, char **argv) {
    CHECK(argc == 3, "check_once GRAPH FOLDER");
    const std::string dir = argv[2];
    stage("open");
    npu_open();
    stage("load");
    Model m;
    m.load(argv[1]);
    stage("inputs");
    for (auto &x : m.in) {
        auto data = slurp(dir + "/" + x.name + ".bin");
        CHECK(data.size() == x.b.nSize, "%s.bin has %zu bytes, the graph wants %u", x.name.c_str(), data.size(), (unsigned)x.b.nSize);
        alloc(x, data.size());
        memcpy(x.b.pVirAddr, data.data(), data.size());
        x.flush();
    }
    std::vector<std::vector<char>> want;
    for (auto &y : m.out) {
        want.push_back(slurp(dir + "/want_" + y.name + ".bin"));
        CHECK(want.back().size() == y.b.nSize, "want_%s.bin has %zu bytes, the graph gives %u", y.name.c_str(), want.back().size(), (unsigned)y.b.nSize);
        alloc(y, y.b.nSize);                          // zeroed: an old result cannot pass
    }
    stage("run");
    double t = m.run();
    stage("compare");
    int wrong = 0;
    for (size_t k = 0; k < m.out.size(); ++k) {
        Buf &y = m.out[k];
        y.inval();
        size_t first = 0;
        while (first < y.b.nSize && ((char *)y.b.pVirAddr)[first] == want[k][first]) ++first;
        if (first == y.b.nSize) printf("%s: %u bytes equal\n", y.name.c_str(), (unsigned)y.b.nSize);
        else printf("%s: differs, first at byte %zu of %u\n", y.name.c_str(), first, (unsigned)y.b.nSize), ++wrong;
    }
    m.guards();
    printf("one call, %.3f us, %d of %zu outputs wrong\n", t, wrong, m.out.size());
    stage("release");
    CHECK(!MAIX_ENGINE_DestroyHandle(m.h), "destroy");
    MAIX_ENGINE_Deinit(), MAIX_SYS_Deinit();
    stage("done");
    return wrong ? 1 : 0;
}
