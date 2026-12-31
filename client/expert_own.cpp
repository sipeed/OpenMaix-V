// Dynamic routing for one sparse feed-forward layer. Build with -ffp-contract=off.
#include "npu.h"
#include <algorithm>
#include <array>
#include <numeric>
#include <map>
using namespace std;
using Row=vector<float>;
static constexpr int D=2048, B=37376;
template<class T> static vector<T> read_exact(string file,size_t n) {
    auto b=slurp(file);
    CHECK(b.size()==n*sizeof(T),"size %s",file.c_str());
    vector<T> result(n);
    memcpy(result.data(),b.data(),b.size());
    return result;
}

struct Operation {
    Model model;
    size_t cursor=0;
    double sync=0;
    int calls=0;
    void open(string path) {
        model.load(path);
        CHECK(model.in.size()==1 && model.out.size()==1,"arity");
        for(auto x:{&model.at(model.in,"X"),&model.at(model.out,"Y")}){
            CHECK(x->n() && x->n()<=2396160,"size");
            alloc(*x,x->n());
        }
    }
    void append(const void* src,size_t n) {
        auto& b=model.in[0];
        CHECK(n<=b.n()-cursor,"overflow");
        memcpy((char*)b.f()+cursor,src,n);
        cursor+=n;
    }
    void bf(const float* x,int count) {
        array<uint16_t,D> bits;
        CHECK(count<=D,"width");
        for(int j=0;j<count;++j){
            CHECK(isfinite(x[j]),"input");
            uint32_t u;
            memcpy(&u,x+j,4);
            bits[j]=uint16_t((u+32767+((u>>16)&1))>>16);
        }
        append(bits.data(),count*2);
    }
    Row run(size_t n) {
        CHECK(cursor==model.in[0].n() && model.out[0].n()==n*4,"packet");
        cursor=0;
        model.in[0].flush();
        sync+=model.run();
        ++calls;
        model.guards();
        auto& b=model.out[0];
        b.inval();
        Row y(b.f(),b.f()+n);
        for(auto v:y)CHECK(isfinite(v),"output");
        return y;
    }
    void close() {
        CHECK(!MAIX_ENGINE_DestroyHandle(model.h),"destroy");
        for(auto p:{&model.in[0],&model.out[0]})
            CHECK(!MAIX_SYS_MemFree(p->b.phyAddr,p->b.pVirAddr),"free");
        munmap(model.blob,model.size);
    }
};

struct Choice {
    array<int,257> ids;
    array<float,9> weights;
    Choice(const float* x,const Row& router) {
        array<double,257> a{};
        iota(ids.begin(),ids.end(),0);
        for(int i=0;i<257;++i){
            for(int j=0;j<D;++j)a[i]+=double(x[j])*router[i*D+j];
            CHECK(isfinite(a[i]),"router");
        }
        stable_sort(ids.begin(),ids.begin()+256,[&](int i,int j){return a[i]>a[j];});
        ids[8]=256;
        double total=0;
        const double peak=a[ids[0]];
        for(int i=0;i<8;++i)total+=(a[ids[i]]=exp(a[ids[i]]-peak));
        for(int i=0;i<8;++i)weights[i]=float(a[ids[i]]/total);
        weights[8]=float(1/(1+exp(-a[256])));
    }
};

int main(int argc,char** argv) {
    CHECK(argc==3,"usage: expert_own KIT grouped|serial");
    string root=string(argv[1])+"/",mode=argv[2];
    bool grouped=mode=="grouped";
    CHECK(grouped || mode=="serial","mode");
    auto data=read_exact<char>(root+"experts.bin",257u*48*B);
    auto route=read_exact<float>(root+"route.f32",257*D);
    auto inputs=read_exact<float>(root+"x.f32",4*D);
    auto lut=read_exact<char>(root+"silu.bin",1728);
    auto reference=read_exact<char>(root+"expected.bin",4*4*(9+D));
    npu_open();
    map<string,Operation> ops;
    for(auto name:{"gu1","gu4","act1","act4","down1","down4"})
        ops[name].open(root+name+".axmodel");
    for(int sample=0;sample<4;++sample){
        double start=us();
        const float* x=inputs.data()+sample*D;
        Choice c(x,route);
        double routed=us()-start;
        auto ref=reference.data()+sample*4*(9+D);
        CHECK(!memcmp(c.ids.data(),ref,36),"route %d",sample);
        auto expert=[&](int i){return data.data()+48*B*c.ids[i];};
        Row y(D,0);
        for(int base=0;base<9;){
            int n=grouped && base<8?4:1;
            auto tag=to_string(n);
            auto& gu=ops.at("gu"+tag);
            auto& act=ops.at("act"+tag);
            auto& down=ops.at("down"+tag);
            for(int j=0;j<n;j+=2){
                gu.bf(x,D);
                int count=min(2,n-j);
                for(int a=0;a<count;++a)gu.append(expert(base+j+a),32*B);
                Row z=gu.run(count*1024);
                for(auto& v:z)v/=128;
                for(int a=0;a<count;++a){
                    act.append(z.data()+a*1024,4096);
                    act.append(lut.data(),lut.size());
                }
            }
            Row h=act.run(512*n);
            down.bf(h.data(),512*n);
            for(int core=0;core<4;++core)
                for(int i=0;i<n;++i)down.append(expert(base+i)+(32+core*4)*B,4*B);
            Row z=down.run(n*D);
            for(int i=0;i<n;++i)
                for(int j=0;j<D;++j)
                    y[j]+=c.weights[base+i]*(z[((j/512)*n+i)*512+j%512]/128);
            base+=n;
        }
        double elapsed=us()-start,sync=0;
        int calls=0;
        for(auto& it:ops){
            auto& op=it.second;
            sync+=op.sync;calls+=op.calls;
            op.sync=0;op.calls=0;
        }
        CHECK(calls==(grouped?11:27),"call count");
        CHECK(!memcmp(y.data(),ref+36,D*4),"result %d",sample);
        printf("%s %d calls %d route_us %.1f sync_us %.1f total_us %.1f verified %d\n",
               mode.c_str(),sample,calls,routed,sync,elapsed,D);
        fflush(stdout);
    }
    for(auto& it:ops)it.second.close();
    CHECK(!MAIX_ENGINE_Deinit(),"engine close");
    CHECK(!MAIX_SYS_Deinit(),"sys close");
}
