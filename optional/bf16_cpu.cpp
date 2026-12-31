// Decoded K256 BF16 projection with unit scale, followed by one FP32 addition.
// Terms in a 16-column group are aligned at two different binary places.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
namespace {
struct Value { int m,e; };
inline Value unpack(uint16_t x) {
    int e=(x>>7)&255;
    if (!e) return {0,-512};
    return {int(128+(x&127))*((x>>15)?-1:1),e-127};
}
inline int64_t align_odd(int64_t v,int shift) {
    if (!v) return 0;
    int64_t a=v<0?-v:v;
    if (shift>=0) a<<=shift;
    else {
        int r=std::min(-shift,50);
        a=(a>>r)|((a&((int64_t(1)<<r)-1))!=0);
    }
    return v<0?-a:a;
}
inline int adjust(int a,int shift) {
    if (!a) return 0;
    if (shift>=0) return a<<shift;
    int r=std::min(-shift,30);
    return (a>>r)|((a&((1<<r)-1))!=0);
}
float tile(const Value* x,const Value* w) {
    int64_t total=0;
    int top=-1024;
    for (int j=0;j<256;j+=16) {
        int level=-1024;
        for (int k=j;k<j+16;++k) level=std::max(level,x[k].e+w[k].e);
        if (level<-300) continue;
        int group=0;
        for (int k=j;k<j+16;++k) {
            int a=x[k].m,b=w[k].m;
            int shift=x[k].e+w[k].e-level+7;
            int hi=adjust(std::abs(a)*(std::abs(b)>>4),shift);
            int lo=adjust(std::abs(a)*(std::abs(b)&15),shift);
            group+=((a<0)!=(b<0)?-1:1)*(16*hi+lo);
        }
        int next=std::max(level,top);
        total=align_odd(total,top-next)+align_odd(group,level-next);
        top=next;
    }
    return float(std::ldexp(double(total),top-21));
}
}
extern "C" int bf16_batch(int batch,int rows,int width,int threads,
    const uint16_t* x,const uint16_t* w,float* out) {
    if (batch<1 || batch>128 || rows<1 || rows>151936 || width<256 ||
        width>12288 || width%256 || threads<1 || threads>64) return -1;
    try {
        std::vector<Value> acts(batch*width);
        for (int i=0;i<batch*width;++i) {
            if ((x[i]&0x7fff)>=0x7f80 || ((x[i]&0x7fff)>0 && (x[i]&0x7fff)<128)) return -2;
            acts[i]=unpack(x[i]);
        }
        auto work=[&](int id) {
            Value line[256];
            for (int row=id;row<rows;row+=threads) {
                for (int p=0;p<width;p+=256) {
                    for (int j=0;j<256;++j) line[j]=unpack(w[size_t(row)*width+p+j]);
                    for (int b=0;b<batch;++b) {
                        float z=tile(&acts[b*width+p],line);
                        out[b*rows+row]=(p==0?0.f:out[b*rows+row])+z;
                    }
                }
            }
        };
        std::vector<std::thread> workers;
        workers.reserve(threads-1);
        try {
            for (int i=1;i<threads;++i) workers.emplace_back(work,i);
            work(0);
        } catch (...) {
            for (auto& t:workers) t.join();
            return -3;
        }
        for (auto& t:workers) t.join();
    } catch (...) {return -4;}
    return 0;
}
