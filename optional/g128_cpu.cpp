// Host arithmetic for batches of already decoded signed g128 projections.
// Compile as C++17 without fast-math. All arrays below are row-major.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <thread>

namespace {
struct Term { int exponent, mantissa; };

int odd(int v,int delta) {
    if (!v) return 0;
    int a=std::abs(v);
    if (delta>=0) a<<=delta;
    else {
        int s=std::min(-delta,30);
        a=(a>>s)|((a&((1<<s)-1))!=0);
    }
    return v<0?-a:a;
}

float group(const Term* a,const uint8_t* w,float scale) {
    constexpr int lead[16]={-512,0,1,1,2,2,2,2,3,2,2,2,2,1,1,0};
    int accum=0,top=-1024;
    for (int base=0;base<128;base+=16) {
        int peak=-1024;
        int products[16];
        for (int i=0;i<16;++i) {
            int idx=base+i;
            int code=(w[idx/2]>>(4*(idx%2)))&15;
            products[i]=a[idx].mantissa*((code^8)-8);
            peak=std::max(peak,a[idx].exponent+lead[code]);
        }
        int total=0;
        for (int i=0;i<16;++i)
            total+=odd(products[i],a[base+i].exponent+10-peak);
        if (!total && peak<-200) continue;
        int next=std::max(top,peak);
        accum=odd(accum,top-next)+odd(total,peak+4-next);
        top=next;
    }
    const float unscaled = float(std::ldexp(double(accum),top-21));
    return unscaled * scale;
}
}

extern "C" int g128_batch(int batch,int rows,int width,int threads,
    const uint16_t* x,const uint8_t* w,const float* scales,float* out) {
    if (batch<1 || batch>256 || rows<1 || rows>262144 || width<1024 ||
        width>12288 || width%512 || threads<1 || threads>64) return -1;
    try {
        std::vector<Term> terms(batch*width);
        for (int i=0;i<batch*width;++i) {
            unsigned bits=x[i],e=(bits>>7)&255;
            if (e==255 || (!e && (bits&127))) return -2;
            terms[i]=e ? Term{int(e)-127,(bits>>15?-1:1)*int(128+(bits&127))} : Term{-512,0};
        }
        auto work=[&](int id) {
            for (int row=id;row<rows;row+=threads) {
                for (int b=0;b<batch;++b) {
                    float acc=0;
                    for (int p=0;p<width;p+=512) {
                        bool final=p+512==width;
                        float part=final?acc:0.f;
                        for (int j=p;j<p+512;j+=128)
                            part+=group(&terms[b*width+j],w+size_t(row)*(width/2)+j/2,
                                        scales[row*(width/128)+j/128]);
                        acc=final?part:acc+part;
                    }
                    out[b*rows+row]=acc;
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
    } catch (...) { return -4; }
    return 0;
}
