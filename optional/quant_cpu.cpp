// Fit signed 4-bit groups of 128 to BF16 source weights. Unit of work is one group.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>
extern "C" int quant_rows(int n,int threads,const uint16_t* src,uint8_t* codes,float* scales) {
    if(n<1||n>4000000||threads<1||threads>64)return -1;
    auto work=[&](int id){
        int begin=int(int64_t(n)*id/threads),end=int(int64_t(n)*(id+1)/threads);
        for(int i=begin;i<end;++i) {
            double x[128],low=0,high=0;
            int q[128];
            for(int j=0;j<128;++j){
                uint32_t bits=uint32_t(src[i*128+j])<<16;
                float v;
                memcpy(&v,&bits,4);
                if(!std::isfinite(v)){scales[i]=-1;return;}
                x[j]=v;
                low=std::min(low,x[j]);
                high=std::max(high,x[j]);
            }
            float s=float(std::max(-low/8,high/7));
            if(s<1.17549435e-38f)s=1;
            for(int r=0;r<4;++r) {
                double num=0;
                int den=0;
                for(int j=0;j<128;++j){
                    q[j]=int(std::clamp(std::nearbyint(x[j]/s),-8.,7.));
                    num+=q[j]*x[j];
                    den+=q[j]*q[j];
                }
                if(r<3 && den)s=float(num/den);
            }
            scales[i]=s;
            for(int j=0;j<64;++j)codes[64*i+j]=(q[2*j]&15)|((q[2*j+1]&15)<<4);
        }
    };
    std::vector<std::thread> pool;
    try {
        for(int i=1;i<threads;++i)pool.emplace_back(work,i);
        work(0);
    }catch(...){for(auto& t:pool)t.join();return -2;}
    for(auto& t:pool)t.join();
    return 0;
}
