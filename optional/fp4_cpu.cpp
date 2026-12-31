// Paired FP4 groups and positive normal E4M3FN block scales.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>
namespace {
constexpr double mag[]={0,.5,1,1.5,2,3,4,6};
constexpr int exp4[]={-300,0,0,0,1,1,2,2};
double scale(int code){return std::ldexp(8+(code&7),(code>>3)-10);}
int nearest(double a) {
    return (a>.25)+(a>=.75)+(a>1.25)+(a>=1.75)+(a>2.5)+(a>=3.5)+(a>5);
}
template<class Function>
int parallel(int n,int threads,Function f) {
    if(threads<1||threads>64)return -1;
    std::vector<std::thread> pool;
    auto worker=[&](int i){f(int(int64_t(n)*i/threads),int(int64_t(n)*(i+1)/threads));};
    try{
        for(int i=1;i<threads;++i)pool.emplace_back(worker,i);
        worker(0);
    }catch(...){for(auto& t:pool)t.join();return -2;}
    for(auto& t:pool)t.join();
    return 0;
}
double expand(uint16_t w) {
    uint32_t bits=uint32_t(w)<<16;
    float v;
    memcpy(&v,&bits,4);
    return v;
}
double power(int e) {
    uint64_t bits=uint64_t(e+1023)<<52;
    double v;
    memcpy(&v,&bits,8);
    return v;
}
double odd(double value,int unit){
    double a=std::abs(value)*power(-unit);
    int i=int(a);
    if(a==i)return value;
    return std::copysign((i|1)*power(unit),value);
}
}
extern "C" int fp4_quant(int n,int threads,const uint16_t* src,uint8_t* codes,uint8_t* scales){
    if(n<1||n>25000000)return -1;
    double s[120];
    for(int j=8;j<120;++j)s[j]=scale(j);
    return parallel(n,threads,[&](int begin,int end){
        for(int i=begin;i<end;++i) {
            double x[16],peak=0;
            for(int j=0;j<16;++j){
                x[j]=expand(src[16*i+j])*128;
                if(!std::isfinite(x[j])){scales[i]=0;return;}
                peak=std::max(peak,std::abs(x[j]));
            }
            int mid=std::min(119,int(std::lower_bound(s+8,s+120,peak/6)-s));
            if(mid>8 && std::abs(s[mid-1]-peak/6)<std::abs(s[mid]-peak/6))--mid;
            double best=1e300;
            int pick=mid;
            for(int idx=std::max(8,mid-5);idx<=std::min(119,mid+5);++idx){
                double error=0,inv=1/s[idx];
                for(double v:x) {
                    double d=std::abs(v)-s[idx]*mag[nearest(std::abs(v)*inv)];
                    error+=d*d;
                }
                if(error<best){best=error;pick=idx;}
            }
            scales[i]=uint8_t(pick);
            auto code=[&](double v){return nearest(std::abs(v)*(1/s[pick]))+(v<0?8:0);};
            for(int j=0;j<8;++j)codes[i*8+j]=code(x[2*j])|(code(x[2*j+1])<<4);
        }
    });
}
extern "C" int fp4_run(int batch,int rows,int width,int threads,const uint16_t* x,const uint8_t* w,const uint8_t* scales,float* out){
    if(batch<1||batch>256||rows<1||rows>262144||width<512||width>12288||width%512)return -1;
    struct Term{double v;int e;};
    std::vector<Term> a;
    try{a.resize(batch*width);}catch(...){return -3;}
    for(int i=0;i<batch*width;++i) {
        int e=(x[i]>>7)&255;
        if(e==255||(!e&&(x[i]&127)))return -4;
        a[i]={expand(x[i]),e?e-127:-300};
    }
    return parallel(rows,threads,[&](int begin,int end){
        for(int r=begin;r<end;++r)for(int b=0;b<batch;++b){
            auto v=a.data()+b*width;
            auto codes=w+size_t(r)*(width/2);
            auto q=scales+r*(width/16);
            float acc=0;
            for(int p=0;p<width;p+=512) {
                double sum=0;
                int running=-600;
                for(int i=p;i<p+512;i+=32){
                    int exp[2];
                    double value[2];
                    for(int h=0;h<2;++h){
                        int k=i+h*16;
                        double terms[16];
                        int level=-300;
                        for(int j=0;j<16;++j){
                            int id=(codes[(k+j)/2]>>(4*(j%2)))&15;
                            auto t=v[k+j];
                            terms[j]=t.v*((id&8)?-mag[id&7]:mag[id&7]);
                            if(terms[j])level=std::max(level,t.e+exp4[id&7]);
                        }
                        double total=0;
                        for(int j=0;j<16;j+=2)total+=odd(terms[j]+terms[j+1],level-16);
                        int s=q[k/16];
                        exp[h]=level+(s>>3)-7;
                        value[h]=total*(8+(s&7))*power((s>>3)-10);
                    }
                    int peak=std::max(exp[0],exp[1]);
                    double pair=odd(value[0],peak-19)+odd(value[1],peak-19);
                    running=std::max(running,peak);
                    sum=odd(sum,running-19)+odd(pair,running-19);
                }
                acc+=float(sum);
            }
            out[size_t(b)*rows+r]=acc;
        }
    });
}
// Positive power-of-two scales for MXFP4. Store two identical E4M3FN scales
// for replay through the 16-wide graph. Return failure outside normal range.
extern "C" int mx4_quant(int n,int threads,const uint16_t* src,uint8_t* codes,uint8_t* scales){
    if(n<1||n>25000000||n%2)return -1;
    return parallel(n/2,threads,[&](int begin,int end){
        for(int i=begin;i<end;++i) {
            double x[32],peak=0;
            for(int j=0;j<32;++j){
                x[j]=expand(src[32*i+j])*256;
                if(!std::isfinite(x[j])){scales[i*2]=0;return;}
                peak=std::max(peak,std::abs(x[j]));
            }
            int exp=peak?std::ilogb(peak)-2:0;
            double best=1e300;
            int pick=exp;
            for(int e=exp-1;e<=exp+1;++e){
                double error=0,inv=power(-e),s=power(e);
                for(double v:x) {
                    double d=std::abs(v)-s*mag[nearest(std::abs(v)*inv)];
                    error+=d*d;
                }
                if(error<best){best=error;pick=e;}
            }
            if(pick< -6||pick>7){scales[i*2]=0;continue;}
            scales[i*2]=scales[i*2+1]=uint8_t((pick+7)*8);
            auto code=[&](double v){return nearest(std::abs(v)*power(-pick))+(v<0?8:0);};
            for(int j=0;j<16;++j)codes[i*16+j]=code(x[2*j])|(code(x[2*j+1])<<4);
        }
    });
}
