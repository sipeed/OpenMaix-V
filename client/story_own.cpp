// Model-specific runner. Define STORY_CPU for a host-only numeric reference.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <vector>
#ifndef STORY_CPU
#include "npu.h"
#endif
using Vec = std::vector<float>;
using Bytes = std::vector<unsigned char>;
namespace fs = std::filesystem;
static void ensure(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
static uint16_t narrow(float x) {
    uint32_t u;
    memcpy(&u,&x,4);
    return (u+32767+((u>>16)&1))>>16;
}
#ifdef STORY_CPU
static float wide(const unsigned char* p) {
    uint32_t u=uint32_t(p[0])<<16 | uint32_t(p[1])<<24;
    float x;
    memcpy(&x,&u,4);
    return x;
}
#endif
#ifdef STORY_FUSED
#include "story_fused.h"
#else
struct Tile {
    int k=0, blocks=1;
#ifndef STORY_CPU
    Model device;
#endif
    void init(const fs::path& dir,int width,int count=1) {
        k=width;
        blocks=count;
#ifndef STORY_CPU
        std::string name=blocks==1?"project"+std::to_string(k):"group"+std::to_string(blocks);
        device.load((dir/(name+".axmodel")).string());
        ensure(device.in.size()==1 && device.out.size()==1,"arity");
        auto& x=device.at(device.in,"X");
        auto& y=device.at(device.out,"Y");
        ensure(x.n()==size_t(2*k+blocks*(256*k+1024)) && y.n()==size_t(512*blocks),"size");
        alloc(x,x.n());
        alloc(y,y.n());
#else
        (void)dir;
#endif
    }
    void apply(const Vec& a,const unsigned char* w,float* y) {
        ensure(a.size()<=size_t(k),"width");
        Bytes data(2*k+blocks*(256*k+1024));
        for (size_t i=0;i<a.size();++i) {
            uint16_t v=narrow(a[i]);
            memcpy(data.data()+2*i,&v,2);
        }
        memcpy(data.data()+2*k,w,blocks*(256*k+1024));
#ifdef STORY_CPU
        for(int r=0;r<128*blocks;++r) {
            double sum=0;
            for(int j=0;j<k;++j)
                sum+=double(wide(data.data()+2*j))*wide(w+1024*(r/128)+2*(r*k+j));
            y[r]=float(sum);
        }
#else
        auto& input=device.in.front();
        auto& output=device.out.front();
        memcpy(input.f(),data.data(),data.size());
        input.flush();
        device.run();
        device.guards();
        output.inval();
        memcpy(y,output.f(),512*blocks);
#endif
        for(int r=0;r<128*blocks;++r) ensure(std::isfinite(y[r]),"nonfinite projection");
    }
};
struct Net {
    Tile small,large;
#ifdef STORY_GROUPS
    Tile gate,head;
    static constexpr int per_token=21;
#else
    static constexpr int per_token=34;
#endif
    Vec table,scale;
    Bytes weights;
    size_t cursor=0;
    int calls=0;
    explicit Net(const fs::path& dir): table(512*64),scale(11*64),weights(889600-4*(table.size()+scale.size())) {
        std::ifstream stream(dir/"weights.bin",std::ios::binary);
        stream.read(reinterpret_cast<char*>(table.data()),table.size()*4);
        stream.read(reinterpret_cast<char*>(scale.data()),scale.size()*4);
        stream.read(reinterpret_cast<char*>(weights.data()),weights.size());
        ensure(stream && stream.peek()==EOF,"weights");
        small.init(dir,64);
        large.init(dir,192);
#ifdef STORY_GROUPS
        gate.init(dir,64,3);
        head.init(dir,64,4);
#endif
    }
    Vec project(const Vec& a,int n) {
        Tile* chosen=a.size()==64?&small:&large;
#ifdef STORY_GROUPS
        if(n==344) chosen=&gate;
        if(n==512) chosen=&head;
#endif
        Tile& tile=*chosen;
        Vec y((n+127)/128*128);
        for(int r=0;r<n;r+=128*tile.blocks) {
            size_t bytes=tile.blocks*(256*tile.k+1024);
            ensure(cursor+bytes<=weights.size(),"weight bounds");
            tile.apply(a,weights.data()+cursor,y.data()+r);
            cursor+=bytes;
            ++calls;
        }
        y.resize(n);
        return y;
    }
    Vec norm(const Vec& x,int group) const {
        double sum=0;
        for(float v:x) sum+=double(v)*v;
        double gain=1/std::sqrt(sum/64+1e-5);
        Vec y(64);
        for(int i=0;i<64;++i) y[i]=float(x[i]*gain*scale[group*64+i]);
        return y;
    }
};
#endif
static void rotate_pairs(float* v,int n,int pos) {
    for(int i=0;i<n;i+=2) {
        double t=pos/std::pow(10000.,(i%8)/8.);
        double a=v[i], b=v[i+1];
        v[i]=float(a*std::cos(t)-b*std::sin(t));
        v[i+1]=float(b*std::cos(t)+a*std::sin(t));
    }
}
struct Cache {
    float key[8][32]{},value[8][32]{};
    Vec attend(Vec& qkv,int pos) {
        rotate_pairs(qkv.data(),96,pos);
        std::copy_n(qkv.data()+64,32,key[pos]);
        std::copy_n(qkv.data()+96,32,value[pos]);
        Vec result(64);
        for(int h=0;h<8;++h) {
            int offset=(h/2)*8;
            double score[8]{};
            for(int p=0;p<=pos;++p) {
                for(int d=0;d<8;++d) score[p]+=double(qkv[8*h+d])*key[p][offset+d];
                score[p]/=std::sqrt(8.);
            }
            double best=*std::max_element(score,score+pos+1),sum=0;
            for(int p=0;p<=pos;++p) sum+=(score[p]=std::exp(score[p]-best));
            for(int d=0;d<8;++d) {
                double v=0;
                for(int p=0;p<=pos;++p) v+=score[p]*value[p][offset+d];
                result[8*h+d]=float(v/sum);
            }
        }
        return result;
    }
};
int main(int argc,char** argv) try {
    ensure(argc==4,"story_own DIR NEW_OUT STEPS");
    int steps=std::stoi(argv[3]);
    ensure(steps>=1 && steps<=8,"1..8 steps");
    ensure(fs::create_directory(argv[2]),"output must be new");
    std::ofstream trace(fs::path(argv[2])/"trace.f32",std::ios::binary);
    ensure(bool(trace),"trace");
#ifndef STORY_CPU
    npu_open();
#ifdef STORY_HEADS
    puts("backend=client API with rotation and attention, host cache and argmax");
#else
    puts("backend=client API projections, host attention");
#endif
#else
    puts("backend=CPU");
#endif
    Net net(argv[1]);
    Cache cache[5]{};
    int id=1;
    for(int p=0;p<steps;++p) {
        auto start=std::chrono::steady_clock::now();
        net.cursor=0;
        net.calls=0;
        auto first=net.table.begin()+id*64;
        Vec x(first,first+64);
        for(int i=0;i<5;++i) {
#ifdef STORY_FUSED
#ifdef STORY_HEADS
            Vec qkv=net.rotate(x,i,p);
            x=net.residual(net.attend(qkv,p,cache[i].key,cache[i].value),x,net.out);
#else
            Vec qkv=net.normalized(x,1+2*i,net.qkv);
            x=net.residual(cache[i].attend(qkv,p),x,net.out);
#endif
            Vec g=net.normalized(x,2+2*i,net.gate);
            x=net.residual(g,x,net.down);
#else
            Vec qkv=net.project(net.norm(x,1+2*i),128);
            Vec part=net.project(cache[i].attend(qkv,p),64);
            for(int j=0;j<64;++j) x[j]+=part[j];
            Vec g=net.project(net.norm(x,2+2*i),344);
            for(int j=0;j<172;++j) g[j]=float(double(g[j])*g[j+172]/(1+std::exp(-double(g[j]))));
            g.resize(172);
            part=net.project(g,64);
            for(int j=0;j<64;++j) x[j]+=part[j];
#endif
        }
#ifdef STORY_FUSED
        Vec y=net.normalized(x,0,net.head);
#else
        Vec y=net.project(net.norm(x,0),512);
#endif
        ensure(net.cursor==net.weights.size() && net.calls==Net::per_token,"schedule");
        int next=int(std::max_element(y.begin(),y.end())-y.begin());
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        printf("step=%d input=%d next=%d calls=%d ms=%.3f\n",p,id,next,net.calls,ms);
        fflush(stdout);
        for(auto& c:cache) {
            trace.write(reinterpret_cast<char*>(c.key[p]),128);
            trace.write(reinterpret_cast<char*>(c.value[p]),128);
        }
        trace.write(reinterpret_cast<char*>(y.data()),2048);
        trace.flush();
        ensure(bool(trace),"write");
        id=next;
    }
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
