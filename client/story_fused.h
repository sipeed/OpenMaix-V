// Included by story_own.cpp when STORY_FUSED is defined.
struct Net {
    Model qkv,out,gate,down,head;
#ifdef STORY_HEADS
#include "story_heads.h"
#else
    static constexpr int per_token=21;
#endif
    Vec table,scale;
    Bytes weights,lut;
    size_t cursor=0;
    int calls=0;
    explicit Net(const fs::path& dir):table(512*64),scale(11*64),weights(889600-4*(table.size()+scale.size())),lut(1728) {
        std::ifstream stream(dir/"fused.bin",std::ios::binary);
        stream.read(reinterpret_cast<char*>(table.data()),table.size()*4);
        stream.read(reinterpret_cast<char*>(scale.data()),scale.size()*4);
        stream.read(reinterpret_cast<char*>(weights.data()),weights.size());
        ensure(stream && stream.peek()==EOF,"packed weights");
        std::ifstream coeff(dir/"silu.bin",std::ios::binary);
        coeff.read(reinterpret_cast<char*>(lut.data()),lut.size());
        ensure(coeff && coeff.peek()==EOF,"activation table");
        auto load=[&](Model& m,const char* name) {
            m.load((dir/name).string());
            ensure(m.in.size()==1 && m.out.size()==1,"arity");
            auto& x=m.at(m.in,"X");
            auto& y=m.at(m.out,"Y");
            ensure(x.n()<=98304 && y.n()<=2048,"graph capacity");
            alloc(x,x.n());
            alloc(y,y.n());
        };
#ifdef STORY_HEADS
        auxiliary(dir);
        load(qkv,"rotate.axmodel");
        load(attention,("attend"+std::to_string(STORY_HEADS)+".axmodel").c_str());
#else
        load(qkv,"qkv.axmodel");
#endif
        load(out,"out.axmodel");
        load(gate,"gate.axmodel");
        load(down,"down.axmodel");
        load(head,"head.axmodel");
    }
    Vec run(Model& m,Bytes& data,size_t weight_size,size_t count) {
        ensure(cursor+weight_size<=weights.size(),"weight bounds");
        auto& x=m.in.front();
        auto& y=m.out.front();
        ensure(x.n()==data.size()+weight_size && y.n()==count*4,"packed shape");
        data.insert(data.end(),weights.begin()+cursor,weights.begin()+cursor+weight_size);
        cursor+=weight_size;
        memcpy(x.f(),data.data(),data.size());
        x.flush();
        m.run();
        m.guards();
        y.inval();
        ++calls;
        Vec v(count);
        memcpy(v.data(),y.f(),count*4);
        for(float a:v) ensure(std::isfinite(a),"nonfinite result");
        return v;
    }
    Vec normalized(const Vec& x,int group,Model& m) {
        ensure(x.size()==64 && group>=0 && group<=10,"normalization arguments");
        Vec v=x;
        v.insert(v.end(),scale.begin()+64*group,scale.begin()+64*(group+1));
        v.insert(v.end(),8,1.f/64);
        v.insert(v.end(),8,1e-5f);
        Bytes data(v.size()*4);
        memcpy(data.data(),v.data(),data.size());
        if(&m==&gate)data.insert(data.end(),lut.begin(),lut.end());
        size_t blocks=&m==&gate?3:(&m==&head?4:1);
        return run(m,data,blocks*17408,&m==&gate?192:blocks*128);
    }
    Vec residual(const Vec& a,const Vec& x,Model& m) {
        size_t k=&m==&out?64:192;
        ensure(a.size()==k && x.size()==64,"residual arguments");
        Bytes data(2*k+256);
        for(size_t i=0;i<k;++i) {
            uint16_t t=narrow(a[i]);
            memcpy(data.data()+2*i,&t,2);
        }
        memcpy(data.data()+2*k,x.data(),256);
        return run(m,data,k*256+1024,64);
    }
};
