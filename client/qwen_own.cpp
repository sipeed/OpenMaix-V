// Short-context Qwen3-4B client. The compiled graphs accept packed buffers.
// Use a new output directory, the verified offsets file and the local W4 file.
#include "npu.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <type_traits>
using namespace std;
namespace fs=std::filesystem;
using Vec=vector<float>;
using Bits=vector<uint16_t>;
using Bytes=vector<char>;

static uint16_t bf(float x) {
    uint32_t u;
    memcpy(&u,&x,4);
    return uint16_t((u+32767+((u>>16)&1))>>16);
}
static float expand(uint16_t v) {
    uint32_t u=uint32_t(v)<<16;
    float x;
    memcpy(&x,&u,4);
    return x;
}
struct Source {
    struct View { const uint16_t *p; size_t n; };
    vector<View> views;
    const uint16_t *get(int i,size_t n) {
        CHECK(i>=0 && size_t(i)<views.size() && views[i].n==n,"weight %d",i);
        return views[i].p;
    }
    const char* map;
    size_t size;
    bool fp4,mx,small;
    explicit Source(fs::path kit) {
        int fd=open((kit/"weights.bin").c_str(),O_RDONLY);
        struct stat s;
        CHECK(fd>=0 && fstat(fd,&s)==0 && (s.st_size==2137224192 || s.st_size==2262920192LL || s.st_size==53806592 || s.st_size==56970752),"weight size");
        size=size_t(s.st_size);
        small=size<100000000;
        string format,more;
        ifstream info(kit/"format.txt");
        if(info)CHECK((info>>format) && !(info>>more),"format file");
        else format=size==2262920192ULL?"fp4":"g128";
        CHECK(format=="mx4" || format=="fp4" || format=="g128","unknown format");
        CHECK((format=="fp4")==(size==2262920192ULL || size==56970752) && (!small || format!="g128"),"weight format");
        mx=format=="mx4";
        fp4=mx || format=="fp4";
        map=static_cast<const char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        CHECK(map!=MAP_FAILED,"weight mapping");
        ifstream idx(kit/"offsets.txt");
        size_t next=0;
        for(int j=0;j<(small?13:398);++j) {
            size_t off,n;
            CHECK(idx>>off>>n,"missing weight %d",j);
            bool matrix=j==0 || (j>=2 && (j-2)%11>=4);
            CHECK(off==next && off%4==0 && off<size && n>0 && n<=size && n%128==0,"invalid weight");
            next+=matrix?n/2+(fp4&&!mx?n/16:(n/128)*4):n*2;
            CHECK(next<=size,"overflow");
            views.push_back({reinterpret_cast<const uint16_t*>(map+off),n});
        }
        string extra;
        CHECK(next==size && !(idx>>extra),"extra offsets");
    }
    ~Source(){munmap(const_cast<char*>(map),size);}
};

// Single-threaded client. Timers exclude kit setup and disk writes.
struct Parts {
    double pack=0,flush=0,guards=0,readback=0,compare=0,elapsed=0;
};
static Parts parts;
static bool skip_guards=false;
struct Packet {
    double started=us();
    char *base;
    size_t cap,pos=0;
    explicit Packet(Buf& b):base(reinterpret_cast<char*>(b.f())),cap(b.n()) {}
    void put(const void* src,size_t n) {
        CHECK(n<=cap-pos,"packet overflow");
        memcpy(base+pos,src,n);
        pos+=n;
    }
    void fill(float a,size_t count) {
        for(size_t i=0;i<count;++i) put(&a,4);
    }
    void narrow(const float* src,size_t count) {
        for(size_t i=0;i<count;++i) {auto v=bf(src[i]);put(&v,2);}
    }
    void finish() {CHECK(pos==cap,"packet size %zu vs %zu",pos,cap);parts.pack+=us()-started;}
};

struct Graph {
    Model m;
    double sync=0;
    size_t calls=0;
    bool rotating=false;
    void open(fs::path kit,string name,bool blocks=false) {
        rotating=blocks;
        m.load((kit/(name+".axmodel")).string());
        CHECK(m.in.size()==1 && m.out.size()==1,"arity");
        auto& input=m.at(m.in,"X");
        auto& output=m.at(m.out,"Y");
        CHECK(input.n()<=6*1024*1024 && output.n()<=65536,"size");
        if(!rotating)alloc(input,input.n());
        alloc(output,output.n());
    }
    Buf& input(){return m.in.front();}
    Vec run() {
        if(!rotating){
            double start=us();
            input().flush();
            parts.flush+=us()-start;
        }
        sync+=m.run();
        ++calls;
        if(!skip_guards){
            auto start=us();
            m.guards();
            parts.guards+=us()-start;
        }
        auto start=us();
        auto& b=m.out.front();
        b.inval();
        Vec y(b.n()/4);
        memcpy(y.data(),b.f(),b.n());
        for(float x:y)CHECK(isfinite(x),"nonfinite output");
        parts.readback+=us()-start;
        return y;
    }
    void close() {
        if(!m.h)return;
        CHECK(!MAIX_ENGINE_DestroyHandle(m.h),"destroy");
        if(!rotating)CHECK(!MAIX_SYS_MemFree(input().b.phyAddr,input().b.pVirAddr),"input free");
        auto& y=m.out.front();
        CHECK(!MAIX_SYS_MemFree(y.b.phyAddr,y.b.pVirAddr),"output free");
        munmap(m.blob,m.size);
    }
};

struct Matrix {
    vector<Graph*> programs;
    int n=0,k=0,cores=0;
    vector<Buf> slots;
    int packet=0;
    bool fp4=false,mx=false,shared=false;
    size_t flushes=0,updated=0,rf=0,rb=0;
    bool fold=false;          // the graphs add this matrix's residual rows themselves
    void init(map<string,Graph>& graphs,int width,int rows,const uint16_t* w,bool kind,bool is_mx,bool with_residual=false) {
        fold=with_residual;
        mx=is_mx;
        fp4=kind;packet=fp4?38400:36352;
        string base="linear"+to_string(width);
        auto& g=graphs.at(base);
        k=width;n=rows;cores=4;
        auto bytes=reinterpret_cast<const char*>(w);
        auto scales=bytes+size_t(n)*k/2;
        int passes=k/512;
        shared=fp4 && g.input().n()==size_t((1024+4*37376)*passes);
        CHECK(k%512==0 && n%128==0 && (shared || g.input().n()==size_t(cores*packet*passes)),"matrix size");
        for(int start=0;start<n;) {
            int tiles=min(8,(n-start+511)/512);
            while(tiles>1 && !graphs.count(base+"x"+to_string(tiles)))--tiles;
            string suffix=(tiles==1?string(""):"x"+to_string(tiles))+(fold?"r":"");
            auto& model=suffix.empty()?g:graphs.at(base+suffix);
            CHECK(model.m.out.front().n()==size_t(2048*tiles),"projection group width");
            if(tiles>1 || fold)CHECK(shared && model.input().n()==size_t((1024+4*tiles*37376)*passes+(fold?2048*tiles:0)),"tile size");
            programs.push_back(&model);
            slots.push_back(model.input());
            Buf& b=slots.back();
            alloc(b,b.n());
            Packet data(b);
            if(shared)data.fill(0,k/2);
            for(int c=0;c<cores*tiles;++c) for(int i=0;i<passes;++i) {
                if(!shared)data.fill(0,256);
                for(int r=0;r<128;++r) {
                    int row=start+128*c+r;
                    if(row<n)data.put(bytes+size_t(row)*(k/2)+256*i,256);
                    else data.fill(0,64);
                }
                data.fill(0,128);
                if(fp4) {
                    for(int h=0;h<16;++h)for(int r=0;r<128;++r){
                        int row=start+128*c+r;
                        const uint8_t unit[2]={56,56};
                        if(row<n && mx){
                            auto e=static_cast<uint8_t>(scales[size_t(row)*(k/32)+16*i+h]);
                            CHECK(e>=113 && e<=126,"MX exponent");
                            uint8_t duplicate[2]={uint8_t((e-112)*8),uint8_t((e-112)*8)};
                            data.put(duplicate,2);
                        }
                        else if(row<n)data.put(scales+size_t(row)*(k/16)+32*i+2*h,2);
                        else data.put(unit,2);
                    }
                } else for(int h=0;h<4;++h)for(int r=0;r<128;++r) {
                    int row=start+128*c+r;
                    if(row<n)data.put(scales+4*(size_t(row)*(k/128)+4*i+h),4);
                    else data.fill(1,1);
                }
            }
            if(fold)data.fill(0,512*tiles);
            data.finish();
            b.flush();
            start+=512*tiles;
        }
    }
    Vec apply(const Vec& x,const Vec* residual=nullptr) {
        CHECK(x.size()==size_t(k),"projection width");
        CHECK(fold==(residual!=nullptr) && (!fold || residual->size()==size_t(n)),"residual use");
        size_t row=0;
        double begin_pack=us();
        Bits bits(k);
        transform(x.begin(),x.end(),bits.begin(),bf);
        parts.pack+=us()-begin_pack;
        Vec result;
        result.reserve(size_t((n+511)/512)*512);
        int passes=k/512;
        size_t index=0;
        for(auto& b:slots) {
            Graph* graph=programs[index++];
            if(shared){
                double stamp=us();
                memcpy(b.f(),bits.data(),k*2);
                parts.pack+=us()-stamp;
                stamp=us();
                b.flush(0,k*2);
                parts.flush+=us()-stamp;
                ++flushes;
                updated+=k*2;
            } else for(int c=0;c<cores;++c) for(int i=0;i<passes;++i) {
                size_t off=(c*passes+i)*packet;
                double stamp=us();
                memcpy(reinterpret_cast<char*>(b.f())+off,bits.data()+512*i,1024);
                parts.pack+=us()-stamp;
                stamp=us();
                b.flush(off,1024);
                parts.flush+=us()-stamp;
                ++flushes;
                updated+=1024;
            }
            if(fold){
                // Rows of this call, in order, times the power of two that the host removes again below: the graph adds
                // them in FP32 to the projection, so the sum after the division is the same as add(x, projection).
                double stamp=us();
                size_t count=graph->m.out.front().n()/4;
                size_t off=b.n()-4*count;
                float* dst=reinterpret_cast<float*>(reinterpret_cast<char*>(b.f())+off);
                for(size_t i=0;i<count;++i)dst[i]=row+i<size_t(n)?(*residual)[row+i]*(mx?256.f:128.f):0.f;
                row+=count;
                parts.pack+=us()-stamp;
                stamp=us();
                b.flush(off,4*count);++rf;rb+=4*count;
                parts.flush+=us()-stamp;
            }
            graph->input()=b;
            Vec y=graph->run();
            CHECK(y.size()>=512 && y.size()<=4096 && y.size()%512==0,"linear output");
            result.insert(result.end(),y.begin(),y.end());
        }
        CHECK(result.size()==size_t((n+511)/512*512),"matrix rows");
        result.resize(n);
        if(fp4)for(auto& v:result)v*=(mx?1.f/256:1.f/128);
        return result;
    }
    void release(){
        for(auto& b:slots)CHECK(!MAIX_SYS_MemFree(b.b.phyAddr,b.b.pVirAddr),"matrix free");
        slots.clear();
    }
};

static Vec to_float(const uint16_t* p,int n) {
    Vec v(n);
    transform(p,p+n,v.begin(),expand);
    return v;
}
static Bytes fixed(fs::path file,size_t n) {
    auto v=slurp(file.c_str());
    CHECK(v.size()==n,"bad length %s",file.c_str());
    return v;
}
struct Layer {
    Vec a,q,k,b;
    Matrix proj[7];
    Bits keys,values;
    void load(Source& w,int i,map<string,Graph>& graphs) {
        int base=2+11*i;
        a=to_float(w.get(base,2560),2560);
        q=to_float(w.get(base+1,128),128);
        k=to_float(w.get(base+2,128),128);
        b=to_float(w.get(base+3,2560),2560);
        int widths[]={2560,2560,2560,4096,2560,2560,9728};
        int rows[]={4096,1024,1024,2560,9728,9728,2560};
        for(int j=0;j<7;++j) {
            int n=rows[j],d=widths[j];
            proj[j].init(graphs,d,n,w.get(base+4+j,size_t(n)*d),w.fp4,w.mx,(j==3||j==6)&&graphs.count("linear9728r"));
        }
        keys.resize(8*128*128);
        values.resize(8*128*128);
    }
};

struct Engine {
    map<string,Graph> graphs;
    vector<Layer> layers;
    Matrix head;
    bool multi=false,combined=false,packed=false,wide=false,folded=false;
    const uint16_t *table=nullptr;
    Vec scale;
    Bytes pos,silu,exp2table,log2table;
    void powers(Packet& p,float exponent) {
        if(log2table.empty())return;
        p.fill(exponent,8);
        p.put(log2table.data(),1728);
        p.put(exp2table.data(),1728);
    }
    size_t steps() const {
        size_t count=0;
        for(auto& entry:graphs)count+=entry.second.calls;
        return count;
    }
    Engine(Source& weights,fs::path kit,int depth,int schedule=0):layers(depth) {
        pos=fixed(kit/"position.f32",128*1024);
        silu=fixed(kit/"silu.bin",1728);
        exp2table=fixed(kit/"exp2.bin",1728);
        for(auto name:{"linear2560","linear4096","linear9728","headrot","score128","value128","rms","add","gate4096","gate1536"})
            graphs[name].open(kit,name,string(name).find("linear")==0);
        combined=fs::exists(kit/"attend128s.axmodel");
        if(combined)graphs["attend128s"].open(kit,"attend128s");
        multi=fs::exists(kit/"linear2560x4.axmodel");
        if(multi){
            CHECK(weights.fp4,"multi requires FP4");
            for(auto name:{"linear2560x2","linear2560x3","linear2560x4","linear4096x2","linear4096x3"})
                graphs[name].open(kit,name,true);
        }
        folded=(schedule==0 || schedule==27) && fs::exists(kit/"linear9728r.axmodel");
        if(folded){
            CHECK(multi,"folded residual requires grouped projections");
            graphs["linear9728r"].open(kit,"linear9728r",true);
        }
        packed=fs::exists(kit/"score4.axmodel");
        if(packed){
            CHECK(multi && !combined,"packed heads require grouped projections and split attention");
            for(auto name:{"rot2","score4","value2","gate4"})graphs[name].open(kit,name);
        }
        wide=schedule!=37 && fs::exists(kit/"linear2560x8.axmodel");
        if(wide){
            CHECK(packed && fs::exists(kit/"log2.bin"),"wide requires packed table mode");
            for(auto name:{"linear2560x8","linear4096x5","linear9728x2"})
                graphs[name].open(kit,name,true);
        }
        if(folded){
            CHECK(packed && fs::exists(kit/"log2.bin"),"residual requires packed tables");
            if(wide){
                for(auto name:{"linear4096x5r","linear9728x2r"})graphs[name].open(kit,name,true);
            }else{
                for(auto name:{"linear4096x2r","linear4096x3r"})graphs[name].open(kit,name,true);
            }
        }
        if(fs::exists(kit/"log2.bin")){
            CHECK(packed,"power tables require packed heads");
            log2table=fixed(kit/"log2.bin",1728);
        }
        table=weights.get(0,(weights.small?128u:151936u)*2560);
        scale=to_float(weights.get(1,2560),2560);
        for(int i=0;i<depth;++i)layers[i].load(weights,i,graphs);
        if(depth==36)head.init(graphs,2560,151936,table,weights.fp4,weights.mx);
    }
    Vec rms(const Vec& x,const Vec& gain) {
        Graph& m=graphs.at("rms");
        Packet p(m.input());
        p.put(x.data(),x.size()*4);
        p.put(gain.data(),gain.size()*4);
        p.fill(1.f/2560,8);p.fill(1e-6f,8);powers(p,-0.5f);p.finish();
        Vec y=m.run();
        CHECK(y.size()==2560,"norm output");
        return y;
    }
    Vec add(const Vec& x,const Vec& y) {
        Graph& m=graphs.at("add");
        Packet p(m.input());
        p.put(x.data(),x.size()*4);p.put(y.data(),y.size()*4);p.finish();
        auto z=m.run();
        CHECK(z.size()==2560,"add output");
        return z;
    }
    Vec gated(const Vec& g,const Vec& u) {
        CHECK(g.size()==9728 && u.size()==9728,"gate inputs");
        Vec out;
        if(packed){
            auto& m=graphs.at("gate4");
            Packet p(m.input());
            for(int i=0;i<9728;i+=2432){
                p.put(g.data()+i,2432*4);p.put(u.data()+i,2432*4);p.put(silu.data(),silu.size());
            }
            p.finish();
            out=m.run();
            CHECK(out.size()==9728,"gate4 output");
            return out;
        }
        for(int i=0;i<9728;i+=4096) {
            int n=min(4096,9728-i);
            Graph& m=graphs.at("gate"+to_string(n));
            Packet p(m.input());
            p.put(g.data()+i,n*4);p.put(u.data()+i,n*4);p.put(silu.data(),silu.size());p.finish();
            Vec y=m.run();
            CHECK(y.size()==size_t(n),"gate output");
            out.insert(out.end(),y.begin(),y.end());
        }
        return out;
    }
    Bits rotate(const Vec& x,const Vec& gain,int t) {
        CHECK(x.size()%512==0 && gain.size()==128,"head input");
        Graph& m=graphs.at(packed?"rot2":"headrot");
        int heads=packed?8:4;
        CHECK(x.size()%(heads*128)==0,"rotary width");
        Bits out;
        for(size_t start=0;start<x.size();start+=heads*128) {
            Packet p(m.input());
            for(int j=0;j<4;++j) {
                auto row=x.data()+start+(packed?256:128)*j;
                p.put(row,512);
                p.put(gain.data(),512);
                p.fill(1.f/128,8);p.fill(1e-6f,8);
                p.put(pos.data()+t*1024,1024);
                if(packed)p.put(row+128,512);
                powers(p,-0.5f);
            }
            p.finish();
            Vec y=m.run();
            CHECK(y.size()==256u*heads,"head rotation");
            for(int i=0;i<heads;++i)for(int j=0;j<128;++j)out.push_back(bf(y[i*256+128+j]));
        }
        return out;
    }
    Vec packed_attention(Layer& l,const Bits& q,int t) {
        Vec out;
        for(int base=0;base<8;base+=4){
            auto& sm=graphs.at("score4");
            Packet p(sm.input());
            for(int g=base;g<base+4;++g){
                p.put(q.data()+g*512,256);
                p.put(l.keys.data()+g*16384,32768);
                p.fill(0,128);p.fill(1,128);p.fill(float(log2(exp(1.0))/sqrt(128.0)),128);
                p.put(q.data()+g*512+128,768);
            }
            p.finish();
            auto scores=sm.run();
            CHECK(scores.size()==2048,"score4 output");
            for(int h=0;h<16;++h){
                auto a=scores.data()+128*h;
                float peak=*max_element(a,a+t+1);
                for(int j=0;j<128;++j)a[j]=j<=t?max(-120.f,a[j]-peak):-100.f;
            }
            auto& vm=graphs.at("value2");
            for(int off=0;off<4;off+=2){
                Packet r(vm.input());
                for(int i=0;i<4;++i){
                    auto a=scores.data()+off*512+i*256;
                    r.put(a,512);r.fill(0,1);r.fill(1,7);
                    r.put(exp2table.data(),1728);r.fill(1,128);
                    r.put(l.values.data()+(base+off+i/2)*16384,32768);r.fill(0,128);r.fill(1,128);
                    r.put(a+128,512);
                    powers(r,-1.f);
                }
                r.finish();
                auto z=vm.run();
                CHECK(z.size()==2048,"value2 output");
                for(int i=0;i<8;++i){
                    float total=0;
                    for(int j=0;j<128;++j){
                        float prob=z[i*256+j];
                        CHECK(prob>=0 && (j<=t || prob<1e-10f),"mask");
                        total+=prob;
                    }
                    CHECK(abs(total-1)<1e-4f,"softmax sum");
                    out.insert(out.end(),z.begin()+256*i+128,z.begin()+256*i+256);
                }
            }
        }
        return out;
    }
    Vec attend(Layer& l,const Bits& q,const Bits& k,const Vec& v,int t) {
        CHECK(q.size()==4096 && k.size()==1024 && v.size()==1024 && t<128,"kv input");
        Vec out;
        for(int g=0;g<8;++g) {
            auto keys=l.keys.data()+g*16384;
            auto values=l.values.data()+g*16384;
            memcpy(keys+t*128,k.data()+g*128,256);
            for(int i=0;i<128;++i)values[128*i+t]=bf(v[128*g+i]);
            if(packed)continue;
            if(combined) {
                Graph& a=graphs.at("attend128s");
                Packet joined(a.input());
                const float factor=float(log2(exp(1.0))/sqrt(128.0));
                for(int i=0;i<4;++i) {
                    joined.put(q.data()+(g*4+i)*128,256);
                    joined.put(keys,32768);
                    joined.fill(0,128);joined.fill(1,128);joined.fill(factor/2,128);
                    joined.fill(0,t+1);joined.fill(-120,127-t);
                    joined.fill(0,1);joined.fill(1,7);
                    joined.put(exp2table.data(),1728);joined.fill(1,128);
                    joined.put(values,32768);joined.fill(0,128);joined.fill(1,128);
                }
                joined.finish();
                auto z=a.run();
                CHECK(z.size()==1536,"attention size");
                for(int i=0;i<4;++i) {
                    auto row=z.begin()+384*i;
                    float peak=*max_element(row,row+t+1)*factor;
                    CHECK(peak>=-200 && peak<=240,"attention range");
                    double total=0,unused=0;
                    for(int j=0;j<128;++j) {
                        float prob=row[128+j];
                        CHECK(prob>=0,"probability");
                        total+=prob;
                        if(j>t)unused+=prob;
                    }
                    CHECK(abs(total-1)<1e-4 && unused<1e-9,"attention mass");
                    out.insert(out.end(),row+256,row+384);
                }
                continue;
            }
            Graph& sm=graphs.at("score128");
            Packet p(sm.input());
            for(int i=0;i<4;++i) {
                p.put(q.data()+(g*4+i)*128,256);p.put(keys,32768);
                p.fill(0,128);p.fill(1,128);p.fill(float(log2(exp(1.0))/sqrt(128.0)),128);
            }
            p.finish();
            auto scores=sm.run();
            CHECK(scores.size()==512,"attention scores");
            Graph& vm=graphs.at("value128");
            Packet r(vm.input());
            for(int i=0;i<4;++i) {
                float *a=scores.data()+i*128;
                float peak=*max_element(a,a+t+1);
                for(int j=0;j<128;++j)a[j]=j<=t?max(-120.f,a[j]-peak):-100.f;
                r.put(a,512);r.fill(0,1);r.fill(1,7);
                r.put(exp2table.data(),1728);r.fill(1,128);
                r.put(values,32768);r.fill(0,128);r.fill(1,128);
            }
            r.finish();
            auto z=vm.run();
            CHECK(z.size()==1024,"attention output");
            for(int i=0;i<4;++i) {
                float total=0;
                for(int j=0;j<128;++j) {
                    float prob=z[i*256+j];
                    CHECK(prob>=0 && (j<=t || prob<1e-10f),"mask");
                    total+=prob;
                }
                CHECK(abs(total-1)<1e-4f,"softmax sum");
                out.insert(out.end(),z.begin()+256*i+128,z.begin()+256*i+256);
            }
        }
        if(packed)return packed_attention(l,q,t);
        return out;
    }
    Vec block(Layer& l,const Vec& x,int t) {
        auto a=rms(x,l.a);
        auto q=rotate(l.proj[0].apply(a),l.q,t);
        auto k=rotate(l.proj[1].apply(a),l.k,t);
        auto y=attend(l,q,k,l.proj[2].apply(a),t);
        auto h=folded?l.proj[3].apply(y,&x):add(x,l.proj[3].apply(y));
        auto b=rms(h,l.b);
        auto g=l.proj[4].apply(b);
        auto u=l.proj[5].apply(b);
        return folded?l.proj[6].apply(gated(g,u),&h):add(h,l.proj[6].apply(gated(g,u)));
    }
    ~Engine() {
        for(auto& pair:graphs)pair.second.close();
        for(auto& l:layers)for(auto& p:l.proj)p.release();
        head.release();
    }
};

static Vec embedding(Source& weights,Engine& e,unsigned id,int t){
    auto code=reinterpret_cast<const uint8_t*>(e.table);
    auto scale=code+(weights.small?128u:151936u)*1280;
    Vec x(2560);
    for(unsigned j=0;j<2560;++j){
        auto idx=2560*(weights.small?unsigned(t):id)+j;
        float factor;
        int val=(code[idx/2]>>(4*(idx%2)))&15;
        if(weights.fp4){
            constexpr float levels[]={0,.5,1,1.5,2,3,4,6};
            int s=weights.mx?(int(scale[idx/32])-112)*8:scale[idx/16];
            CHECK(s>=8 && s<=119,"scale code");
            factor=ldexpf(float(8+(s&7)),(s>>3)-(weights.mx?18:17));
            x[j]=(val&8?-1:1)*levels[val&7]*factor;
        } else {
            memcpy(&factor,scale+4*(idx/128),4);
            x[j]=((val^8)-8)*factor;
        }
    }
    return x;
}

// One weight mapping and three independent engines, each with its own cache.
// Every order occurs once. Time only the forward pass and its exact comparison.
static int compare8(fs::path kit,fs::path reference){
    constexpr int depth=8,length=8;
    auto prompt=fixed(kit/"prompt.i32",96);
    auto want=fixed(reference,4*(31*36*2560+8*151936));
    Source weights(kit);
    CHECK(weights.fp4 && !weights.mx && !weights.small,"full NV kit required");
    for(auto name:{"linear2560x8","linear9728r","linear4096x5r","linear9728x2r","score4"})
        CHECK(fs::exists(kit/(string(name)+".axmodel")),"both kit required");
    CHECK(fs::exists(kit/"log2.bin"),"table kit required");
    npu_open();
    {
        double start=us();
        Engine a(weights,kit,depth,37),b(weights,kit,depth,29),c(weights,kit,depth,27);
        CHECK(a.packed && !a.wide && !a.folded && b.wide && !b.folded && c.wide && c.folded,"schedule");
        printf("setup_us %.1f\n",us()-start);fflush(stdout);
        const int order[6][3]={{37,29,27},{29,27,37},{27,37,29},{27,29,37},{29,37,27},{37,27,29}};
        for(int r=0;r<6;++r)for(int j=0;j<3;++j){
            int k=order[r][j];
            Engine& e=k==37?a:k==29?b:c;
            for(auto& l:e.layers){
                fill(l.keys.begin(),l.keys.end(),0);
                fill(l.values.begin(),l.values.end(),0);
            }
            for(auto& g:e.graphs)g.second.sync=0;
            parts=Parts{};
            auto before=e.steps();
            size_t checked=0;
            start=us();
            for(int t=0;t<length;++t){
                unsigned id;
                memcpy(&id,prompt.data()+4*t,4);
                CHECK(id<151936,"token");
                auto x=embedding(weights,e,id,t);
                for(int i=0;i<depth;++i){
                    x=e.block(e.layers[i],x,t);
                    const char* ref=want.data()+size_t(t*36+i)*10240;
                    CHECK(x.size()==2560,"shape");
                    if(memcmp(x.data(),ref,10240)){
                        size_t z=0;
                        while(z<x.size() && !memcmp(x.data()+z,ref+4*z,4))++z;
                        CHECK(false,"different position %d layer %d index %zu",t,i,z);
                    }
                    checked+=10240;
                }
            }
            double elapsed=us()-start;
            auto calls=e.steps()-before;
            double sync=0;
            for(auto& g:e.graphs)sync+=g.second.sync;
            CHECK(calls==size_t(k*depth*length) && checked==655360 && sync>0 && sync<=elapsed,"timing");
            printf("round %d slot %d schedule %d calls %zu checked %zu elapsed_us %.1f sync_us %.1f\n",
                   r,j,k,calls,checked,elapsed,sync);fflush(stdout);
        }
    }
    CHECK(!MAIX_ENGINE_Deinit(),"engine close");
    CHECK(!MAIX_SYS_Deinit(),"sys close");
    return 0;
}

static int bench_run(fs::path kit,fs::path dest,fs::path prompt_file,int warmup_runs,const string& expect_tokens_path){
    CHECK(warmup_runs>=0 && warmup_runs<=5,"warmup runs");
    auto bytes=fs::file_size(prompt_file);
    CHECK(bytes>=8 && bytes<=516 && bytes%4==0,"prompt length");
    auto packet=fixed(prompt_file,bytes);
    int max_predictions=0;
    memcpy(&max_predictions,packet.data(),4);
    int prompt_count=int(bytes/4)-1;
    CHECK(max_predictions>=1 && max_predictions<=129-prompt_count,"context capacity");
    Bytes prompt(packet.begin()+4,packet.end());
    for(int i=0;i<prompt_count;++i){
        unsigned word;
        memcpy(&word,prompt.data()+4*i,4);
        CHECK(word<151936,"prompt token");
    }
    vector<int> expected_tokens;
    if(!expect_tokens_path.empty()){
        ifstream ef(expect_tokens_path);
        CHECK(bool(ef),"expected tokens file %s",expect_tokens_path.c_str());
        string tok_s;
        while(ef>>tok_s){
            CHECK(!tok_s.empty() && tok_s.size()<=6,"expected token format");
            int tok=0;
            for(char ch:tok_s){
                CHECK(ch>='0' && ch<='9',"expected token digit");
                tok=tok*10+(ch-'0');
            }
            CHECK(tok>=0 && tok<151936,"expected token id");
            expected_tokens.push_back(tok);
            CHECK(int(expected_tokens.size())<=max_predictions,"too many expected tokens");
        }
        CHECK(ef.eof(),"expected tokens read error");
        CHECK(!expected_tokens.empty(),"empty expected tokens file");
    }
    CHECK(fs::create_directory(dest),"new output directory required");
    Source weights(kit);
    CHECK(!weights.small,"full kit required for bench");
    npu_open();
    {
        skip_guards=true;
        double init=us();
        Engine e(weights,kit,36);
        printf("init_us %.1f\n",us()-init);
        int count=prompt_count+max_predictions-1;
        auto reset_engine=[&](){
            for(auto& l:e.layers){
                fill(l.keys.begin(),l.keys.end(),0);
                fill(l.values.begin(),l.values.end(),0);
                for(auto& p:l.proj){p.flushes=0;p.updated=0;p.rf=0;p.rb=0;}
            }
            e.head.flushes=0;e.head.updated=0;e.head.rf=0;e.head.rb=0;
            for(auto& g:e.graphs){g.second.sync=0;g.second.calls=0;}
            parts=Parts{};
        };
        auto check_all_guards=[&](){
            size_t checked=0;
            for(auto& pair:e.graphs){
                if(!pair.second.rotating){
                    CHECK(pair.second.input().intact(),"bench guard input %s",pair.first.c_str());
                    ++checked;
                }
                for(auto& ob:pair.second.m.out){
                    CHECK(ob.intact(),"bench guard output %s",pair.first.c_str());
                    ++checked;
                }
            }
            for(size_t li=0;li<e.layers.size();++li)
                for(size_t pi=0;pi<7;++pi)
                    for(size_t si=0;si<e.layers[li].proj[pi].slots.size();++si){
                        CHECK(e.layers[li].proj[pi].slots[si].intact(),"bench guard layer %zu proj %zu slot %zu",li,pi,si);
                        ++checked;
                    }
            for(size_t si=0;si<e.head.slots.size();++si){
                CHECK(e.head.slots[si].intact(),"bench guard head slot %zu",si);
                ++checked;
            }
            return checked;
        };
        double warmup_total=0;
        vector<vector<int>> warmup_tokens;
        size_t guards_checked=0;
        for(int w=0;w<warmup_runs;++w){
            reset_engine();
            double ws=us();
            unsigned id=0;
            vector<int> wt;
            for(int t=0;t<count;++t){
                if(t<prompt_count)memcpy(&id,prompt.data()+t*4,4);
                auto x=embedding(weights,e,id,t);
                for(int layer=0;layer<36;++layer)x=e.block(e.layers[layer],x,t);
                bool emit=t>=prompt_count-1;
                if(emit){
                    x=e.head.apply(e.rms(x,e.scale));
                    id=unsigned(max_element(x.begin(),x.end())-x.begin());
                    wt.push_back(int(id));
                    if(id==151645 || id==151643)break;
                }
            }
            warmup_total+=us()-ws;
            guards_checked=check_all_guards();
            warmup_tokens.push_back(std::move(wt));
        }
        printf("warmup_runs %d warmup_us %.1f\n",warmup_runs,warmup_total);
        reset_engine();
        unsigned id=0;
        vector<int> generated;
        double prefill_us=0,decode_us=0;
        int decode_steps=0;
        for(int t=0;t<count;++t){
            if(t<prompt_count)memcpy(&id,prompt.data()+t*4,4);
            CHECK(id<151936,"token");
            auto start=us();
            auto before=e.steps();
            auto x=embedding(weights,e,id,t);
            for(int layer=0;layer<36;++layer)x=e.block(e.layers[layer],x,t);
            bool emit=t>=prompt_count-1;
            if(emit){
                x=e.head.apply(e.rms(x,e.scale));
                id=unsigned(max_element(x.begin(),x.end())-x.begin());
                generated.push_back(int(id));
            }
            auto dt=us()-start;
            parts.elapsed+=dt;
            if(t<prompt_count)prefill_us+=dt;
            else {decode_us+=dt;++decode_steps;}
            auto steps=e.steps()-before;
            CHECK(steps==size_t(36*((e.wide?29:e.packed?37:(e.multi?54:93))-(e.combined?8:0)-(e.folded?2:0))+(emit?(e.wide?39:e.multi?76:298):0)),"calls %zu",steps);
            printf("position %d calls %zu us %.1f predicted %d\n",t,steps,dt,emit?int(id):-1);
            fflush(stdout);
            bool end=emit && (id==151645 || id==151643);
            if(end || t==count-1){
                printf("generation prompt %d predicted %zu stop %s\n",prompt_count,generated.size(),end?"eos":"limit");
                printf("tokens");
                for(int tok:generated)printf(" %d",tok);
                printf("\n");
                double tok_s=decode_steps>0 && decode_us>0?double(decode_steps)*1e6/decode_us:0.0;
                printf("bench_summary prefill_us %.1f decode_steps %d decode_us %.1f decode_tok_s %.4f\n",
                       prefill_us,decode_steps,decode_us,tok_s);
                break;
            }
        }
        // Outside timed loop: always verify every non-rotating input, output, proj slot, and head slot intact(),
        // plus warmup vs timed token identity and optional strict-generate expected tokens.
        guards_checked=check_all_guards();
        for(size_t w=0;w<warmup_tokens.size();++w)
            CHECK(warmup_tokens[w]==generated,"bench warmup %zu tokens differ from timed run",w);
        if(!expected_tokens.empty())
            CHECK(generated==expected_tokens,"bench tokens differ from strict generate expected tokens");
        printf("bench_guards_checked %zu expected_tokens_checked %zu note guards_deferred_not_standalone_correctness\n",
               guards_checked,expected_tokens.size());
        size_t flushes=e.head.flushes,updated=e.head.updated;
        for(auto& l:e.layers)for(auto& p:l.proj){flushes+=p.flushes;updated+=p.updated;}
        printf("projection_flushes %zu bytes %zu\n",flushes,updated);
        if(e.folded){
            size_t rf=0,rb=0;
            for(auto& l:e.layers)for(auto& p:l.proj){rf+=p.rf;rb+=p.rb;}
            printf("residual_flushes %zu bytes %zu\n",rf,rb);
        }
        double sync=0;
        for(auto& pair:e.graphs)sync+=pair.second.sync;
        double rest=parts.elapsed-sync-parts.pack-parts.flush-parts.guards-parts.readback-parts.compare;
        CHECK(rest>=0,"overlapping timers");
        printf("parts_us pack %.1f flush %.1f guards %.1f readback %.1f compare %.1f other %.1f\n",
               parts.pack,parts.flush,parts.guards,parts.readback,parts.compare,rest);
        for(auto& pair:e.graphs)printf("%s %zu sync_us %.1f\n",pair.first.c_str(),pair.second.calls,pair.second.sync);
        skip_guards=false;
    }
    CHECK(!MAIX_ENGINE_Deinit(),"engine close");
    CHECK(!MAIX_SYS_Deinit(),"sys close");
    return 0;
}

int main(int argc,char** argv) {
    if(argc==4 && string(argv[2])=="compare8")return compare8(argv[1],argv[3]);
    if((argc>=5 && argc<=7) && string(argv[3])=="bench"){
        int warm=1;
        if(argc>=6){
            string s=argv[5];
            CHECK(s.size()==1 && s[0]>='0' && s[0]<='5',"warmup runs 0..5");
            warm=s[0]-'0';
        }
        string exp=argc==7?string(argv[6]):string();
        return bench_run(argv[1],argv[2],argv[4],warm,exp);
    }
    CHECK(argc>=4 && argc<=6,"usage: qwen_own KIT NEW_OUT layer1|layer2|first|full|measure|generate|bench [PRIVATE_REFERENCE or PROMPT_FILE [PROMPT_REFERENCE or WARMUP_RUNS [EXPECTED_TOKENS]]]");
    fs::path kit=argv[1],dest=argv[2];
    string mode=argv[3];
    bool measure=mode=="measure",generate=mode=="generate";
    int prompt_count=24,max_predictions=8;
    Bytes prompt;
    if(generate){
        CHECK(argc>=5,"prompt file required");
        auto bytes=fs::file_size(argv[4]);
        CHECK(bytes>=8 && bytes<=516 && bytes%4==0,"prompt length");
        auto packet=fixed(argv[4],bytes);
        memcpy(&max_predictions,packet.data(),4);
        prompt_count=int(bytes/4)-1;
        CHECK(max_predictions>=1 && max_predictions<=129-prompt_count,"context capacity");
        prompt.assign(packet.begin()+4,packet.end());
        for(int i=0;i<prompt_count;++i){
            unsigned word;
            memcpy(&word,prompt.data()+4*i,4);
            CHECK(word<151936,"prompt token");
        }
    }
    CHECK(!measure || argc==5,"measure requires a private reference");
    CHECK(generate || measure || mode=="layer1"||mode=="layer2"||mode=="first"||mode=="full","mode");
    Bytes reference;
    size_t cursor=0;
    CHECK(generate || argc<=5,"extra argument");
    if(generate && argc==6){
        const size_t initial=size_t(prompt_count-1)*36*2560*4;
        const size_t step=(36*2560+151936)*4;
        auto n=fs::file_size(argv[5]);
        CHECK(n>=initial+step && n<=initial+step*max_predictions && (n-initial)%step==0,"prompt reference length");
        reference=fixed(argv[5],n);
    }
    if(!generate && argc==5){
        CHECK(mode=="full" || measure,"reference mode");
        reference=fixed(argv[4],4*(31*36*2560+8*151936));
    }
    struct Error {int pos,layer;size_t count;double rel,cosine,peak;};
    vector<Error> summary;
    if(measure)summary.reserve(1124);
    unsigned reference_choice=0;
    auto verify=[&](const Vec& row,int t,int layer){
        if(reference.empty())return;
        auto stamp=us();
        size_t n=row.size()*sizeof(float);
        CHECK(cursor+n<=reference.size(),"reference length");
        const char* want=reference.data()+cursor;
        if(measure){
            double xx=0,yy=0,xy=0,diff=0,peak=0;
            float best=0;
            size_t different=0;
            for(size_t j=0;j<row.size();++j){
                float ref;
                memcpy(&ref,want+4*j,4);
                CHECK(isfinite(ref)&&isfinite(row[j]),"nonfinite comparison");
                if(layer==36 && (j==0 || ref>best)){best=ref;reference_choice=unsigned(j);}
                double x=ref,y=row[j],d=x-y;
                xx+=x*x;yy+=y*y;xy+=x*y;diff+=d*d;
                peak=max(peak,abs(d));
                different+=memcmp(want+4*j,row.data()+j,4)!=0;
            }
            CHECK(xx>0 && yy>0,"zero norm");
            summary.push_back({t,layer,different,sqrt(diff/xx),xy/sqrt(xx*yy),peak});
        } else if(memcmp(want,row.data(),n)){
            size_t j=0;
            while(j<row.size() && !memcmp(want+j*4,row.data()+j,4))++j;
            CHECK(false,"different position %d layer %d index %zu",t,layer,j);
        }
        cursor+=n;
        parts.compare+=us()-stamp;
    };
    int depth=mode.substr(0,5)=="layer"?1:36;
    int count=depth==1?(mode=="layer2"?2:1):(mode=="first"?24:31);
    CHECK(fs::create_directory(dest),"new output directory required");
    if(generate)count=prompt_count+max_predictions-1;
    else prompt=fixed(kit/"prompt.i32",96);
    Source weights(kit);
    CHECK(!weights.small || (depth==1 && count<=2),"partial kit only supports layer1 and layer2");
    npu_open();
    {
        double init=us();
        Engine e(weights,kit,depth);
        printf("init_us %.1f\n",us()-init);
        parts=Parts{};
        unsigned id=0;
        for(int t=0;t<count;++t) {
            if(t<prompt_count)memcpy(&id,prompt.data()+t*4,4);
            CHECK(id<151936,"token");
            auto start=us();
            auto before=e.steps();
            auto x=embedding(weights,e,id,t);
            for(int layer=0;layer<depth;++layer){
                x=e.block(e.layers[layer],x,t);
                verify(x,t,layer);
            }
            bool emit=depth==36 && t>=prompt_count-1;
            if(emit) {
                x=e.head.apply(e.rms(x,e.scale));
                verify(x,t,36);
                id=unsigned(max_element(x.begin(),x.end())-x.begin());
            }
            auto dt=us()-start;
            parts.elapsed+=dt;
            auto steps=e.steps()-before;
            CHECK(steps==size_t(depth*((e.wide?29:e.packed?37:(e.multi?54:93))-(e.combined?8:0)-(e.folded?2:0))+(emit?(e.wide?39:e.multi?76:298):0)),"calls %zu",steps);
            auto file=dest/(to_string(t)+".f32");
            if(!measure && !generate)spit(file.string(),x.data(),x.size()*4);
            printf("position %d calls %zu us %.1f predicted %d\n",t,steps,dt,emit?int(id):-1);
            if(measure){
                size_t rows=36+size_t(emit);
                CHECK(summary.size()==size_t(t+1)*36+size_t(max(0,t-22)),"comparison count");
                for(size_t k=summary.size()-rows;k<summary.size();++k){
                    const auto& r=summary[k];
                    printf("compare %d %d %zu %.9g %.9g %.9g\n",r.pos,r.layer,r.count,r.rel,r.cosine,r.peak);
                }
            }
            fflush(stdout);
            if(measure && emit)CHECK(id==reference_choice,"choice differs at %d",t);
            bool end=emit && (id==151645 || id==151643);
            if(generate && (end || t==count-1))
                printf("generation prompt %d predicted %d stop %s\n",prompt_count,t-prompt_count+2,end?"eos":"limit");
            if(end)break;
        }
        CHECK(cursor==reference.size(),"incomplete run");
        if(measure){
            CHECK(summary.size()==1124,"comparison rows");
            printf("compared_bytes %zu\n",cursor);
        } else if(cursor)printf("verified_bytes %zu\n",cursor);
        size_t flushes=e.head.flushes,updated=e.head.updated;
        for(auto& l:e.layers)for(auto& p:l.proj){flushes+=p.flushes;updated+=p.updated;}
        printf("projection_flushes %zu bytes %zu\n",flushes,updated);
        if(e.folded){
            size_t rf=0,rb=0;
            for(auto& l:e.layers)for(auto& p:l.proj){rf+=p.rf;rb+=p.rb;}
            printf("residual_flushes %zu bytes %zu\n",rf,rb);
        }
        double sync=0;
        for(auto& pair:e.graphs)sync+=pair.second.sync;
        double rest=parts.elapsed-sync-parts.pack-parts.flush-parts.guards-parts.readback-parts.compare;
        CHECK(rest>=0,"overlapping timers");
        printf("parts_us pack %.1f flush %.1f guards %.1f readback %.1f compare %.1f other %.1f\n",
               parts.pack,parts.flush,parts.guards,parts.readback,parts.compare,rest);
        for(auto& pair:e.graphs)printf("%s %zu sync_us %.1f\n",pair.first.c_str(),pair.second.calls,pair.second.sync);
    }
    CHECK(!MAIX_ENGINE_Deinit(),"engine close");
    CHECK(!MAIX_SYS_Deinit(),"sys close");
}
