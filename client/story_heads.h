// Opt-in single- or multi-core attention for the fixed eight-step example.
static_assert(STORY_HEADS==1 || STORY_HEADS==2 || STORY_HEADS==4 || STORY_HEADS==8,"unsupported number of heads per call");
static constexpr int per_token=21+40/STORY_HEADS;
Model attention;
Bytes exponent,position;
void auxiliary(const fs::path& dir) {
    auto read=[&](const char* name,Bytes& data,size_t size) {
        std::ifstream stream(dir/name,std::ios::binary);
        data.resize(size);
        stream.read(reinterpret_cast<char*>(data.data()),size);
        ensure(stream && stream.peek()==EOF,"attention data");
    };
    read("exponent.bin",exponent,1728);
    read("position.bin",position,8192);
}
Vec rotate(const Vec& x,int layer,int pos) {
    ensure(x.size()==64 && cursor+17408<=weights.size(),"rotate size");
    Vec v=x;
    v.insert(v.end(),scale.begin()+64*(1+2*layer),scale.begin()+64*(2+2*layer));
    v.insert(v.end(),8,1.f/64);
    v.insert(v.end(),8,1e-5f);
    Bytes data(v.size()*4);
    memcpy(data.data(),v.data(),data.size());
    auto ptr=weights.begin()+cursor;
    data.insert(data.end(),ptr,ptr+17408);
    for(int row=0;row<128;++row) {
        auto first=ptr+128*(row^1);
        data.insert(data.end(),first,first+128);
    }
    data.insert(data.end(),ptr+16384,ptr+17408);
    data.insert(data.end(),position.begin()+1024*pos,position.begin()+1024*(pos+1));
    cursor+=17408;
    return run(qkv,data,0,128);
}
Vec attend(const Vec& qkv,int pos,float key[8][32],float value[8][32]) {
    std::copy_n(qkv.data()+64,32,key[pos]);
    std::copy_n(qkv.data()+96,32,value[pos]);
    Vec result(64);
    for(int start=0;start<8;start+=STORY_HEADS) {
        Bytes data;
        constexpr int queries=STORY_HEADS==8?2:1;
        data.reserve((STORY_HEADS/queries)*(2336+32*queries));
        for(int h=start;h<start+STORY_HEADS;h+=queries) {
            Vec v(qkv.begin()+8*h,qkv.begin()+8*(h+queries));
            v.reserve(152+8*queries);
            int offset=8*(h/2);
            for(int p=0;p<8;++p)for(int j=0;j<8;++j)v.push_back(key[p][offset+j]);
            for(int j=0;j<8;++j)for(int p=0;p<8;++p)v.push_back(value[p][offset+j]);
            v.insert(v.end(),8,float(std::log2(std::exp(1.0))/std::sqrt(8.0)));
            for(int i=0;i<8;++i)v.push_back(i<=pos?0.f:-100.f);
            v.push_back(0.f);
            v.insert(v.end(),7,1.f);
            size_t previous=data.size();
            data.resize(previous+4*v.size());
            memcpy(data.data()+previous,v.data(),4*v.size());
            data.insert(data.end(),exponent.begin(),exponent.end());
        }
        auto y=run(attention,data,0,24*STORY_HEADS);
        for(int b=0;b<STORY_HEADS;++b) {
            float total=0;
            for(int i=0;i<8;++i) {
                float score=y[24*b+i],prob=y[24*b+8+i];
                ensure(std::abs(score)*0.51007f<60.f && prob>=0 && (i<=pos||prob<1e-10f),"attention range");
                total+=prob;
            }
            ensure(std::abs(total-1.f)<1e-4f,"normalization");
            std::copy_n(y.data()+24*b+16,8,result.data()+8*(start+b));
        }
    }
    return result;
}
