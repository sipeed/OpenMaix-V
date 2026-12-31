// branch_skip only. Use the original X and W from one input directory.
// Run in a dedicated process. Keep one model, context and set of buffers.
#include "npu.h"
int main(int argc,char **argv) {
    CHECK(argc==4,"switch_flag MODEL INPUT_DIR NEW_OUTPUT_DIR");
    const std::string dir=argv[2],out=argv[3];
    const size_t n=256, bytes=n*n*sizeof(float);
    static_assert(sizeof(float)==4);
    const auto x=slurp(dir+"/X.bin"), w=slurp(dir+"/W.bin");
    CHECK(x.size()==bytes && w.size()==bytes,"expected two FP32 256x256 matrices");
    std::vector<float> gold[2];
    gold[0].resize(n*n);
    gold[1].resize(n*n);
    memcpy(gold[0].data(),x.data(),bytes);
    for(size_t i=0;i<n;i++) for(size_t j=0;j<n;j++){
        size_t k=i*n+j;
        float weight;
        memcpy(&weight,w.data()+4*k,4);
        CHECK(weight==(j==(i+1)%n ? 1.f:0.f),"bad permutation");
        float v=gold[0][k];
        CHECK(v>=0 && v<=99 && v==floorf(v),"expected exact integer input");
        gold[1][i*n+(j+32)%n]=v;
    }
    CHECK(gold[0]!=gold[1],"ambiguous input");
    CHECK(!mkdir(out.c_str(),0755),"output directory must be new");
    npu_open();
    Model m;
    m.load(argv[1]);
    CHECK(m.in.size()==3 && m.out.size()==1,"wrong graph");
    Buf &flag=m.at(m.in,"flag"), &X=m.at(m.in,"X"), &W=m.at(m.in,"W"), &Y=m.at(m.out,"Y");
    CHECK(flag.n()==4 && flag.type==MAIX_ENGINE_DT_SINT32,"flag");
    for(Buf *b:{&X,&W,&Y}) {
        CHECK(b->n()==bytes && b->type==MAIX_ENGINE_DT_FLOAT32,"matrix");
        alloc(*b,bytes);
    }
    alloc(flag,4);
    memcpy(X.b.pVirAddr,x.data(),bytes); X.flush();
    memcpy(W.b.pVirAddr,w.data(),bytes); W.flush();
    FILE *fp=fopen((out+"/calls.csv").c_str(),"w");
    CHECK(fp,"csv");
    fprintf(fp,"call,kind,flag,us,correct\n");
    const int32_t order[]={0,1,1,0,1,0,0,1};
    for(int i=0;i<208;i++){
        int32_t f=order[i%8];
        memcpy(flag.b.pVirAddr,&f,4);
        flag.flush();
        double t=m.run();
        Y.inval();
        bool ok=!memcmp(Y.b.pVirAddr,gold[f].data(),bytes);
        fprintf(fp,"%d,%s,%d,%.3f,%d\n",i,i<8?"warm":"timed",int(f),t,int(ok));
        CHECK(!fflush(fp) && ok && t>0,"call %d flag %d",i,int(f));
        if(i<8) spit(out+"/Y"+std::to_string(i)+".bin",Y.b.pVirAddr,bytes);
    }
    CHECK(!fclose(fp),"close");
    CHECK(!MAIX_ENGINE_DestroyHandle(m.h),"destroy");
    for(Buf *b:{&X,&W,&Y,&flag}) CHECK(!MAIX_SYS_MemFree(b->b.phyAddr,b->b.pVirAddr),"free");
    CHECK(!munmap(m.blob,m.size),"unmap");
    MAIX_ENGINE_Deinit();
    MAIX_SYS_Deinit();
    puts("208/208 calls correct");
}
