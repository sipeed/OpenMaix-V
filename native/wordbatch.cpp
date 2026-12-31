// A bounded streaming cross-check for synthetic, little-endian control words.
// Reads only raw eight-byte words on standard input (no external container format).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct Field { unsigned shift, width; };
struct Schema { unsigned n; Field f[8]; };
constexpr Schema empty{0,{}};
constexpr Schema layouts[] = {
  empty, // NOP
  {3,{{8,5},{16,8},{32,32}}}, // LDI
  {8,{{8,1},{15,6},{21,1},{22,1},{24,6},{32,9},{41,1},{48,16}}},
  {1,{{8,8}}}, {1,{{32,32}}},
  {4,{{8,1},{9,1},{15,6},{32,32}}}, {2,{{15,6},{32,32}}},
  {6,{{8,6},{15,6},{23,1},{24,6},{30,2},{32,32}}},
  {5,{{8,5},{13,5},{18,8},{26,6},{32,32}}},
  empty, {1,{{8,16}}},
  {4,{{8,2},{15,6},{24,6},{32,32}}},
  {4,{{8,6},{15,6},{24,6},{32,32}}},
  empty, empty, {4,{{8,1},{24,6},{32,9},{41,1}}}
};
static_assert(sizeof(layouts)/sizeof(Schema)==16,"missing opcode");

int main(int argc,char** argv) {
    const bool dump=argc==2 && strcmp(argv[1],"--fields")==0;
    if (argc!=1 && !dump) return 2;
    unsigned char block[32768];
    unsigned long long n=0,sums[16]={},counts[16]={},extras=0;
    for (;;) {
        const size_t bytes=fread(block,1,sizeof block,stdin);
        if (ferror(stdin) || bytes%8) {
            fprintf(stderr,"input error or truncated word\n");
            return 2;
        }
        if (!bytes) break;
        for (size_t i=0;i<bytes;i+=8) {
            uint64_t word=0;
            for (unsigned j=0;j<8;j++) word|=uint64_t(block[i+j])<<(8*j);
            unsigned tag=word&255;
            if (tag && (tag<161 || tag>175)) {
                fprintf(stderr,"unknown operation at word %llu\n",n);
                return 2;
            }
            unsigned id=tag ? tag-160 : 0;
            const auto& spec=layouts[id];
            uint64_t rebuilt=tag, mask=255;
            if (dump) printf("%u",tag);
            for (unsigned k=0;k<spec.n;k++) {
                auto f=spec.f[k];
                uint64_t m=(uint64_t(1)<<f.width)-1;
                uint64_t x=(word>>f.shift)&m;
                if ((mask&(m<<f.shift)) || x>m) return 3;
                mask|=m<<f.shift;
                rebuilt|=x<<f.shift;
                sums[id]+=x*(k+1);
                if (dump) printf(" %llu",(unsigned long long)x);
            }
            uint64_t other=word&~mask;
            if ((rebuilt|other)!=word) return 3;
            if (dump) printf(" %llu\n",(unsigned long long)other);
            extras+=(other!=0);
            n++;
            counts[id]++;
        }
    }
    if (!n) return 2;
    if (!dump) {
        printf("%llu %llu\n",n,extras);
        for (unsigned i=0;i<16;i++) printf("%llu %llu\n",counts[i],sums[i]);
    }
    return fflush(stdout)==0 ? 0 : 2;
}
