#include <assert.h>
#include "undo.h"
static unsigned char ring[ple_rows*row_bytes],gold[sizeof ring];
static void put(unsigned char *r,unsigned p) {
    memset(r+((p+9)%10)*row_bytes,1+p%251,row_bytes);
}
int main(void) {
    q4_undo u;
    for (unsigned start=64;start<74;start++) {
        for (unsigned i=0;i<sizeof ring;i++) gold[i]=ring[i]=(i*17+i/row_bytes)%251;
        unsigned p=start;
        for(unsigned n=0;n<300;n++){
            unsigned keep=1+n%3;
            q4_snapshot(&u,ring,p);
            for(unsigned i=0;i<3;i++)put(ring,p+i);
            for(unsigned i=0;i<keep;i++)put(gold,p+i);
            assert(!q4_rollback(&u,ring,p,0) && !q4_rollback(&u,ring,p,4));
            assert(q4_rollback(&u,ring,p,keep));
            assert(!memcmp(ring,gold,sizeof ring));
            p+=keep;
        }
    }
}
