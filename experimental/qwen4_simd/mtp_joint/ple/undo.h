#pragma once
#include <string.h>
#include <stdint.h>
enum { row_bytes=8192*2, ple_rows=10 };
typedef struct { unsigned char before[2][row_bytes]; } q4_undo;
static inline unsigned q4_slot_for(uint32_t pos,unsigned i) {
    return (pos%ple_rows+9+i)%ple_rows;
}
static inline void q4_snapshot(q4_undo *u,const unsigned char *ring,uint32_t pos) {
    // The anchor always commits. Only its two successors may need undo.
    for (unsigned i=1;i<3;i++)
        memcpy(u->before[i-1],ring+row_bytes*q4_slot_for(pos,i),row_bytes);
}
static inline int q4_rollback(const q4_undo *u,unsigned char *ring,uint32_t pos,unsigned keep) {
    if (keep<1 || keep>3) return 0;
    for (unsigned i=keep;i<3;i++)
        memcpy(ring+row_bytes*q4_slot_for(pos,i),u->before[i-1],row_bytes);
    return 1;
}
