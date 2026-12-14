#include "native_qwen4_ple_ids.h"
#include "native_qwen4_embed.h"

/* config.json and steering.safetensors, layers.1.ple.ple_embedding.
 * Head offsets are exclusive prefix sums of the unpadded vocabulary sizes. */
enum { EOS=248044 };
static const uint64_t mult[]={23703573157769,20109073645365,8052911324071};
static const uint32_t sizes[]={
    10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
    10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339
};

void native_qwen4_ple_ids_init(native_qwen4_ple_ids *s) {
    if (s) *s=(native_qwen4_ple_ids){.history={EOS,EOS}};
}

int native_qwen4_ple_ids_next(native_qwen4_ple_ids *s,uint32_t position,
    uint32_t token,uint32_t ids[16]) {
    if (!s || !ids || s->pending || position!=s->position || position==UINT32_MAX ||
        token>=NATIVE_QWEN4_EMBED_VOCAB) return 0;

    /* EOS itself sees the preceding segment. Only a previous EOS masks
     * older history. All valid products (and their XOR) fit signed int64
     * for this checkpoint, so unsigned remainder matches NumPy exactly. */
    uint32_t prev=s->history[1],older=prev==EOS ? EOS : s->history[0];
    uint64_t bigram=token*mult[0] ^ prev*mult[1];
    uint64_t trigram=bigram ^ older*mult[2];
    uint32_t offset=0;
    for (unsigned i=0;i<16;i++) {
        ids[i]=offset+(uint32_t)((i<8 ? bigram : trigram)%sizes[i]);
        offset+=sizes[i];
    }
    s->token=token;
    s->pending=1;
    return 1;
}

int native_qwen4_ple_ids_finish(native_qwen4_ple_ids *s,uint32_t position,int accept) {
    if (!s || !s->pending || position!=s->position || (accept!=0 && accept!=1)) return 0;
    if (accept) {
        s->history[0]=s->history[1];
        s->history[1]=s->token;
        s->position++;
    }
    s->token=s->pending=0;
    return 1;
}
