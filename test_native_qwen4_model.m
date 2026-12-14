// Construct a model around a CPU workspace without invoking Metal setup.
#include "native_qwen4_model.m"
#include "native_qwen4_ple_ids.h"
#include <assert.h>

enum { Drain=1,Cache,Runtime,Bind,Workspace,Decoder };
static int fail,cache_live,ple_live,decoder_live;
static unsigned windows;
static native_qwen4_workspace workspace;
struct native_qwen4_token_cache { unsigned pos; };
struct native_qwen4_ple_runtime { native_qwen4_ple_ids ids; };
struct native_qwen4_decode { native_qwen4_decode_bindings b; unsigned pos; };

native_qwen4_token_cache *native_qwen4_token_cache_create(void *d,unsigned cap,size_t budget) {
    assert(!cache_live && !ple_live && !decoder_live && cap==2 && budget==(168<<20));
    if (fail==Cache) return NULL;
    cache_live=1;
    return calloc(1,sizeof(native_qwen4_token_cache));
}
void native_qwen4_token_cache_destroy(native_qwen4_token_cache *c) {
    assert(cache_live && !decoder_live);
    cache_live=0;
    free(c);
}
native_qwen4_ple_runtime *native_qwen4_ple_runtime_create(void *d,const char *root,size_t budget,
    const char *lookup,const char *project,const char *conv,char *error,size_t n) {
    assert(!ple_live && cache_live && budget==NATIVE_QWEN4_PLE_RUNTIME_BYTES);
    assert(!strcmp(root,"pack") && !strcmp(lookup,"L") && !strcmp(project,"P") && !strcmp(conv,"C"));
    if (fail==Runtime) return NULL;
    native_qwen4_ple_runtime *p=malloc(sizeof(*p));
    native_qwen4_ple_ids_init(&p->ids);
    ple_live=1;
    return p;
}
void native_qwen4_ple_runtime_destroy(native_qwen4_ple_runtime *p) {
    assert(ple_live && !decoder_live);
    ple_live=0;
    free(p);
}
static int encode(void *ctx,void *cmd,unsigned pos,void *hidden) { return 1; }
int native_qwen4_ple_runtime_bind(native_qwen4_ple_runtime *p,native_qwen4_workspace *w) {
    assert(w==&workspace && !w->decode.ple && !w->blocks[1].ple && !w->blocks[1].ple_context);
    assert(!w->tail.norm_weight && !w->tail.down_weight && !w->tail.up_weight);
    if (fail==Bind) return 0;
    w->decode.ple=w->blocks[1].ple_context=p;
    w->blocks[1].ple=encode;
    w->tail.norm_weight=w->tail.down_weight=w->tail.up_weight=p;
    return 1;
}
int native_qwen4_workspace_bind(native_qwen4_workspace *w) {
    assert(w==&workspace && w->blocks[1].ple && w->decode.ple==w->blocks[1].ple_context);
    return fail!=Workspace;
}
native_qwen4_decode *native_qwen4_decode_create(const native_qwen4_decode_bindings *b) {
    assert(!decoder_live && b->ple && b->prefix->cache && b->moe==(void *)&workspace);
    if (fail==Decoder) return NULL;
    decoder_live=1;
    windows++;
    native_qwen4_decode *s=calloc(1,sizeof(*s));
    s->b=*b;
    return s;
}
int native_qwen4_decode_destroy(native_qwen4_decode *s) {
    assert(decoder_live && cache_live && ple_live);
    if (fail==Drain) return 0;
    decoder_live=0;
    free(s);
    return 1;
}
int native_qwen4_decode_step(native_qwen4_decode *s,unsigned pos,unsigned token,uint32_t *next) {
    assert(s && decoder_live && !fail);
    if (pos!=s->pos || pos>=s->b.capacity) return 0;
    native_qwen4_ple_runtime *p=s->b.ple;
    assert(s->b.prefix->cache->pos++==pos);
    if (!pos) assert(p->ids.history[0]==248044 && p->ids.history[1]==248044);
    uint32_t ids[16];
    assert(native_qwen4_ple_ids_next(&p->ids,pos,token,ids));
    assert(native_qwen4_ple_ids_finish(&p->ids,pos,1));
    *next=ids[8]%1000;
    s->pos++;
    return 1;
}
void native_qwen4_workspace_destroy(native_qwen4_workspace *w) {
    assert(w==&workspace && !cache_live && !ple_live && !decoder_live);
}
int native_qwen4_moe_init_destroy(native_qwen4_moe_init *s) {
    assert(s==(void *)&workspace && !decoder_live);
    return 1;
}
#define UNUSED_OWNER(name) void native_qwen4_##name##_destroy(native_qwen4_##name *s) {assert(0);}
UNUSED_OWNER(layers_init)
UNUSED_OWNER(head)
UNUSED_OWNER(hc_bank)
UNUSED_OWNER(hc_project)
UNUSED_OWNER(vocab)
UNUSED_OWNER(hc_mix)
UNUSED_OWNER(hc_combine)
UNUSED_OWNER(embed)

int main(void) {
    assert(!native_qwen4_model_reset(NULL));
    for (int fault=0;fault<=Decoder;fault++) {
        workspace=(native_qwen4_workspace){0};
        workspace.decode.capacity=2;
        workspace.decode.prefix=&workspace.prefix;
        workspace.decode.moe=(void *)&workspace;
        native_qwen4_model *m=calloc(1,sizeof(*m));
        m->w=&workspace;
        m->experts=(void *)&workspace;
        m->root=strdup("pack");
        m->lookup=@"L"; m->project_src=@"P"; m->conv=@"C";
        windows=0;
        assert(start_window(m));
        uint32_t next,first=0;
        for (unsigned i=0;i<32;i++) {
            assert(native_qwen4_model_step(m,0,17,&next,NULL));
            if (!i) first=next;
            assert(next==first);
            assert(native_qwen4_model_step(m,1,2000+i,&next,NULL));
            assert(!native_qwen4_model_step(m,2,11,&next,NULL));
            assert(native_qwen4_model_reset(m));
            assert(windows==i+2 && m->experts==(void *)&workspace);
            assert(!native_qwen4_model_step(m,1,11,&next,NULL));
        }
        if (!fault) {
            assert(native_qwen4_model_close(m));
            continue;
        }
        fail=fault;
        assert(!native_qwen4_model_reset(m));
        assert(!native_qwen4_model_step(m,0,11,&next,NULL));
        assert(!native_qwen4_model_reset(m));
        if (fail==Drain) {
            assert(!native_qwen4_model_close(m));
            assert(cache_live && ple_live && decoder_live);
        }
        fail=0;
        assert(native_qwen4_model_close(m));
    }
}
