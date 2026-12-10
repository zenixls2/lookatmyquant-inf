#include "native_dflash2.h"
#ifdef DFLASH2_METAL
#include "native_dflash2_metal.h"
#endif
#include "checkpoint_json.h"
#include "tensor_store.h"
#include "tensor_numeric.h"
#include "native_norm_reference.h"
#include <Accelerate/Accelerate.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { H = DFLASH2_HIDDEN, L = DFLASH2_BLOCK, F = 6912, D = 128,
       Q = 32 * D, K = 8 * D, G = H / 16, C = 4 * G,
       R = 256, T = 16, N = 5, WINDOW = 2048, KEEP = WINDOW - L };
typedef struct {
    const tensor *base, *projection;
} convolution;
typedef struct {
    const tensor *q, *k, *v, *o, *qn, *kn, *an, *mn, *gate, *up, *down;
    convolution ac, mc;
    float *keys, *values;
} layer;
struct native_dflash2 {
    tensor_store weights;
#ifdef DFLASH2_METAL
    void *metal;
#endif
    const tensor *fc, *hn, *norm, *selector, *pre, *suc;
    layer layers[N];
    size_t count;
    uint64_t end;
};

static int matches(json_object *obj, const char *key, const char *literal) {
    json_object *value = NULL, *expected = json_tokener_parse(literal);
    int ok = expected && json_object_object_get_ex(obj, key, &value) &&
        json_object_equal(value, expected);
    if (expected) json_object_put(expected);
    return ok;
}

static int config_ok(const char *path) {
    json_object *root = checkpoint_json_load(path), *df = NULL, *rope = NULL;
    int ok = root &&
        matches(root,"architectures","[\"DFlash2DraftModel\"]") &&
        matches(root,"hidden_size","2304") && matches(root,"vocab_size","201024") &&
        matches(root,"num_hidden_layers","5") && matches(root,"num_attention_heads","32") &&
        matches(root,"num_key_value_heads","8") && matches(root,"head_dim","128") &&
        matches(root,"intermediate_size","6912") && matches(root,"num_target_layers","48") &&
        matches(root,"sliding_window","2048") && matches(root,"rms_norm_eps","0.000001") &&
        matches(root,"attention_bias","false") && matches(root,"hidden_act","\"silu\"") &&
        matches(root,"is_causal","false") && matches(root,"layer_types",
            "[\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"sliding_attention\"]") &&
        json_object_object_get_ex(root,"rope_parameters",&rope) &&
        matches(rope,"rope_theta","10000.0") && matches(rope,"rope_type","\"default\"") &&
        json_object_object_get_ex(root,"dflash_config",&df) &&
        matches(df,"block_size","8") && matches(df,"conv_group_size","16") &&
        matches(df,"conv_kernel_size","2") && matches(df,"mask_token_id","200056") &&
        matches(df,"selector_rank","256") && matches(df,"selector_top_k","16") &&
        matches(df,"selector_softcap_mode","\"after_correction\"") &&
        matches(df,"final_logit_softcapping","30.0") &&
        matches(df,"target_layer_ids","[5,23,41,48]");
    if (root) json_object_put(root);
    return ok;
}

static const tensor *bind(const tensor_store *store, const char *name,
                          size_t a, size_t b, size_t c) {
    const tensor *t = tensor_store_find(store, name);
    size_t rank = c ? 3 : b ? 2 : 1;
    if (!t || strcmp(t->dtype,"BF16") || t->rank != rank || t->shape[0] != a ||
        (b && t->shape[1] != b) || (c && t->shape[2] != c)) return NULL;
    return t;
}

native_dflash2 *native_dflash2_open(const char *config, const char *weights) {
    if (!config || !weights || !config_ok(config)) return NULL;
    native_dflash2 *m = calloc(1,sizeof(*m));
    if (!m) return NULL;
    if (!tensor_store_safetensors(&m->weights,weights)) goto fail;
#define B(dst,name,a,b,c) do { if (!(dst = bind(&m->weights,name,a,b,c))) goto fail; } while (0)
    B(m->fc,"fc.weight",H,4*H,0);
    B(m->hn,"hidden_norm.weight",H,0,0);
    B(m->norm,"norm.weight",H,0,0);
    B(m->selector,"candidate_selector.hidden_projection.weight",R,H,0);
    B(m->pre,"candidate_selector.predecessor_codebook",DFLASH2_VOCAB,R,0);
    B(m->suc,"candidate_selector.successor_codebook",DFLASH2_VOCAB,R,0);
    for (int i=0; i<N; ++i) {
        layer *l = &m->layers[i];
        char name[128];
#define LB(dst,suffix,a,b,c) do { snprintf(name,sizeof(name),"layers.%d.%s",i,suffix); B(dst,name,a,b,c); } while (0)
        LB(l->q,"self_attn.q_proj.weight",Q,H,0);
        LB(l->k,"self_attn.k_proj.weight",K,H,0);
        LB(l->v,"self_attn.v_proj.weight",K,H,0);
        LB(l->o,"self_attn.o_proj.weight",H,Q,0);
        LB(l->qn,"self_attn.q_norm.weight",D,0,0);
        LB(l->kn,"self_attn.k_norm.weight",D,0,0);
        LB(l->an,"input_layernorm.weight",H,0,0);
        LB(l->mn,"post_attention_layernorm.weight",H,0,0);
        LB(l->gate,"mlp.gate_proj.weight",F,H,0);
        LB(l->up,"mlp.up_proj.weight",F,H,0);
        LB(l->down,"mlp.down_proj.weight",H,F,0);
        LB(l->ac.base,"attention_conv.base_kernel",2,2,H);
        LB(l->ac.projection,"attention_conv.kernel_projection.weight",C,H,0);
        LB(l->mc.base,"mlp_conv.base_kernel",2,2,H);
        LB(l->mc.projection,"mlp_conv.kernel_projection.weight",C,H,0);
        l->keys = malloc(WINDOW*K*sizeof(float));
        l->values = malloc(WINDOW*K*sizeof(float));
        if (!l->keys || !l->values) goto fail;
    }
#undef LB
#undef B
    return m;
fail:
    native_dflash2_close(m);
    return NULL;
}

native_dflash2 *native_dflash2_open_metal(const char *config, const char *weights,
                                          const char *library, int quantize) {
#ifdef DFLASH2_METAL
    native_dflash2 *m=native_dflash2_open(config,weights);
    if (!m) return NULL;
    m->metal=dflash2_metal_create(&m->weights,library,quantize);
    if (!m->metal) { native_dflash2_close(m); return NULL; }
    for (int i=0;i<N;++i) {
        free(m->layers[i].keys); free(m->layers[i].values);
        m->layers[i].keys=NULL; m->layers[i].values=NULL;
    }
    return m;
#else
    (void)config; (void)weights; (void)library; (void)quantize;
    return NULL;
#endif
}
void native_dflash2_close(native_dflash2 *m) {
    if (!m) return;
#ifdef DFLASH2_METAL
    dflash2_metal_destroy(m->metal);
#endif
    for (int i=0; i<N; ++i) { free(m->layers[i].keys); free(m->layers[i].values); }
    tensor_store_free(&m->weights);
    free(m);
}
void native_dflash2_reset(native_dflash2 *m) {
    if (m) { m->count=0; m->end=0; }
}

/* Decode a bounded tile, then reuse it for all activation rows in SGEMM. */
static int project(const tensor *t, const float *x, size_t rows, float *out) {
    if (!t || t->rank!=2 || strcmp(t->dtype,"BF16") || !x || !out ||
        !rows || rows>INT_MAX || t->shape[0]>INT_MAX || t->shape[1]>INT_MAX ||
        !t->shape[0] || !t->shape[1]) return 0;
    int n=(int)t->shape[0], k=(int)t->shape[1], tile=128;
    if ((size_t)k > SIZE_MAX / (tile*sizeof(float))) return 0;
    float *w=malloc((size_t)tile*k*sizeof(float));
    if (!w) return 0;
    for (int j=0; j<n; j+=tile) {
        int take=n-j<tile?n-j:tile;
        tensor_bf16_to_f32((const uint16_t *)t->data+(size_t)j*k,w,(size_t)take*k);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,(int)rows,take,k,1,x,k,w,k,0,out+j,n);
    }
    free(w);
    return 1;
}
int native_dflash2_project(native_dflash2 *m,const char *name,const float *x,size_t rows,float *out) {
    return m && name && project(tensor_store_find(&m->weights,name),x,rows,out);
}
static void norm(const tensor *t,float *x,size_t rows,size_t width) {
    float w[H];
    tensor_bf16_to_f32((const uint16_t *)t->data,w,width);
    native_rms_norm(x,rows,width,w,1e-6f,x);
}
static void rope(float *x,size_t rows,size_t heads,uint64_t start) {
    for (size_t r=0;r<rows;++r) for (size_t j=0;j<D/2;++j) {
        double theta=(double)(start+r)*pow(10000.0,-(double)(2*j)/D);
        float cs=(float)cos(theta), sn=(float)sin(theta);
        for (size_t h=0;h<heads;++h) {
            float *p=x+(r*heads+h)*D;
            float a=p[j],b=p[j+D/2];
            p[j]=a*cs-b*sn; p[j+D/2]=a*sn+b*cs;
        }
    }
}

int native_dflash2_push(native_dflash2 *m,const float *taps,size_t rows,uint64_t start) {
    if (!m || !taps || !rows || start!=m->end || rows>UINT64_MAX-start ||
        rows>SIZE_MAX/(4*H*sizeof(float))) return 0;
    uint64_t end=start+rows;
    size_t take=rows<KEEP?rows:KEEP;
    taps+=(rows-take)*4*H;
#ifdef DFLASH2_METAL
    if (m->metal) {
        if (!dflash2_metal_push(m->metal,taps,take,m->count,end-take)) return 0;
        m->count=m->count<KEEP-take?m->count+take:KEEP;
        m->end=end;
        return 1;
    }
#endif
    float *ctx=malloc(take*H*sizeof(float));
    float *kv=malloc(2*N*take*K*sizeof(float));
    if (!ctx || !kv) { free(ctx); free(kv); return 0; }
    int ok=project(m->fc,taps,take,ctx);
    if (ok) norm(m->hn,ctx,take,H);
    for (int i=0;i<N && ok;++i) {
        layer *l=&m->layers[i];
        float *k=kv+(size_t)(2*i)*take*K, *v=k+take*K;
        ok=project(l->k,ctx,take,k) && project(l->v,ctx,take,v);
        if (ok) { norm(l->kn,k,take*8,D); rope(k,take,8,end-take); }
    }
    if (ok) {
        size_t old=m->count<KEEP-take?m->count:KEEP-take;
        for (int i=0;i<N;++i) {
            layer *l=&m->layers[i];
            float *k=kv+(size_t)(2*i)*take*K, *v=k+take*K;
            memmove(l->keys,l->keys+(m->count-old)*K,old*K*sizeof(float));
            memmove(l->values,l->values+(m->count-old)*K,old*K*sizeof(float));
            memcpy(l->keys+old*K,k,take*K*sizeof(float));
            memcpy(l->values+old*K,v,take*K*sizeof(float));
        }
        m->count=old+take; m->end=end;
    }
    free(ctx); free(kv); return ok;
}

static void convolve(const convolution *c,const float *x,const float *delta,int side,float *out) {
    float base[2*H];
    tensor_bf16_to_f32((const uint16_t *)c->base->data+side*2*H,base,2*H);
    for (int r=0;r<L;++r) for (int j=0;j<H;++j) {
        const float *d=delta+r*C+side*2*G;
        float a=(base[j]+d[j/16])*x[r*H+j];
        if (r) a+=(base[H+j]+d[G+j/16])*x[(r-1)*H+j];
        out[r*H+j]=a;
    }
}

static void attention(const layer *l,size_t count,const float *q,float *out) {
    float score[WINDOW];
    size_t total=count+L;
    for (int r=0;r<L;++r) for (int head=0;head<32;++head) {
        int kh=head/4;
        const float *qr=q+r*Q+head*D;
        float hi=-INFINITY;
        for (size_t t=0;t<total;++t) {
            const float *kr=l->keys+t*K+kh*D;
            score[t]=cblas_sdot(D,qr,1,kr,1)/sqrtf(D);
            hi=fmaxf(hi,score[t]);
        }
        float sum=0;
        for (size_t t=0;t<total;++t) { score[t]=expf(score[t]-hi); sum+=score[t]; }
        float *o=out+r*Q+head*D;
        memset(o,0,D*sizeof(float));
        for (size_t t=0;t<total;++t)
            cblas_saxpy(D,score[t]/sum,l->values+t*K+kh*D,1,o,1);
    }
}

int native_dflash2_hidden(native_dflash2 *m,const float *emb,float *hidden) {
    if (!m || !emb || !hidden || !m->end || m->end>UINT64_MAX-L) return 0;
#ifdef DFLASH2_METAL
    if (m->metal) return dflash2_metal_hidden(m->metal,emb,hidden,m->count,m->end);
#endif
    /* One shared workspace reused by each layer. No allocations retained on failure. */
    float *work=malloc(L*(4*H+C+2*Q+2*F)*sizeof(float));
    if (!work) return 0;
    float *x=work,*a=x+L*H,*b=a+L*H,*y=b+L*H,*delta=y+L*H;
    float *q=delta+L*C,*att=q+L*Q,*gate=att+L*Q,*up=gate+L*F;
    memcpy(x,emb,L*H*sizeof(float));
    int ok=1;
    for (int i=0;i<N && ok;++i) {
        layer *l=&m->layers[i];
        memcpy(a,x,L*H*sizeof(float)); norm(l->an,a,L,H);
        if (!project(l->ac.projection,a,L,delta)) { ok=0; break; }
        convolve(&l->ac,a,delta,0,b);
        float *keys=l->keys+m->count*K,*values=l->values+m->count*K;
        if (!project(l->q,b,L,q) || !project(l->k,b,L,keys) || !project(l->v,b,L,values)) { ok=0; break; }
        norm(l->qn,q,L*32,D); norm(l->kn,keys,L*8,D);
        rope(q,L,32,m->end); rope(keys,L,8,m->end);
        attention(l,m->count,q,att);
        if (!project(l->o,att,L,y)) { ok=0; break; }
        convolve(&l->ac,y,delta,1,b);
        for (int j=0;j<L*H;++j) a[j]=(x[j]+=b[j]);
        norm(l->mn,a,L,H);
        if (!project(l->mc.projection,a,L,delta)) { ok=0; break; }
        convolve(&l->mc,a,delta,0,b);
        if (!project(l->gate,b,L,gate) || !project(l->up,b,L,up)) { ok=0; break; }
        for (int j=0;j<L*F;++j) gate[j]=gate[j]/(1+expf(-gate[j]))*up[j];
        if (!project(l->down,gate,L,y)) { ok=0; break; }
        convolve(&l->mc,y,delta,1,b);
        for (int j=0;j<L*H;++j) x[j]+=b[j];
    }
    if (ok) { norm(m->norm,x,L,H); memcpy(hidden,x,L*H*sizeof(float)); }
    free(work); return ok;
}

int native_dflash2_select(native_dflash2 *m,const float *hidden,const float *logits,size_t cap,uint32_t anchor,uint32_t *ids) {
    if (!m || !hidden || !logits || !ids || !cap || cap>=L || anchor>=DFLASH2_VALID_VOCAB) return 0;
    float h[(L-1)*R];
    if (!project(m->selector,hidden,cap,h)) return 0;
    uint32_t result[L-1];
    for (size_t r=0;r<cap;++r) {
        const float *row=logits+r*DFLASH2_VOCAB;
        uint32_t candidates[T];
        float best[T];
        for (int i=0;i<T;++i) { best[i]=-INFINITY; candidates[i]=0; }
        for (uint32_t id=0;id<DFLASH2_VALID_VOCAB;++id) {
            float x=row[id];
            if (!isfinite(x)) return 0;
            if (x<=best[T-1]) continue;
            int j=T-1;
            for (;j>0 && x>best[j-1];--j) { best[j]=best[j-1]; candidates[j]=candidates[j-1]; }
            best[j]=x; candidates[j]=id;
        }
        float pred[R],suc[R];
        tensor_bf16_to_f32((const uint16_t *)m->pre->data+(size_t)anchor*R,pred,R);
        for (int j=0;j<R;++j) pred[j]*=h[r*R+j];
        float hi=-INFINITY;
        for (int i=0;i<T;++i) {
            tensor_bf16_to_f32((const uint16_t *)m->suc->data+(size_t)candidates[i]*R,suc,R);
            /* After-correction softcap is monotonic, unnecessary for greedy selection. */
            float score=best[i]+cblas_sdot(R,pred,1,suc,1);
            if (!isfinite(score)) return 0;
            if (score>hi) { hi=score; anchor=candidates[i]; }
        }
        result[r]=anchor;
    }
    memcpy(ids,result,cap*sizeof(*ids)); return 1;
}
