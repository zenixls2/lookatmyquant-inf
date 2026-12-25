#include "component_check.h"
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int number(json_object *o, const char *key, size_t *out) {
    json_object *v;
    if (!json_object_object_get_ex(o,key,&v) ||
        !json_object_is_type(v,json_type_int)) return 0;
    int64_t n=json_object_get_int64(v);
    if (n<0 || (uint64_t)n>SIZE_MAX) return 0;
    *out=(size_t)n;
    return 1;
}

static const tensor *bucket(const checkpoint_part *p, size_t id, const char *suffix) {
    char name[96];
    snprintf(name,sizeof(name),"b%zu_%s",id,suffix);
    return tensor_store_find(&p->weights,name);
}

static int vector(const tensor *t,size_t n) {
    return t && t->rank==1 && t->shape[0]==n && t->bytes>0;
}

/* Periodic scalar trellises encode an average number of bits per weight.
 * Check the exact rate against the named format; never round k to an int. */
static int bucket_rate(json_object *b,const char *format) {
    static const struct { const char *name; double rate; } periodic[]={
        {"rtr1p5",1.5},{"rtr2p25",2.25},{"rtr2p5",2.5},
        {"rtr2p75",2.75},{"rtr3p5",3.5}
    };
    for (size_t i=0;i<sizeof(periodic)/sizeof(periodic[0]);++i) {
        if (strcmp(format,periodic[i].name)) continue;
        json_object *k=json_object_object_get(b,"k");
        return json_object_is_type(k,json_type_double) &&
               json_object_get_double(k)==periodic[i].rate;
    }
    size_t k;
    return number(b,"k",&k) && k;
}

int component_buckets_check(const checkpoint_part *p,size_t hidden) {
    if (!p || !hidden || !json_object_is_type(p->metadata,json_type_array)) return 0;
    size_t count=json_object_array_length(p->metadata), total=0;
    if (!count) return 0;
    for (size_t i=0;i<count;++i) {
        json_object *b=json_object_array_get_idx(p->metadata,i), *opt;
        size_t id,rows;
        if (!json_object_is_type(b,json_type_object) ||
            !number(b,"kb",&id) || !number(b,"rows",&rows) || !rows ||
            !json_object_object_get_ex(b,"opt",&opt) ||
            !json_object_is_type(opt,json_type_string) ||
            !bucket_rate(b,json_object_get_string(opt)) || rows>SIZE_MAX-total) return 0;
        for (size_t j=0;j<i;++j) {
            size_t previous;
            if (!number(json_object_array_get_idx(p->metadata,j),"kb",&previous) ||
                previous==id) return 0;
        }
        const tensor *codes=bucket(p,id,"codes");
        if (!codes || !codes->bytes ||
            !vector(bucket(p,id,"scales"),rows) ||
            !vector(bucket(p,id,"signs_in"),hidden)) return 0;
        const char *format=json_object_get_string(opt);
        if (!strncmp(format,"lm",2)) {
            const tensor *levels=bucket(p,id,"levels");
            if (!levels || levels->rank!=1 || !levels->bytes) return 0;
        }
        total+=rows;
    }
    return vector(tensor_store_find(&p->weights,"order"),total);
}

static const tensor *named(const checkpoint_part *p,const char *prefix,
                           const char *key,const char *suffix) {
    char name[256];
    int n=snprintf(name,sizeof(name),"%s%s%s",prefix,key,suffix);
    if (n<0 || (size_t)n>=sizeof(name)) return NULL;
    return tensor_store_find(&p->weights,name);
}

int component_decoder_check(const checkpoint_part *p,size_t layer) {
    if (!p || !json_object_is_type(p->metadata,json_type_object)) return 0;
    size_t id, declared_groups=0, declared_rows=0;
    json_object *v;
    int has_groups=json_object_object_get_ex(p->metadata,"n_rg",&v);
    int has_rows=json_object_object_get_ex(p->metadata,"rg_rows",&v);
    int legacy=json_object_object_get_ex(p->metadata,"layer",&v);
    int indexed=json_object_object_get_ex(p->metadata,"layer_idx",&v);
    if ((!legacy && !indexed) ||
        (legacy && (!number(p->metadata,"layer",&id) || id!=layer)) ||
        (indexed && (!number(p->metadata,"layer_idx",&id) || id!=layer)) ||
        has_groups!=has_rows ||
        (has_groups && (!number(p->metadata,"n_rg",&declared_groups) ||
                        !declared_groups ||
                        !number(p->metadata,"rg_rows",&declared_rows) ||
                        !declared_rows))) return 0;
    json_object *linears=json_object_object_get(p->metadata,"linears");
    json_object *experts=json_object_object_get(p->metadata,"experts");
    if (!json_object_is_type(linears,json_type_object) ||
        !json_object_object_length(linears) ||
        !json_object_is_type(experts,json_type_object)) return 0;
    json_object_object_foreach(linears,key,entry) {
        (void)key;
        size_t m,n;
        json_object *safe=json_object_object_get(entry,"safe");
        if (!json_object_is_type(safe,json_type_string) ||
            !number(entry,"m",&m) || !m || !number(entry,"n",&n) || !n) return 0;
        const char *s=json_object_get_string(safe);
        const tensor *codes=named(p,"lin_",s,"_codes");
        if (!codes || !codes->bytes ||
            !vector(named(p,"lin_",s,"_scales"),m) ||
            !vector(named(p,"lin_",s,"_signs_in"),n)) return 0;
    }
    const char *sides[]={"gu","dn"};
    for (size_t i=0;i<2;++i) {
        const char *side=sides[i];
        json_object *formats=json_object_object_get(experts,side);
        const tensor *map=named(p,"",side,"_rg_map");
        size_t groups=1, rows=declared_rows;
        if (!map) map=named(p,"",side,"_map");
        if (!json_object_is_type(formats,json_type_object) || !map ||
            !map->shape[0]) return 0;
        if (map->rank==3) {
            groups=map->shape[1];
            if (!has_groups || !groups || groups!=declared_groups ||
                map->shape[2]!=2) return 0;
        } else if (map->rank!=2 || map->shape[1]!=2 ||
                   (has_groups && declared_groups!=1)) return 0;
        if (map->shape[0]>SIZE_MAX/groups) return 0;
        size_t total=0;
        json_object_object_foreach(formats,fmt,value) {
            size_t count;
            if (!number(formats,fmt,&count) || !count || count>SIZE_MAX-total) return 0;
            (void)value;
            char prefix[16];
            snprintf(prefix,sizeof(prefix),"%s_",side);
            const tensor *codes=named(p,prefix,fmt,"_codes");
            const tensor *scales=named(p,prefix,fmt,"_scales");
            if (!codes || codes->rank!=3 || codes->shape[0]!=count ||
                !codes->shape[1] || !codes->bytes || !scales ||
                scales->shape[0]!=count || !scales->bytes) return 0;
            if (!rows) rows=codes->shape[1];
            if (codes->shape[1]!=rows || scales->shape[1]!=rows) return 0;
            if (!strcmp(fmt,"nvfp4")) {
                const tensor *outer=named(p,prefix,fmt,"_outer");
                if (scales->rank!=3 || !scales->shape[2] ||
                    !vector(outer,count)) return 0;
            } else if (scales->rank!=2) return 0;
            total+=count;
        }
        if (total!=map->shape[0]*groups) return 0;
    }
    return 1;
}
