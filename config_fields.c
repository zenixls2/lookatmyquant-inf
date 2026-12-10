#include "checkpoint_json.h"
#include <stdio.h>
#include <math.h>

/* Return a normalized, owned configuration document. Runtime policy is
 * deliberately separate from on-disk configuration. */
static int copy_field(json_object *dst, json_object *src, const char *key,
                      const char *name, enum json_type type, json_object *fallback) {
    json_object *v;
    if (!json_object_object_get_ex(src,key,&v)) {
        if (!fallback) return 0;
        v=fallback;
    }
    if (!json_object_is_type(v,type) &&
        !(type==json_type_double && json_object_is_type(v,json_type_int))) return 0;
    if (type==json_type_int && json_object_get_int64(v)<0) return 0;
    if (type==json_type_double && !isfinite(json_object_get_double(v))) return 0;
    json_object_object_add(dst,name,json_object_get(v));
    return 1;
}

json_object *checkpoint_config_fields(json_object *raw) {
    json_object *tc=raw,*lc=NULL,*out=NULL,*defaults=NULL;
    if (!json_object_is_type(raw,json_type_object)) return NULL;
    if (json_object_object_get_ex(raw,"text_config",&tc)) {
        if (!json_object_is_type(tc,json_type_object)) return NULL;
    } else tc=raw;
    if (json_object_object_get_ex(tc,"loop_config",&lc) &&
        !json_object_is_type(lc,json_type_object)) return NULL;
    out=json_object_new_object();
    defaults=json_object_new_object();
    if (!out || !defaults) goto bad;
    const char *ints[]={"hidden_size","num_hidden_layers","vocab_size",
        "num_attention_heads","num_key_value_heads","head_dim","d_rel","rel_extent",
        "log_scaling_n_floor","sliding_window_size","n_layers_per_attn_res_block",
        "n_routed_experts","num_experts_per_tok","intermediate_size",NULL};
    const char *floats[]={"log_scaling_alpha","rms_norm_eps","qk_l2_clip_threshold",
        "rel_l2_clip_threshold","final_logit_softcapping","mlp_gate_softcap",
        "mlp_up_softcap","route_scale",NULL};
    for (size_t i=0;ints[i];++i)
        if (!copy_field(out,tc,ints[i],ints[i],json_type_int,NULL)) goto bad;
    for (size_t i=0;floats[i];++i)
        if (!copy_field(out,tc,floats[i],floats[i],json_type_double,NULL)) goto bad;
    json_object *ids;
    if (!json_object_object_get_ex(tc,"local_layer_ids",&ids) ||
        !json_object_is_type(ids,json_type_array)) goto bad;
    for (size_t i=0;i<json_object_array_length(ids);++i) {
        json_object *v=json_object_array_get_idx(ids,i);
        if (!json_object_is_type(v,json_type_int) || json_object_get_int64(v)<0) goto bad;
    }
    json_object_object_add(out,"local_layer_ids",json_object_get(ids));
    json_object_object_add(defaults,"four",json_object_new_int(4));
    if (!copy_field(out,tc,"unpadded_vocab_size","unpadded_vocab_size",json_type_int,
                    json_object_object_get(out,"vocab_size")) ||
        !copy_field(out,tc,"sconv_kernel_size","sconv_kernel_size",json_type_int,
                    json_object_object_get(defaults,"four")) ||
        !copy_field(out,tc,"conv_kernel_size","conv_kernel_size",json_type_int,
                    json_object_object_get(out,"sconv_kernel_size"))) goto bad;
    const char *keys[]={"core_start","core_end","num_passes","gate_rank"};
    const char *names[]={"loop_start","loop_end","loop_passes","loop_gate_rank"};
    int values[]={6,18,3,64};
    for (size_t i=0;i<4;++i) {
        json_object *v=json_object_new_int(values[i]);
        json_object_object_add(defaults,keys[i],v);
        if (!copy_field(out,lc?lc:defaults,keys[i],names[i],json_type_int,v)) goto bad;
    }
    json_object_put(defaults);
    return out;
bad:
    if (defaults) json_object_put(defaults);
    if (out) json_object_put(out);
    return NULL;
}

int checkpoint_config_use_fast_metal(json_object *cfg, int *out) {
    static const struct { const char *name; int value; } fields[] = {
        {"hidden_size", 2304}, {"intermediate_size", 1152},
        {"num_attention_heads", 24}, {"num_key_value_heads", 8},
        {"head_dim", 128}, {"n_routed_experts", 128},
        {"num_experts_per_tok", 8}, {"sconv_kernel_size", 4},
        {"d_rel", 16}, {"rel_extent", 1024}, {"sliding_window_size", 1024}
    };
    if (!out || !json_object_is_type(cfg, json_type_object)) return 0;
    int result = 1;
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        json_object *value;
        if (!json_object_object_get_ex(cfg, fields[i].name, &value) ||
            !json_object_is_type(value, json_type_int)) return 0;
        if (json_object_get_int64(value) != fields[i].value) result = 0;
    }
    *out = result;
    return 1;
}
