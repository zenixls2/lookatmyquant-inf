#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "checkpoint_store.h"
#include <dirent.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int ends(const char *s,const char *suffix) {
    size_t n=strlen(s),m=strlen(suffix);
    return n>=m && !strcmp(s+n-m,suffix);
}
static char *join(const char *dir,const char *name) {
    size_t n=strlen(dir)+strlen(name)+2;
    char *p=malloc(n);
    if (p) snprintf(p,n,"%s/%s",dir,name);
    return p;
}
static int regular(const char *p) {
    struct stat st;
    return p && !stat(p,&st) && S_ISREG(st.st_mode);
}
/* Missing sidecars are optional only when no directory entry exists. Links to
 * regular files are accepted; dangling links and all non-regular targets are
 * errors, including for non-packed parts. */
static int sidecar_status(const char *path,int *present) {
    struct stat st;
    if (!stat(path,&st)) {
        if (!S_ISREG(st.st_mode)) { errno=EINVAL; return 0; }
        *present=1;
        return 1;
    }
    if (errno!=ENOENT) return 0;
    if (!lstat(path,&st)) { errno=ENOENT; return 0; }
    if (errno!=ENOENT) return 0;
    *present=0;
    return 1;
}
static int compare_specs(const void *a,const void *b) {
    const checkpoint_part_spec *x=a,*y=b;
    return strcmp(x->name,y->name);
}

/* Current manifests identify the protected files by exact name. Older
 * checkpoints lack this index and use the original NPZ naming convention.
 * Layer syntax must be the exact %02zu rendering of a representable size_t.
 * This recognizes syntax, not configured layer membership. */
static int model_filename(const char *name,json_object *packed) {
    if (packed) return json_object_object_get_ex(packed,name,NULL);
    if (!strcmp(name,"embed_packed.npz") || !strcmp(name,"head_packed.npz") ||
        !strcmp(name,"luts.npz") || !strcmp(name,"steering.safetensors")) return 1;
    if (strncmp(name,"layer_",6)) return 0;
    const unsigned char *p=(const unsigned char *)name+6;
    if (!isdigit(*p)) return 0;
    size_t value=0;
    while (isdigit(*p)) {
        unsigned digit=(unsigned)(*p-'0');
        if (value>(SIZE_MAX-digit)/10) return 0;
        value=value*10+digit;
        ++p;
    }
    if (strcmp((const char *)p,"_packed.npz")) return 0;
    /* Binary digit count is a safe upper bound for decimal digits. */
    char canonical[sizeof(size_t)*CHAR_BIT+sizeof("layer__packed.npz")+2];
    int written=snprintf(canonical,sizeof(canonical),"layer_%02zu_packed.npz",value);
    return written>=0 && (size_t)written<sizeof(canonical) && !strcmp(name,canonical);
}

static int same_file(const struct stat *a,const struct stat *b) {
    return a->st_dev==b->st_dev && a->st_ino==b->st_ino;
}

/* Success returns 1 with either an exclusion or NULL. Failure to establish
 * identity returns 0, never an apparent "no candidate". A dangling symlink
 * with an archive extension is therefore an error, not an ignored entry. */
static int colliding_override(DIR *d,const char *dir,const char *override_path,json_object *packed,
                              char **exclude) {
    *exclude=NULL;
    struct stat target;
    if (!override_path) return 1;
    if (stat(override_path,&target)) return 0;
    if (!S_ISREG(target.st_mode)) { errno=EINVAL; return 0; }
    char *candidate=NULL;
    int matches=0, protected=0;
    struct dirent *entry;
    for (;;) {
        errno=0;
        entry=readdir(d);
        if (!entry) {
            int error=errno;
            if (error) { free(candidate); errno=error; return 0; }
            break;
        }
        const char *name=entry->d_name;
        if (!ends(name,".npz") && !ends(name,".safetensors")) continue;
        char *path=join(dir,name);
        if (!path) { int error=errno; free(candidate); errno=error; return 0; }
        struct stat st;
        if (stat(path,&st)) {
            int error=errno;
            free(path); free(candidate); errno=error;
            return 0;
        }
        if (!S_ISREG(st.st_mode)) {
            free(path); free(candidate); errno=EINVAL;
            return 0;
        }
        if (same_file(&target,&st)) {
            ++matches;
            if (model_filename(name,packed)) protected=1;
            free(candidate);
            candidate=path;
        } else free(path);
    }
    rewinddir(d);
    if (matches != 1 || protected) { free(candidate); return 1; }
    const char *name=strrchr(candidate,'/');
    name=name ? name+1 : candidate;
    size_t n=strlen(candidate), suffix=ends(name,".safetensors") ? 12 : 4;
    const char *other=suffix==12 ? ".npz" : ".safetensors";
    size_t other_len=strlen(other);
    char *counterpart=malloc(n-suffix+other_len+1);
    if (!counterpart) { int error=errno; free(candidate); errno=error; return 0; }
    memcpy(counterpart,candidate,n-suffix);
    memcpy(counterpart+n-suffix,other,other_len+1);
    const char *other_name=strrchr(counterpart,'/');
    other_name=other_name ? other_name+1 : counterpart;
    /* Only the Python model's actual checkpoint filenames qualify. Unrelated
     * duplicate stems continue to fail even if one was passed as an override. */
    int collides=0;
    if (model_filename(other_name,packed)) {
        struct stat st;
        if (!stat(counterpart,&st)) {
            if (!S_ISREG(st.st_mode)) {
                free(counterpart); free(candidate); errno=EINVAL;
                return 0;
            }
            collides=1;
        } else {
            int error=errno;
            if (error==ENOENT) {
                /* ENOENT from stat may be a dangling link. Only a genuinely
                 * absent directory entry counts as no counterpart. */
                if (lstat(counterpart,&st)==0) {
                    free(counterpart); free(candidate); errno=error;
                    return 0;
                }
                error=errno;
                if (error==ENOENT) error=0;
            }
            if (error) {
                free(counterpart); free(candidate); errno=error;
                return 0;
            }
        }
    }
    free(counterpart);
    if (!collides) { free(candidate); return 1; }
    *exclude=candidate;
    return 1;
}

static int load_directory(checkpoint_store *dst,const char *dir,
                          const char *const *required,size_t required_count,
                          const char *override_path) {
    DIR *d=opendir(dir);
    if (!d) return 0;
    char *exclude=NULL;
    checkpoint_part_spec *parts=NULL;
    size_t count=0;
    int ok=0, scan_error=0;
    char *config=NULL,*manifest=NULL;
    json_object *index=NULL,*packed=NULL;
    config=join(dir,"config.json");
    manifest=join(dir,"manifest.json");
    if (!regular(config) || !regular(manifest)) goto done;
    if (override_path) {
        index=checkpoint_json_load(manifest);
        if (!json_object_is_type(index,json_type_object)) goto done;
        if (json_object_object_get_ex(index,"packed_sha256",&packed) &&
            !json_object_is_type(packed,json_type_object)) goto done;
        if (!colliding_override(d,dir,override_path,packed,&exclude)) {
            scan_error=errno;
            goto done;
        }
    }
    struct dirent *entry;
    for (;;) {
        errno=0;
        entry=readdir(d);
        if (!entry) {
            scan_error=errno;
            if (scan_error) goto done;
            break;
        }
        const char *name=entry->d_name;
        int safe=ends(name,".safetensors");
        if (!safe && !ends(name,".npz")) continue;
        if (exclude) {
            const char *excluded_name=strrchr(exclude,'/');
            if (!strcmp(name,excluded_name ? excluded_name+1 : exclude)) continue;
        }
        size_t n=strlen(name)-(safe?12:4);
        if (!n) goto done;
        checkpoint_part_spec *next=realloc(parts,(count+1)*sizeof(*parts));
        if (!next) goto done;
        parts=next;
        checkpoint_part_spec *p=&parts[count++];
        *p=(checkpoint_part_spec){0};
        char *stem=malloc(n+1);
        if (!stem) goto done;
        memcpy(stem,name,n); stem[n]=0;
        p->name=stem;
        p->weights_path=join(dir,name);
        p->safetensors=safe;
        if (!regular(p->weights_path)) goto done;
        int packed=ends(stem,"_packed");
        size_t base=n-(packed?7:0);
        char *side=malloc(base+11);
        if (!side) { scan_error=errno; goto done; }
        snprintf(side,base+11,"%.*s_meta.json",(int)base,stem);
        char *path=join(dir,side);
        int path_error=path ? 0 : errno;
        free(side);
        if (!path) { scan_error=path_error; goto done; }
        int present;
        if (!sidecar_status(path,&present)) {
            scan_error=errno;
            free(path);
            goto done;
        }
        if (present) p->metadata_path=path;
        else {
            free(path);
            if (packed) { scan_error=ENOENT; goto done; }
        }
    }
    if (!count) goto done;
    qsort(parts,count,sizeof(*parts),compare_specs);
    for (size_t i=1;i<count;++i)
        if (!strcmp(parts[i-1].name,parts[i].name)) goto done;
    for (size_t i=0;i<required_count;++i) {
        size_t j=0;
        if (!required || !required[i]) goto done;
        for (;j<count;++j) if (!strcmp(required[i],parts[j].name)) break;
        if (j==count) goto done;
    }
    ok=checkpoint_store_load(dst,config,manifest,parts,count);
done:
    if (index) json_object_put(index);
    for (size_t i=0;i<count;++i) {
        free((void *)parts[i].name);
        free((void *)parts[i].weights_path);
        free((void *)parts[i].metadata_path);
    }
    free(parts); free(config); free(manifest); free(exclude); closedir(d);
    if (scan_error) errno=scan_error;
    return ok;
}

int checkpoint_store_load_directory(checkpoint_store *dst,const char *dir,
                                  const char *const *required,size_t required_count) {
    return load_directory(dst,dir,required,required_count,NULL);
}

int checkpoint_store_load_model_directory(checkpoint_store *dst,const char *dir,
                                         const char *const *required,size_t required_count,
                                         const char *override_path) {
    return load_directory(dst,dir,required,required_count,override_path);
}
