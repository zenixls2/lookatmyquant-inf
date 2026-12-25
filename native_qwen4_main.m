/* Short, guarded standalone screen. No Python or MLX in the timed process. */
#include "native_qwen4_model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <limits.h>

#ifndef NATIVE_QWEN4_T1_REDUCE_TAIL
#define NATIVE_QWEN4_T1_REDUCE_TAIL 0
#endif
#ifndef NATIVE_QWEN4_PROFILE
#define NATIVE_QWEN4_PROFILE 0
#endif

enum { Prompt=64, MaxOutputs=128, Vocab=248320 };
static int elide;
static struct timespec prompt_start;
static double prompt_seconds;

static int run(native_qwen4_model *m,const uint32_t *prompt,uint32_t *ids,
               unsigned outputs,double *seconds,float *logits) {
    uint32_t pick=0;
    for (unsigned i=0;i<Prompt;i++) {
        if (elide && i+1<Prompt) {
            if (!native_qwen4_model_step(m,i,prompt[i],NULL,NULL)) return 0;
            continue;
        }
        if (!native_qwen4_model_step(m,i,prompt[i],&pick,i+1==Prompt?logits:NULL) ||
            pick>=Vocab) {
            fprintf(stderr,"Prompt step failed at %u\n",i);
            return 0;
        }
    }
    ids[0]=pick;
    struct timespec start,end;
    if (clock_gettime(CLOCK_MONOTONIC,&start)) return 0;
    prompt_seconds=(start.tv_sec-prompt_start.tv_sec)+(start.tv_nsec-prompt_start.tv_nsec)*1e-9;
    for (unsigned i=1;i<outputs;i++) {
        if (!native_qwen4_model_step(m,Prompt+i-1,ids[i-1],&ids[i],NULL) ||
            ids[i]>=Vocab) {
            fprintf(stderr,"Decode step failed at %u\n",Prompt+i-1);
            return 0;
        }
    }
    if (clock_gettime(CLOCK_MONOTONIC,&end)) return 0;
    *seconds=(end.tv_sec-start.tv_sec)+(end.tv_nsec-start.tv_nsec)*1e-9;
    return *seconds>0;
}

int main(int argc,char **argv) {
    // The MTP worker has a separate ABI and owns its own model. Dispatch
    // before allocating a standalone model and retain the guarded launcher.
    if(argc>1 && !strcmp(argv[1],"--mtp")){
        char script[PATH_MAX];
        const char *source=__FILE__,*slash=strrchr(source,'/');
        if(!slash || source[0]!='/' ||
           snprintf(script,sizeof(script),"%.*s/experimental/qwen4_simd/run_mtp_adaptive.py",
                    (int)(slash-source),source)>=(int)sizeof(script) || access(script,R_OK)){
            fprintf(stderr,"MTP requires the source checkout used by build_qwen4_native.py\n");
            return 2;
        }
        char **args=calloc((size_t)argc+2,sizeof(*args));
        if(!args)return 1;
        args[0]="python3";args[1]="-B";args[2]=script;
        for(int i=2;i<argc;i++)args[i+1]=argv[i];
        execvp(args[0],args);
        perror("launching guarded MTP worker");
        free(args);
        return 1;
    }
    unsigned outputs=16;
    const char *program=argv[0];
    const char *mode="stock";
    int seen_tokens=0,seen_mode=0;
    while (argc>1 && !strncmp(argv[1],"--",2)) {
        if (!strcmp(argv[1],"--elide-prefill") && !elide) {
            elide=1;
            argc--;
            argv++;
        } else if (!strcmp(argv[1],"--tokens") && !seen_tokens && argc>=3 &&
            (!strcmp(argv[2],"16") || !strcmp(argv[2],"128"))) {
            outputs=(unsigned)atoi(argv[2]);
            seen_tokens=1;
            argc-=2;
            argv+=2;
        } else if (!seen_mode && ((!strcmp(argv[1],"--router-mode") && argc>=3) ||
                                  !strncmp(argv[1],"--router-mode=",14))) {
            int count=argv[1][13]=='=' ? 1 : 2;
            mode=count==1 ? argv[1]+14 : argv[2];
            if (strcmp(mode,"stock") && strcmp(mode,"fast")) {
                fprintf(stderr,"--router-mode requires stock or fast\n");
                return 2;
            }
            seen_mode=1;
            argc-=count;
            argv+=count;
        } else {
            fprintf(stderr,"Invalid or repeated option %s\n",argv[1]);
            return 2;
        }
    }
    if (argc!=5 && argc!=6) {
        fprintf(stderr,"usage: %s [--tokens 16|128] [--elide-prefill] [--router-mode stock|fast] MODEL SHADERS PROMPT_BIN OUTPUT_JSON [FIRST_LOGITS_BIN]\n",program);
        return 2;
    }
    uint32_t prompt[Prompt],ids[MaxOutputs];
    FILE *f=fopen(argv[3],"rb");
    if (!f) return 2;
    int ok=fread(prompt,sizeof prompt,1,f)==1 && fgetc(f)==EOF && !ferror(f);
    if (fclose(f) || !ok) return 2;
    for (unsigned i=0;i<Prompt;i++) if (prompt[i]>=Vocab) return 2;
    float *logits=argc==6?malloc(Vocab*sizeof(float)):NULL;
    if (argc==6 && !logits) return 1;
    double seconds=0;
    native_qwen4_model *m=native_qwen4_model_open_with_router(argv[1],argv[2],Prompt+outputs,mode);
    ok=m && !clock_gettime(CLOCK_MONOTONIC,&prompt_start) && run(m,prompt,ids,outputs,&seconds,logits);
    if (!native_qwen4_model_close(m)) ok=0;
    if (ok && logits) {
        unsigned best=0;
        for (unsigned i=0;i<Vocab;i++) {
            if (!isfinite(logits[i])) ok=0;
            if (logits[i]>logits[best]) best=i;
        }
        if (best!=ids[0]) ok=0;
        if (ok) {
            f=fopen(argv[5],"wbx");
            ok=f && fwrite(logits,sizeof(float),Vocab,f)==Vocab;
            if (f && fclose(f)) ok=0;
        }
    }
    free(logits);
    if (!ok) return 1;
    f=fopen(argv[4],"wx");
    if (!f) return 1;
    fprintf(f,"{\"standalone_native\":true,\"prompt_seconds\":%.17g,\"elide_prefill\":%s,\"reduce_tail\":%s,\"profile_enabled\":%s,"
              "\"router_mode\":\"%s\",\"measured_decode_tokens\":%u,\"decode_seconds\":%.17g,\"output_ids\":[",
              prompt_seconds,elide?"true":"false",NATIVE_QWEN4_T1_REDUCE_TAIL?"true":"false",
              NATIVE_QWEN4_PROFILE?"true":"false",mode,outputs-1,seconds);
    for (unsigned i=0;i<outputs;i++) fprintf(f,"%s%u",i?",":"",ids[i]);
    fputs("]}\n",f);
    ok=!ferror(f);
    return fclose(f) || !ok;
}
