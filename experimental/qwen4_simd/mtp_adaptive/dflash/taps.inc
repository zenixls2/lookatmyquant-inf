// Single-request lab worker. Rejected proposal positions are overwritten
// before use. Only rows [0, committed_position) belong to the draft.
static id<MTLBuffer> df_features;
enum { DFRow=4096, DFTaps=5, DFSteps=191 };
static int df_start(id<MTLDevice> device){
    if(df_features || !getenv("DF_CAPTURE"))return 0;
    df_features=[device newBufferWithLength:DFRow*DFTaps*DFSteps
                                   options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];
    if(!df_features.contents)return 0;
    memset(df_features.contents,0xff,df_features.length);
    return 1;
}
int df_tap(void *raw,unsigned layer,unsigned pos,void *const *values,unsigned n){
    if(layer<19 || layer>35 || ((layer-19)%4))return 1;
    if(!df_features || !n || n>8 || pos>DFSteps-n)return 0;
    unsigned slot=(layer-19)/4;
    id<MTLCommandBuffer> cb=(__bridge id<MTLCommandBuffer>)raw;
    id<MTLBlitCommandEncoder> enc=[cb blitCommandEncoder];
    if(!enc)return 0;
    int ok=1;
    for(unsigned i=0;i<n;i++){
        id<MTLBuffer> x=(__bridge id<MTLBuffer>)values[i];
        if(x.device!=df_features.device || x.length<DFRow){ok=0;break;}
        [enc copyFromBuffer:x sourceOffset:0 toBuffer:df_features
          destinationOffset:((pos+i)*DFTaps+slot)*DFRow size:DFRow];
    }
    [enc endEncoding];
    return ok;
}
static int df_save(void){
    if(!df_features)return 1;
    FILE *file=fopen(getenv("DF_CAPTURE"),"wbx");
    int ok=file && fwrite(df_features.contents,df_features.length,1,file)==1;
    if(file && fclose(file))ok=0;
    df_features=nil;
    return ok;
}
