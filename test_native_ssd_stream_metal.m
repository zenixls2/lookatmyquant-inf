#import "native_ssd_stream_metal.h"

/* Test-only host fixture: all history lives on CPU as an independent oracle.
 * The GPU payload slab and selection table are chunk-sized, reused only after
 * waitUntilCompleted. No production performance/allocation claim. */
int run_ssd_stream_fixture(const char *path,native_ssd_attention_ring_config config,
    uint32_t chunk,void *const host[12]) {
    @autoreleasepool {
        if (!chunk || !host) return 0;
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        NSError *error=nil;
        id<MTLLibrary> library=[device newLibraryWithURL:
            [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&error];
        id<MTLComputePipelineState> pipeline=[device newComputePipelineStateWithFunction:
            [library newFunctionWithName:@"native_ssd_stream_attention"] error:&error];
        id<MTLCommandQueue> queue=[device newCommandQueue];
        if (!pipeline || !queue) return 0;
        uint32_t pages=config.tail.history.pages;
        native_ssd_attention_ring_config current=config;
        current.tail.history.pages=chunk;
        current.tail.history.selection_width=chunk+1;
        size_t bytes[14];
        if (!native_ssd_stream_sizes(&current,bytes)) return 0;
        id<MTLBuffer> buffers[14];
        for (unsigned i=0;i<14;++i) {
            buffers[i]=[device newBufferWithLength:bytes[i] options:MTLResourceStorageModeShared];
            if (!buffers[i]) return 0;
            if (i<12 && i!=1 && i!=2 && i!=3 && i!=7)
                memcpy(buffers[i].contents,host[i],bytes[i]);
        }
        // Reset, repeatedly stream chunks, then add the resident tail and sink.
        uint32_t offset=0,phase=NATIVE_SSD_STREAM_RESET;
        for (;;) {
            uint32_t count=phase==NATIVE_SSD_STREAM_CHUNK?MIN(chunk,pages-offset):0;
            current.tail.history.pages=count;
            if (phase==NATIVE_SSD_STREAM_CHUNK) {
                size_t page_bytes=(size_t)16*config.tail.history.dim*sizeof(uint16_t);
                memcpy(buffers[1].contents,(const char *)host[1]+offset*page_bytes,count*page_bytes);
                memcpy(buffers[2].contents,(const native_ssd_page *)host[2]+offset,
                    (size_t)count*sizeof(native_ssd_page));
                uint32_t *selection=buffers[3].contents;
                uint32_t heads=config.tail.history.heads,rows=config.tail.history.tokens*heads;
                const native_ssd_page *descriptors=buffers[2].contents;
                for (uint32_t row=0;row<rows;++row) {
                    uint32_t used=0,head=(row%heads)/(heads/config.tail.history.kv_heads);
                    for (uint32_t j=0;j<count;++j)
                        if (descriptors[j].kv_head==head)
                            selection[row*(chunk+1)+used++]=j;
                    selection[row*(chunk+1)+used]=NATIVE_SSD_PAGE_END;
                }
            }
            id<MTLCommandBuffer> command=[queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder=[command computeCommandEncoder];
            if (!native_ssd_stream_encode(encoder,pipeline,current,phase,buffers)) return 0;
            [encoder endEncoding]; [command commit]; [command waitUntilCompleted];
            if (command.status!=MTLCommandBufferStatusCompleted) return 0;
            if (phase==NATIVE_SSD_STREAM_FINISH) break;
            if (phase==NATIVE_SSD_STREAM_CHUNK) offset+=count;
            phase=offset<pages?NATIVE_SSD_STREAM_CHUNK:NATIVE_SSD_STREAM_FINISH;
        }
        memcpy(host[7],buffers[7].contents,bytes[7]);
        return 1;
    }
}
