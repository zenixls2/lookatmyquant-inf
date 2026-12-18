        // All buffers are tracked. The indirect dispatch consumes the
        // producer's dimensions without a CPU wait or second submission.
        const unsigned first=24576;
        unsigned total=s->scan_count;
        if((total!=65536 && total!=98304) || s->refine4)return 0;
        [e dispatchThreadgroups:MTLSizeMake(first/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e setComputePipelineState:s->prefix];
        [e setBuffer:s->partials offset:0 atIndex:9];
        [e setBytes:&total length:4 atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake(first/4/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e setComputePipelineState:s->decision];
        [e setBuffer:s->launch offset:0 atIndex:11];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e endEncoding];
        e=[cb computeCommandEncoder];
        if(!e)return 0;
        [e setComputePipelineState:s->scan4];
        [e setBuffer:s->packed offset:0 atIndex:0];
        [e setBuffer:s->scratch offset:0 atIndex:2];
        [e setBuffer:args[4] offset:0 atIndex:4];
        [e setBuffer:s->rows offset:first*4u atIndex:6];
        [e setBuffer:s->code4 offset:first*1024u atIndex:7];
        [e setBuffer:s->scale4 offset:first*128u atIndex:8];
        [e dispatchThreadgroupsWithIndirectBuffer:s->launch indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128,1,1)];
