// Extend the pinned RTR emitter's helpers. Duplicate only activation loads,
// dots and reductions: both vectors share each packed window and LUT lookup.
static NSString *q4_pair_helper(NSString *source,unsigned fid) {
    NSString *prefix=[NSString stringWithFormat:@"inline void umoe_f%u_c1(",fid];
    NSRange start=[source rangeOfString:prefix];
    if (start.location==NSNotFound) return nil;
    NSString *tail=[source substringFromIndex:start.location];
    NSRange end=[tail rangeOfString:@"\n}"];
    if (end.location==NSNotFound) return nil;
    NSString *body=[tail substringToIndex:end.location];
    NSMutableString *result=[NSMutableString string];
    unsigned dots=0,loads=0,stores=0,shuffles=0;
    for (NSString *line in [body componentsSeparatedByString:@"\n"]) {
        if ([line hasPrefix:prefix]) {
            if (![line hasSuffix:@"uint s0, uint hl) {"]) return nil;
            NSString *sig=[line stringByReplacingOccurrencesOfString:@"_c1(" withString:@"_c2("];
            [result appendFormat:@"%@\n",[sig stringByReplacingOccurrencesOfString:@"uint hl)"
                withString:@"uint s1, uint hl)"]];
            continue;
        }
        [result appendFormat:@"%@\n",line];
        if (![line containsString:@"xp0"] && ![line containsString:@"x0["] &&
            ![line containsString:@"hs0"] && ![line containsString:@"acc0"] &&
            ![line containsString:@"sv0"]) continue;
        dots+=[line containsString:@"hs0 += dot("];
        loads+=[line containsString:@"*(const device half4*)"];
        stores+=[line containsString:@"= sv0 * sc;"];
        shuffles+=[line containsString:@"simd_shuffle_xor"];
        NSMutableString *second=[line mutableCopy];
        for (NSString *name in @[@"xp",@"x",@"hs",@"acc",@"sv",@"s"]) {
            [second replaceOccurrencesOfString:[name stringByAppendingString:@"0"]
                withString:[name stringByAppendingString:@"1"] options:0
                range:NSMakeRange(0,second.length)];
        }
        [result appendFormat:@"%@\n",second];
    }
    if (loads!=4 || dots!=(fid==6?4u:8u) || stores!=1 || shuffles!=4) return nil;
    [result appendString:@"}\n"];
    return result;
}

static void q4_append_gather(NSMutableString *text,unsigned columns,BOOL pairs,BOOL deviceIDs);

static NSString *q4_gather_source(NSString *source,unsigned columns,BOOL gather,BOOL pairs,BOOL deviceIDs) {
    const unsigned last=columns==512?6:5;
    NSMutableString *text=[source mutableCopy];
    [text appendString:@"\n"];
    if (pairs) for (unsigned f=4;f<=last;++f) {
        NSString *helper=q4_pair_helper(source,f);
        if (!helper) return nil;
        [text appendString:helper];
    }
    [text appendString:@"struct Q4Binding { uint format, word, scale; };\n"];
    if (gather) q4_append_gather(text,columns,pairs,NO);
    if (deviceIDs) q4_append_gather(text,columns,NO,YES);
    return text;
}

static void q4_append_gather(NSMutableString *text,unsigned columns,BOOL pairs,BOOL deviceIDs) {
    const unsigned last=columns==512?6:5;
    [text appendFormat:
        @"kernel void %@(device const half *x [[buffer(0)]],\n"
        " device const uint *codes [[buffer(1)]], device const half *scales [[buffer(2)]],\n"
        " device const Q4Binding *table [[buffer(3)]], %@ uint *jobs [[buffer(4)]],\n"
        " device const half4 *rtr1 [[buffer(9)]], device const half2 *rtr2 [[buffer(10)]],\n"
        " device const half2 *rtr3 [[buffer(11)]], device const half *lut [[buffer(12)]],\n"
        " device float *y [[buffer(15)]], uint3 tg [[threadgroup_position_in_grid]],\n"
        " uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
        " threadgroup half4 h1[1],h2[1]; threadgroup half2 h3[1];\n",
        deviceIDs?@"qwen4_device_mv":@"qwen4_gather",deviceIDs?@"device const":@"constant"];
    if (deviceIDs) [text appendString:
        @" uint a=tg.y, expert=jobs[a];\n"
        " if (expert>=256u) return;\n"
        " const Q4Binding e=table[expert];\n"
        " if (!e.format) return;\n"];
    else [text appendString:
        @" uint job=jobs[tg.y], a=(job>>8)&255u;\n"
        " const Q4Binding e=table[job&255u];\n"];
    [text appendString:@" uint row=((tg.x*SG+sg)*2u+(lane>>4))*RPS;\n"];
    [text appendFormat:@" const uint rows=%uu;\n",columns==512?2048:1024];
    if (pairs) [text appendString:@" uint b=job>>16;\n"];
    [text appendString:@" switch(e.format) {\n"];
    for (unsigned f=4;f<=last;++f) {
        NSString *args=@"x,codes+e.word,scales+e.scale,h1,h2,h3,rtr1,rtr2,rtr3,lut,y,row,rows,rows,1u,a";
        [text appendFormat:@" case %uu: ",f];
        if (pairs) [text appendFormat:@"if(b!=255u) umoe_f%u_c2(%@,b,lane&15u); else ",f,args];
        [text appendFormat:@"umoe_f%u_c1(%@,lane&15u); break;\n",f,args];
    }
    [text appendString:@" }\n}\n"];
}
