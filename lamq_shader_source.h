#ifndef LAMQ_SHADER_SOURCE_H
#define LAMQ_SHADER_SOURCE_H
#import <Foundation/Foundation.h>

// Metal's runtime compiler has no include path. Resolve only the same
// operator headers shipped with the offline shader bundle, once per load.
static inline NSString *lamq_shader_source(const char *source) {
    if (!source) return nil;
    NSString *text=[NSString stringWithUTF8String:source];
    if (![text containsString:@"#include \"lamq_"]) return text;
    static NSString *const names[]={
        @"#include \"lamq_router.metalh\"",
        @"#include \"lamq_greedy.metalh\"",
        @"#include \"lamq_quant.metalh\"",
        @"#include \"lamq_rotation.metalh\"",
        @"#include \"lamq_moe.metalh\"",
    };
    static NSString *const bodies[]={
        @
#include "lamq_router.metalh"
        ,@
#include "lamq_greedy.metalh"
        ,@
#include "lamq_quant.metalh"
        ,@
#include "lamq_rotation.metalh"
        ,@
#include "lamq_moe.metalh"
    };
    _Static_assert(sizeof(names)==sizeof(bodies),"shader include table");
    for (unsigned i=0;i<sizeof(names)/sizeof(*names);++i) {
        if ([text containsString:names[i]])
            text=[text stringByReplacingOccurrencesOfString:names[i] withString:bodies[i]];
    }
    return text;
}
#endif
