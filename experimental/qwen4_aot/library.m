#import <Foundation/Foundation.h>
#import <CommonCrypto/CommonDigest.h>
#include "aot.h"

typedef struct {
    unsigned char sha[CC_SHA256_DIGEST_LENGTH];
    unsigned mask;
    const unsigned char *bytes;
    size_t length;
} Entry;
#include "embedded.inc"

id<MTLLibrary> q4_precompiled(id<MTLDevice> dev,const char *source,unsigned mask,NSError **error) {
    if (!dev || !source || strlen(source)>UINT32_MAX) return nil;
    unsigned char sha[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(source,(CC_LONG)strlen(source),sha);
    for (size_t i=0;i<sizeof(entries)/sizeof(*entries);i++) {
        const Entry *e=entries+i;
        if (mask!=e->mask || memcmp(sha,e->sha,sizeof(sha))) continue;
        dispatch_data_t binary=dispatch_data_create(e->bytes,e->length,NULL,DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        return [dev newLibraryWithData:binary error:error];
    }
    return nil;
}
