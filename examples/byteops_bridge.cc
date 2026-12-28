#include "fpnge.h"
// Wrapper for the pinned research dependency. size checked before reading any pixels.
extern "C" size_t rgba_encode(const unsigned char *src, size_t bytes,
                              size_t w, size_t h, int level,
                              unsigned char *out, size_t cap) {
    if (!src || !w || !h || w > 65536 || h > 65536 || w > 100000000 / h ||
        bytes != w * h * 4 || level < 0 || level > 5) return 0;
    FPNGEOptions opt{};
    FPNGEFillOptions(&opt,level,FPNGE_CICP_NONE);
    const auto need=FPNGEOutputAllocSize(1,4,w,h,&opt);
    if(!out) return need;
    if(!need || cap < need) return 0;
    return FPNGEEncode(1,4,src,w,w*4,h,out,cap,&opt);
}
