#include "mtp_adaptive/warm/read_pressure.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    q4_read_pressure s = {0};
    const uint32_t keys[] = {0, 63, 64, 10239, 64, 0, 10240, UINT32_MAX};
    assert(q4_first_visits(&s, keys, 8) == 4);
    assert(!q4_first_visits(&s, keys, 8));
    assert(!q4_sample_read(2, 1, 1) && !q4_sample_read(40, 1, 1));
    assert(!q4_sample_read(3, 0, 1) && !q4_sample_read(3, 1, 0));
    assert(q4_sample_read(3, 1, 1) && q4_sample_read(39, 1, 3));
    assert(!q4_sample_read(39, 1, 4));
    for (unsigned h = 0; h < 256; ++h) {
        unsigned count = 0;
        s.slow = 0;
        for (unsigned i = 8; i; --i) {
            unsigned bit = (h >> (i - 1)) & 1;
            count += bit;
            q4_observe_join(&s, 250000 + bit);
        }
        assert(s.slow == h);
        assert(!q4_advance_resident(&s, true, 0));
        assert(!q4_advance_resident(&s, false, 1));
        assert(q4_advance_resident(&s, true, 1) == (count >= 3));
        for (int i = 0; i < 8; ++i) q4_observe_join(&s, 0);
        assert(!s.slow);
    }
    puts("read pressure checks passed");
    return 0;
}
