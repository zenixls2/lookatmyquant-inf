// Exercise the parity worker's fence check using only a CPU status object.
#import "parity_native_qwen4_project.m"
#include <assert.h>

@interface FakeCommand : NSObject
@property MTLCommandBufferStatus status;
@end
@implementation FakeCommand
@end

int main(void) {
    @autoreleasepool {
        FakeCommand *command=[FakeCommand new];
        native_qwen4_project_arena arena={.capacity=1,.used=1};
        for (unsigned status=MTLCommandBufferStatusNotEnqueued;
             status<=MTLCommandBufferStatusError;++status) {
            if (status==MTLCommandBufferStatusCompleted) continue;
            command.status=status;
            assert(!finish_slot(&arena,(id)command) && arena.used==1);
        }
        command.status=MTLCommandBufferStatusCompleted;
        assert(finish_slot(&arena,(id)command) && !arena.used);
        assert(!finish_slot(&arena,(id)command));
    }
    return 0;
}
