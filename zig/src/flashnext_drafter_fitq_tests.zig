//! Test root of the Metal DFlash2 port's FITQ drafter reader (zig build test-drafter-fitq): host side, every OS, no GPU.
// `core` is this module itself (zig/build/drafter_fitq.zig)
pub const fitq = @import("core/fitq.zig");
const read = @import("families/flashnext/dflash2_fitq_read.zig");

test {
    _ = read;
}
