//! The Metal DFlash2 port's FITQ drafter reader, host side, on every OS: its tests.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/flashnext_drafter_fitq_tests.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    m.addImport("core", m);
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    tests.setCwd(b.path("."));
    const step = b.step("test-drafter-fitq", "Metal DFlash2 FITQ drafter reader: golden originals, one bf16 rounding, refusals, no GPU");
    step.dependOn(&tests.step);
    all.dependOn(&tests.step);
}
