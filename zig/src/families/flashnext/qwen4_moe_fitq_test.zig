const std = @import("std");
const config = @import("config.zig");
const draft = @import("dflash2_config.zig");
const testing = std.testing;

test "Qwen4 MoE FITQ target uses text geometry inside the vision wrapper" {
    var c = try config.parse(testing.allocator, @embedFile("fixtures/qwen4_moe.json"));
    defer c.deinit();
    try testing.expectEqual(@as(usize, 2048), c.hidden);
    try testing.expectEqual(@as(usize, 40), c.layers);
    for (0..c.layers) |i| try testing.expectEqual(if (i % 4 == 3) config.Kind.sparse_attention else config.Kind.linear_attention, try c.kind(i));
    try testing.expect(c.head_dim == 256 and c.heads == 16 and c.kv_heads == 2);
    try testing.expect(c.key_dim == 128 and c.key_heads == 16 and c.value_heads == 32);
    try testing.expect(c.index_dim == 128 and c.index_heads == 4 and c.index_kv_heads == 1);
    try testing.expect(c.hc_count == 4 and c.hc_lowrank == 256);
    try testing.expect(c.experts == 256 and c.topk == 8 and c.expert_width == 512);
    try testing.expect(c.ple_count == 1 and c.ple[1]);
    try testing.expect(c.mtp.layers == 1 and c.mtp.hybrid and c.mtp.kinds[0] == .sparse_attention);
}

test "Qwen4 DFlash2 pairing validates the released taps, attention and RoPE" {
    const raw = @embedFile("fixtures/qwen4_moe_dflash2.json");
    const c = try draft.parseForTarget(testing.allocator, raw, draft.qwen4_moe);
    try testing.expectEqual(@as(u32, 10240), c.tapWidth());
    try testing.expectError(error.FlashNextDFlash2Attention, draft.parse(testing.allocator, raw));
}

test "FITQ requests resolve to Qwen4 trunk, MTP and output tensor names" {
    const keys = .{
        .{ "language_model.model.layers.39.self_attn.q_proj.weight", "model.language_model.layers.39.self_attn.q_proj.weight" },
        .{ "language_model.mtp.layers.0.mlp.experts.255.gate_up", "mtp.layers.0.mlp.experts.255.gate_up" },
        .{ "language_model.lm_head.weight", "lm_head.weight" },
    };
    var index: std.StringHashMap(void) = .init(testing.allocator);
    defer index.deinit();
    inline for (keys) |pair| try index.put(pair[1], {});
    var buf: [128]u8 = undefined;
    inline for (keys) |pair| try testing.expectEqualStrings(pair[1], (try @import("tensor_name.zig").storedName(index, pair[0], &buf)).?);
}

test "Qwen4 FITQ projections match released weight shapes and packing order" {
    const roles = @import("fitq_roles.zig");
    const mapped = roles.Roles(roles.qwen4_moe);
    try testing.expectEqual(@as(usize, 2048), mapped.attn_proj.k);
    for (mapped.attn_proj.ms, [_]usize{ 8192, 512, 512, 640 }) |member, rows| try testing.expectEqual(rows, member.n);
    try testing.expectEqualStrings(".indexer.index_qk_proj", mapped.attn_proj.ms[3].name);
    try testing.expectEqual(@as(usize, 4096), mapped.attn_out.k);
    try testing.expectEqual(@as(usize, 8192), mapped.gdn_proj.ms[0].n);
    try testing.expectEqual(@as(usize, 4096), mapped.gdn_proj.ms[1].n);
    for (mapped.gdn_proj.tail) |member| try testing.expectEqual(@as(usize, 32), member.n);
    try testing.expectEqual(@as(usize, 8192), mapped.hc_down.k);
    try testing.expectEqual(@as(usize, 256), mapped.hc_up.k);
    try testing.expectEqual(@as(usize, 512), mapped.shared_roles[2].k);
    for (mapped.mtp_fc) |fc| try testing.expect(fc.k == 2048 and fc.ms[0].n == 2048);
}
