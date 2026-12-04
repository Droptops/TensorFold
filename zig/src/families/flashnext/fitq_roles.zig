//! FITQ projections and exact tail rows in the order consumed by each Flash Next operator.
/// One record under a module prefix and its rows (k is the projection's).
pub const Member = struct { name: []const u8, n: usize };
/// A projection's FITQ members (stitched in order), exact BF16 rows after them, and its K.
pub const Role = struct { at: []const u8, ms: []const Member, tail: []const Member = &.{}, k: usize };

pub const Geometry = struct {
    hidden: usize,
    streams: usize,
    low: usize,
    shared: usize,
    vocab: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    index_heads: usize,
    index_kv_heads: usize,
    index_dim: usize,
    key_heads: usize,
    key_dim: usize,
    value_heads: usize,
    value_dim: usize,
};

pub const qwen4_moe: Geometry = .{
    .hidden = 2048,
    .streams = 4,
    .low = 256,
    .shared = 512,
    .vocab = 248320,
    .q_heads = 16,
    .kv_heads = 2,
    .head_dim = 256,
    .index_heads = 4,
    .index_kv_heads = 1,
    .index_dim = 128,
    .key_heads = 16,
    .key_dim = 128,
    .value_heads = 32,
    .value_dim = 128,
};

pub fn Roles(comptime g: Geometry) type {
    return struct {
        const qw2 = g.q_heads * 2 * g.head_dim;
        const kvw = g.kv_heads * g.head_dim;
        pub const gdn_proj: Role = .{ .at = ".linear_attn", .ms = &.{ .{ .name = ".in_proj_qkv", .n = 2 * g.key_heads * g.key_dim + g.value_heads * g.value_dim }, .{ .name = ".in_proj_z", .n = g.value_heads * g.value_dim } }, .tail = &.{ .{ .name = ".in_proj_b", .n = g.value_heads }, .{ .name = ".in_proj_a", .n = g.value_heads } }, .k = g.hidden };
        pub const gdn_out: Role = .{ .at = ".linear_attn", .ms = &.{.{ .name = ".out_proj", .n = g.hidden }}, .k = g.value_heads * g.value_dim };
        pub const attn_proj: Role = .{ .at = ".self_attn", .ms = &.{ .{ .name = ".q_proj", .n = qw2 }, .{ .name = ".k_proj", .n = kvw }, .{ .name = ".v_proj", .n = kvw }, .{ .name = ".indexer.index_qk_proj", .n = (g.index_heads + g.index_kv_heads) * g.index_dim } }, .k = g.hidden };
        pub const attn_out: Role = .{ .at = ".self_attn", .ms = &.{.{ .name = ".o_proj", .n = g.hidden }}, .k = g.q_heads * g.head_dim };
        pub const ple_key: Role = .{ .at = ".ple", .ms = &.{.{ .name = ".key_proj", .n = g.hidden * g.streams }}, .k = g.hidden };
        pub const ple_val: Role = .{ .at = ".ple", .ms = &.{.{ .name = ".value_proj", .n = g.hidden }}, .k = g.hidden };
        pub const hc_down: Role = .{ .at = "", .ms = &.{.{ .name = ".input_mix_weight_down", .n = g.low }}, .tail = &.{.{ .name = ".block_inject_weight", .n = g.streams }}, .k = g.hidden * g.streams };
        pub const mix_down: Role = .{ .at = "", .ms = hc_down.ms, .k = g.hidden * g.streams };
        pub const hc_up: Role = .{ .at = "", .ms = &.{.{ .name = ".input_mix_weight_up", .n = g.hidden * g.streams }}, .k = g.low };
        pub const shared_roles = [3]Role{
            .{ .at = ".shared_expert", .ms = &.{.{ .name = ".gate_proj", .n = g.shared }}, .k = g.hidden },
            .{ .at = ".shared_expert", .ms = &.{.{ .name = ".up_proj", .n = g.shared }}, .k = g.hidden },
            .{ .at = ".shared_expert", .ms = &.{.{ .name = ".down_proj", .n = g.hidden }}, .k = g.shared },
        };
        pub const head_role: Role = .{ .at = "", .ms = &.{.{ .name = "lm_head", .n = g.vocab }}, .k = g.hidden };
        pub const mtp_fc = [2]Role{
            .{ .at = "", .ms = &.{.{ .name = ".fc_embedding", .n = g.hidden }}, .k = g.hidden },
            .{ .at = "", .ms = &.{.{ .name = ".fc_hidden", .n = g.hidden }}, .k = g.hidden },
        };
    };
}
