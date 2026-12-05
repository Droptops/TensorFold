//! The prompt allocation sizes, shared by construction and preflight without a device.
const std = @import("std");
const shape_mod = @import("shape.zig");
pub const trained = 262144;
pub const D = 2560;
pub const WIDE = 4 * D;
pub const PLE_TAIL = 9;
pub const PMAX = 8192;
pub const CS_ROW = 3 * WIDE * 2;
/// The prompt planes for chunks of up to R rows (the engine's: R = PMAX; the slice check's chunks are smaller).
pub fn sizesFor(comptime R: usize) type {
    return struct {
        pub const v = .{
    .ids = R * 4,
    .pids = R * 16 * 4,
    .h = .{ R * WIDE * 2, R * WIDE * 2 },
    .ssp = R * 10 * 4 * 4,
    .normed = R * WIDE * 2,
    .dn = R * 324 * 2,
    .hact = R * 320 * 2,
    .inj_a = R * 4 * 2,
    .inj_m = R * 4 * 2,
    .up = R * WIDE * 2,
    .mixed = R * D * 2,
    .p = R * 16480 * 2,
    .gout = R * 6144 * 2,
    .branch = R * D * 2,
    .cso = CS_ROW,
    .q = R * 24 * 256 * 2,
    .kout = R * 2 * 256 * 2,
    .iq = R * 4 * 128 * 2,
    .po = 64,
    .pm = 64,
    .aout = R * 6144 * 2,
    .pos = R * 4,
    .pos3 = R * 12,
    .nk = R * 4,
    .zeros = R * 4,
    .kvmeta = 16,
    .lg = R * 513 * 4,
    .pick = R * 10 * 4,
    .wts = R * 10 * 4,
    .cnt = 512 * 4,
    .off = 513 * 4,
    .cur = 512 * 4,
    .row_of = R * 10 * 4,
    .xs = R * 10 * D * 2,
    .g = R * 10 * 640 * 2,
    .u = R * 10 * 640 * 2,
    .a = R * 10 * 640 * 2,
    .ds = R * 10 * D * 2,
    .sg = R * 640 * 2,
    .su = R * 640 * 2,
    .sa = R * 640 * 2,
    .ydown = R * 11 * D * 2,
    .emb = R * D * 2,
    .kvp = R * 12800 * 2,
    .gated = R * WIDE * 2,
    .hout = R * WIDE * 2,
    .cin = (PLE_TAIL + R) * WIDE * 2,
    .rows = 16,
    .part = 8 * R * 324 * 4,
    .qn = R * 16 * 128 * 4,
    .kn = R * 16 * 128 * 4,
    .v = R * 48 * 128 * 4,
    .gg = R * 48 * 4,
    .beta = R * 48 * 4,
    .ys = R * 6144 * 4,
    .mids = R * 4,
    .n_add = 16,
        };
    };
}

pub const sizes = sizesFor(PMAX).v;

pub fn bytes() u64 {
    return bytesFor(PMAX);
}

/// The prompt planes' bytes for chunks of up to R rows (each part at least 64 bytes).
pub fn bytesFor(comptime R: usize) u64 {
    const s = sizesFor(R).v;
    var total: u64 = 0;
    inline for (@typeInfo(@TypeOf(s)).@"struct".field_names) |name| {
        const size = @field(s, name);
        if (comptime std.mem.eql(u8, name, "h")) {
            inline for (size) |n| total += @max(n, 64);
        } else total += @max(size, 64);
    }
    return total;
}

const RS: u64 = PMAX;

pub const Sizes = struct {
    ids: u64,
    pids: u64,
    h: [2]u64,
    ssp: u64,
    normed: u64,
    dn: u64,
    hact: u64,
    inj_a: u64,
    inj_m: u64,
    up: u64,
    mixed: u64,
    p: u64,
    gout: u64,
    branch: u64,
    cso: u64,
    q: u64,
    kout: u64,
    iq: u64,
    po: u64,
    pm: u64,
    aout: u64,
    pos: u64,
    pos3: u64,
    nk: u64,
    zeros: u64,
    kvmeta: u64,
    lg: u64,
    pick: u64,
    wts: u64,
    cnt: u64,
    off: u64,
    cur: u64,
    row_of: u64,
    xs: u64,
    g: u64,
    u: u64,
    a: u64,
    ds: u64,
    sg: u64,
    su: u64,
    sa: u64,
    ydown: u64,
    emb: u64,
    kvp: u64,
    gated: u64,
    hout: u64,
    cin: u64,
    rows: u64,
    part: u64,
    qn: u64,
    kn: u64,
    v: u64,
    gg: u64,
    beta: u64,
    ys: u64,
    mids: u64,
    n_add: u64,
};

pub fn sizesForShape(s: shape_mod.Shape) Sizes {
    const wide: u64 = s.wide();
    const hidden: u64 = s.hidden;
    const topk: u64 = s.topk;
    const experts: u64 = s.experts;
    const router_rows: u64 = s.routerRows();
    const key: u64 = s.keyWidth();
    const value: u64 = s.valueWidth();
    const attn: u64 = s.attnWidth();
    const expert_width: u64 = s.expert_width;
    const shared_width: u64 = s.shared_width;
    return .{
        .ids = RS * 4,
        .pids = RS * s.ngramTotalHeads() * 4,
        .h = .{ RS * wide * 2, RS * wide * 2 },
        .ssp = RS * s.sspTiles() * s.hc_count * 4,
        .normed = RS * wide * 2,
        .dn = RS * s.hcDownWidth() * 2,
        .hact = RS * s.hc_lowrank * 2,
        .inj_a = RS * s.hc_count * 2,
        .inj_m = RS * s.hc_count * 2,
        .up = RS * wide * 2,
        .mixed = RS * hidden * 2,
        .p = RS * s.gdnProjWidth() * 2,
        .gout = RS * value * 2,
        .branch = RS * hidden * 2,
        .cso = s.csRowBytes(),
        .q = RS * attn * 2,
        .kout = RS * s.kvWidth() * 2,
        .iq = RS * s.index_heads * s.index_dim * 2,
        .po = 64,
        .pm = 64,
        .aout = RS * attn * 2,
        .pos = RS * 4,
        .pos3 = RS * 12,
        .nk = RS * 4,
        .zeros = RS * 4,
        .kvmeta = 16,
        .lg = RS * router_rows * 4,
        .pick = RS * topk * 4,
        .wts = RS * topk * 4,
        .cnt = experts * 4,
        .off = router_rows * 4,
        .cur = experts * 4,
        .row_of = RS * topk * 4,
        .xs = RS * topk * hidden * 2,
        .g = RS * topk * expert_width * 2,
        .u = RS * topk * expert_width * 2,
        .a = RS * topk * expert_width * 2,
        .ds = RS * topk * hidden * 2,
        .sg = RS * shared_width * 2,
        .su = RS * shared_width * 2,
        .sa = RS * shared_width * 2,
        .ydown = RS * s.expertSlots() * hidden * 2,
        .emb = RS * hidden * 2,
        .kvp = RS * s.pleKvpWidth() * 2,
        .gated = RS * wide * 2,
        .hout = RS * wide * 2,
        .cin = (PLE_TAIL + RS) * wide * 2,
        .rows = 16,
        .part = 8 * RS * s.hcDownWidth() * 4,
        .qn = RS * key * 4,
        .kn = RS * key * 4,
        .v = RS * value * 4,
        .gg = RS * s.value_heads * 4,
        .beta = RS * s.value_heads * 4,
        .ys = RS * value * 4,
        .mids = RS * 4,
        .n_add = 16,
    };
}


/// The prompt planes' bytes at shape `s` (each part at least 64 bytes), from PR #6394.
pub fn bytesForShape(s: shape_mod.Shape) u64 {
    const all = sizesForShape(s);
    var total: u64 = 0;
    inline for (@typeInfo(Sizes).@"struct".field_names) |name| {
        const size = @field(all, name);
        if (comptime std.mem.eql(u8, name, "h")) {
            for (size) |n| total += @max(n, 64);
        } else total += @max(size, 64);
    }
    return total;
}
