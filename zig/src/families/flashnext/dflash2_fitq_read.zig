//! A FITQ 1.0 drafter (model.fitq) read the way the Metal DFlash2 port loads model.safetensors: every tensor as bf16
//! bytes of its shape. Exact BF16 records are copied as stored. Packed and plain8 matrices are decoded on the CPU
//! (core.fitq.decode: stored rows, rotated fp32, then the original basis in fp64) and rounded once to bf16, ties to even.
//! Sign vectors are read through the matrix that names them (sign_in) and are not tensors of their own.
//! A refusal is returned as an error and named in a warning; the loader that receives it reports the failure.
const std = @import("std");
const fitq = @import("../../core/fitq.zig");
const round = @import("../../core/bf16_round.zig");

const Record = fitq.Record;
const decode = fitq.decode;

/// A FITQ drafter's tensors: every record but its sign vectors (the count `seen` reaches when all are read once).
pub fn tensors(f: *const fitq.File) usize {
    var n: usize = 0;
    for (f.records()) |r| {
        if (r.kind != .signs) n += 1;
    }
    return n;
}

pub const Reader = struct {
    gpa: std.mem.Allocator,
    f: *const fitq.File,
    out: std.ArrayList(u16) = .empty,
    orig: std.ArrayList(f32) = .empty,
    q: std.ArrayList(u8) = .empty,
    w: std.ArrayList(f32) = .empty,
    x: std.ArrayList(f64) = .empty,
    /// records read so far (each name once, as the safetensors loader counts its tensors)
    seen: usize = 0,

    pub fn init(gpa: std.mem.Allocator, f: *const fitq.File) Reader {
        return .{ .gpa = gpa, .f = f };
    }

    pub fn deinit(rd: *Reader) void {
        rd.out.deinit(rd.gpa);
        rd.orig.deinit(rd.gpa);
        rd.q.deinit(rd.gpa);
        rd.w.deinit(rd.gpa);
        rd.x.deinit(rd.gpa);
    }

    /// Record `name`, checked to have exactly `shape`; a missing or skipped one (SPEC §4.3) is named and refused.
    pub fn record(rd: *const Reader, name: []const u8, shape: []const usize) !*const Record {
        const r = try rd.f.index.lookup(name, null) orelse {
            std.log.warn("flash next DFlash2: no {s} in the drafter's FITQ file", .{name});
            return error.FlashNextDFlash2Tensors;
        };
        if (r.kind == .signs or r.rank != shape.len or !std.mem.eql(usize, r.shape[0..r.rank], shape)) {
            std.log.warn("flash next DFlash2: {s} in the drafter's FITQ file is {t} {any}, not {any}", .{ name, r.kind, r.shape[0..r.rank], shape });
            return error.FlashNextDFlash2Tensors;
        }
        return r;
    }

    /// `name`'s values [shape] as bf16 bytes, little-endian; valid until the next call.
    pub fn bf16Bytes(rd: *Reader, name: []const u8, shape: []const usize) ![]const u8 {
        const r = try rd.record(name, shape);
        rd.seen += 1;
        switch (r.kind) {
            .exact => {
                if (r.dtype != .bf16) {
                    std.log.warn("flash next DFlash2: {s} is exact {t} in the drafter's FITQ file, not bf16", .{ name, r.dtype.? });
                    return error.FlashNextDFlash2Tensors;
                }
                return r.parts.data[0 .. 2 * r.numel()];
            },
            .@"packed", .plain8 => {
                const v = try rd.original(r);
                try rd.out.resize(rd.gpa, v.len);
                for (v, rd.out.items) |x, *o| o.* = std.mem.nativeToLittle(u16, round.bits(x));
                return std.mem.sliceAsBytes(rd.out.items);
            },
            else => {
                std.log.warn("flash next DFlash2: {s} is {t} in the drafter's FITQ file, not a matrix or exact bf16", .{ name, r.kind });
                return error.FlashNextDFlash2Tensors;
            },
        }
    }

    /// A packed or plain8 record's original-basis values in fp32 (the values before the one bf16 rounding),
    /// decoded in row steps; valid until the next call.
    pub fn original(rd: *Reader, r: *const Record) ![]const f32 {
        std.debug.assert(r.kind == .@"packed" or r.kind == .plain8);
        const rows = r.shape[0];
        const d = r.shape[1];
        const step = @min(decode.rowStep(r), rows);
        try rd.q.resize(rd.gpa, step * d);
        try rd.w.resize(rd.gpa, step * d);
        try rd.x.resize(rd.gpa, step * d);
        try rd.orig.resize(rd.gpa, rows * d);
        const sign_in: []const u8 = if (r.sign_in) |s| (rd.f.record(s) orelse return error.FlashNextDFlash2Tensors).parts.bits else &.{};
        var lo: usize = 0;
        while (lo < rows) : (lo += step) {
            const hi = @min(rows, lo + step);
            decode.rows(r, lo, hi, rd.q.items, rd.w.items);
            decode.original(r, sign_in, lo, hi, rd.w.items, rd.orig.items[lo * d ..], rd.x.items);
        }
        return rd.orig.items;
    }
};

fn goldenPath(buf: []u8, name: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "zig/tests/fixtures/fitq_golden/{s}", .{name});
}

test "FITQ drafter reader: plain8 originals match the golden fp32 (SPEC §7.4 row margin), bf16 is one rounding, exact copied" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;
    var pb: [256]u8 = undefined;
    var f = fitq.File.open(gpa, io, try goldenPath(&pb, "drafter.fitq"), .{}) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest, // run from the repository root
        else => return err,
    };
    defer f.close(io);
    var eb: [256]u8 = undefined;
    const text = try std.Io.Dir.cwd().readFileAlloc(io, try goldenPath(&eb, "EXPECTED.json"), gpa, .limited(16 << 20));
    defer gpa.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    const want = parsed.value.object.get("files").?.object.get("drafter.fitq").?.object.get("tensors").?.object;
    var rd = Reader.init(gpa, &f);
    defer rd.deinit();
    var matrices: usize = 0;
    for (f.records()) |*r| {
        if (r.kind == .signs) continue;
        const shape = r.shape[0..r.rank];
        const bytes = try rd.bf16Bytes(r.name, shape);
        try t.expectEqual(2 * r.numel(), bytes.len);
        const g = want.get(r.name).?.object;
        if (r.kind == .exact) {
            var d: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(bytes, &d, .{});
            var hex: [64]u8 = undefined;
            _ = try std.fmt.bufPrint(&hex, "{x}", .{&d});
            try t.expectEqualStrings(g.get("raw_sha256").?.string, &hex);
            continue;
        }
        matrices += 1;
        const b64 = g.get("orig_f32_b64").?.string;
        const raw = try gpa.alloc(u8, try std.base64.standard.Decoder.calcSizeForSlice(b64));
        defer gpa.free(raw);
        try std.base64.standard.Decoder.decode(raw, b64);
        const v = try rd.original(r);
        try t.expectEqual(raw.len, 4 * v.len);
        // SPEC §7.4 and the golden test's rule (tests/fitq_golden.zig fitOf): the original basis is equal within a
        // row's max |want| x 2^-22, not bit for bit (fp64 butterflies against the reference's own order).
        const k = r.shape[1];
        var lo: usize = 0;
        while (lo < v.len) : (lo += k) {
            var d: f64 = 0;
            var m: f64 = 0;
            for (v[lo..][0..k], lo..) |x, i| {
                const ref: f32 = @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little));
                d = @max(d, @abs(@as(f64, x) - ref));
                m = @max(m, @abs(@as(f64, ref)));
            }
            try t.expect(d <= 0x1p-22 * m);
        }
        const again = try rd.bf16Bytes(r.name, shape); // the rounding of exactly those values
        for (v, 0..) |x, i| try t.expectEqual(round.bits(x), std.mem.readInt(u16, again[2 * i ..][0..2], .little));
    }
    try t.expectEqual(@as(usize, 3), matrices);
    try t.expectEqual(tensors(&f) + matrices, rd.seen); // each matrix read twice above
}

test "FITQ drafter reader: a wrong shape, a sign vector and a missing name are refused" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;
    var pb: [256]u8 = undefined;
    var f = fitq.File.open(gpa, io, try goldenPath(&pb, "drafter.fitq"), .{}) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer f.close(io);
    var rd = Reader.init(gpa, &f);
    defer rd.deinit();
    const log_level = t.log_level;
    t.log_level = .err; // the three refusals' warnings are expected
    defer t.log_level = log_level;
    try t.expectError(error.FlashNextDFlash2Tensors, rd.bf16Bytes("mtp_drafter.norm.weight", &.{127}));
    try t.expectError(error.FlashNextDFlash2Tensors, rd.bf16Bytes("DRAFT.in.mtp_drafter.fc", &.{384}));
    try t.expectError(error.FlashNextDFlash2Tensors, rd.bf16Bytes("mtp_drafter.nothing", &.{1}));
    try t.expectEqual(@as(usize, 0), rd.seen);
}
