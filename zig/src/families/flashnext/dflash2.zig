//! incoai's DFlash2 drafter for Flash Next on Metal: its weights, scratch, the target's taps and its context ring.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const st = @import("../../core/safetensors.zig");
const fitq = @import("../../core/fitq.zig");
const fitq_read = @import("dflash2_fitq_read.zig");
const fz = @import("replay.zig");
const cfg = @import("dflash2_config.zig");
const q4 = @import("dflash2_q4.zig");
pub const Config = cfg.Config;
pub const encode = @import("dflash2_encode.zig");
const Buf = fz.Buf;
const Run = fz.Run;
const D = fz.D;
const MAXR = fz.MAXR;
const VOCAB = fz.VOCAB;

/// Rows a block drafts over: the pending token and seven mask rows.
pub const BLOCK = 8;
/// Key and value ring rows a layer holds: a window of context and the block, whole 128-row blocks.
pub const RING = 2176;
/// The prompt's last rows whose taps a reply's first block can read (a window less its own row).
pub const PRE = 2048;
/// Rows one projection takes at once (the prompt's taps go through in runs of these).
pub const CHUNK = 32;
/// Chunks of 2048 logits a row's first top-k pass reads.
pub const CHUNKS = (VOCAB + 2047) / 2048;

comptime {
    std.debug.assert(D == (Config{}).hidden and VOCAB == (Config{}).vocab and BLOCK == (Config{}).block);
    std.debug.assert(RING >= (Config{}).window + BLOCK and CHUNKS * 16 <= 2048);
}

/// A projection's weights: bf16 [n][k], or 4-bit codes [n][k / 8] with a bf16 scale and bias every 64 inputs.
pub const Linear = struct { w: Buf, s: Buf = undefined, b: Buf = undefined, n: u32, k: u32, q4: bool = false };
pub const Conv = struct { proj: Linear, base: Buf };
pub const Layer = struct {
    in_norm: Buf,
    post_norm: Buf,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Buf,
    k_norm: Buf,
    gate: Linear,
    up: Linear,
    down: Linear,
    attn_conv: Conv,
    mlp_conv: Conv,
    keys: Buf, // the context ring: [RING][kv heads][128] bf16, a position at its slot position % RING
    vals: Buf,
};

pub const Kernel = enum { tap, linear8, linear32, linear8f, q4_8, q4_32, norm, conv, qk, attn, swiglu, ids, topk, walk };

/// Where the target's passes write the drafter's taps: a decode window's rows, or a prompt's last rows from `lo`.
pub const Taps = struct {
    pipe: mtl.Pipeline,
    win: Buf, // [MAXR][taps x width]: the window's rows in order
    pre: Buf, // [PRE][taps x width]: prompt position lo + i at row i
    lo: usize = 0,
    /// the target layers whose outputs are tapped, in the drafter's order (its config's target_layer_ids)
    ids: [cfg.taps.len]u32 = cfg.taps,
    /// the target's hidden width, one tap's row (its config's hidden)
    width: u32 = D,

    const Args = extern struct { rows: u32, width: u32, slot: u32, taps: u32, cap: u32, shift: i32 };

    /// At the start of target layer `i`: the streams `h` after layer i - 1 when the drafter reads it. `pos`: a
    pub fn at(t: *const Taps, r: *Run, h: Buf, rows: usize, i: usize, pos: ?usize) void {
        if (i == 0 or rows == 0) return;
        const slot = std.mem.indexOfScalar(u32, &t.ids, @intCast(i - 1)) orelse return;
        var a: Args = .{ .rows = @intCast(rows), .width = t.width, .slot = @intCast(slot), .taps = t.ids.len, .cap = MAXR, .shift = 0 };
        var out = t.win;
        if (pos) |p| {
            if (p + rows <= t.lo or p >= t.lo + PRE) return;
            a.cap = PRE;
            a.shift = @intCast(@as(i64, @intCast(p)) - @as(i64, @intCast(t.lo)));
            out = t.pre;
        }
        r.enc.setPipeline(t.pipe);
        r.enc.setBuffer(h.b, h.off, 0);
        r.enc.setValue(a, 1);
        r.enc.setBuffer(out.b, out.off, 2);
        r.enc.dispatchThreads(mtl.Size.of(t.width, rows, 1), mtl.Size.of(256, 1, 1));
        if (!r.serial) r.enc.barrier();
    }
};

/// The drafter's scratch; block rows unless noted.
pub const Scratch = struct {
    ids: Buf,
    h: [2]Buf, // the residual, two buffers a layer's two sublayers alternate
    xn: Buf,
    xc: Buf,
    dyn: Buf,
    q: Buf,
    qr: Buf,
    kr: Buf, // CHUNK rows: an absorb's keys too
    vr: Buf,
    attn: Buf,
    ob: Buf,
    g: Buf,
    u: Buf,
    act: Buf,
    fin: Buf, // the mask rows normed: the head's and the selector's input
    logits: Buf,
    proj: Buf,
    tv: Buf,
    ti: Buf,
    uv: Buf,
    ui: Buf,
    probs: Buf, // f32 a mask slot: the selector's chance of its pick (df_walk), for a chain's stop
    fcx: Buf, // CHUNK rows: an absorb's fused taps, then normed
    hn: Buf,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    r: *Run,
    c: Config,
    pipes: [@typeInfo(Kernel).@"enum".field_names.len]mtl.Pipeline,
    fc: Linear,
    hidden_norm: Buf,
    norm: Buf,
    hproj: Linear,
    pred: Buf,
    succ: Buf,
    layers: [5]Layer,
    s: Scratch,
    taps: Taps,
    begin: u32 = 0, // the first position this reply's context holds
    chain: ?Chain = null, // CUDA's greedy chain rule in place of the engine's adaptive depth (TF_FLASHNEXT_DFLASH2_ADAPTIVE=0)
    bytes: usize = 0, // device bytes the drafter holds

    pub fn pipe(d: *const Drafter, k: Kernel) mtl.Pipeline {
        return d.pipes[@backingInt(k)];
    }

    /// The drafter in `dir` (config.json beside model.safetensors, or beside a FITQ drafter written for `target`)
    /// on the target's device; `bits` 0 keeps its bf16 (a FITQ drafter's matrices decoded to bf16 at load)
    pub fn load(gpa: std.mem.Allocator, io: std.Io, r: *Run, dir: []const u8, bits: u8, target: ?fitq.Target) !*Drafter {
        if (bits != 0 and bits != 4) return error.FlashNextDFlash2Bits;
        // the config the served target pairs with: Qwen4-35B-A3B's drafter (causal, taps 19/23/27/31/35), else the 125B's
        const want: Config = if (r.shape.id == .qwen4_35b) cfg.qwen4_moe else .{};
        const c = try readConfig(gpa, io, dir, want);
        if (c.hidden != r.shape.hidden or c.vocab != VOCAB) return error.FlashNextDFlash2Shape;
        var src = try Src.open(gpa, io, dir, target);
        defer src.close(io);
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .gpa = gpa, .r = r, .c = c, .pipes = undefined, .fc = undefined, .hidden_norm = undefined, .norm = undefined, .hproj = undefined, .pred = undefined, .succ = undefined, .layers = undefined, .s = undefined, .taps = undefined };
        const held0 = r.device.allocated();
        var w: Weights = .{ .r = r, .src = &src, .q4 = bits == 4 };
        const h: usize = c.hidden;
        const dyn: usize = 4 * (h / c.group);
        d.fc = try w.linear("fc.weight", h, c.tapWidth());
        d.hidden_norm = try w.vector("hidden_norm.weight", &.{h});
        d.norm = try w.vector("norm.weight", &.{h});
        w.q4 = false; // the selector's projection and codebooks as published
        d.hproj = try w.linear("candidate_selector.hidden_projection.weight", c.rank, h);
        d.pred = try w.vector("candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank });
        d.succ = try w.vector("candidate_selector.successor_codebook", &.{ c.vocab, c.rank });
        w.q4 = bits == 4;
        const qw: usize = c.heads * c.head_dim;
        const kvw: usize = c.kv_heads * c.head_dim;
        for (&d.layers, 0..) |*l, i| {
            var nb: [96]u8 = undefined;
            const n = struct {
                fn of(out: []u8, layer: usize, suffix: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(out, "layers.{d}.{s}", .{ layer, suffix });
                }
            }.of;
            l.* = .{
                .in_norm = try w.vector(try n(&nb, i, "input_layernorm.weight"), &.{h}),
                .post_norm = try w.vector(try n(&nb, i, "post_attention_layernorm.weight"), &.{h}),
                .q = try w.linear(try n(&nb, i, "self_attn.q_proj.weight"), qw, h),
                .k = try w.linear(try n(&nb, i, "self_attn.k_proj.weight"), kvw, h),
                .v = try w.linear(try n(&nb, i, "self_attn.v_proj.weight"), kvw, h),
                .o = try w.linear(try n(&nb, i, "self_attn.o_proj.weight"), h, qw),
                .q_norm = try w.vector(try n(&nb, i, "self_attn.q_norm.weight"), &.{c.head_dim}),
                .k_norm = try w.vector(try n(&nb, i, "self_attn.k_norm.weight"), &.{c.head_dim}),
                .gate = try w.linear(try n(&nb, i, "mlp.gate_proj.weight"), c.intermediate, h),
                .up = try w.linear(try n(&nb, i, "mlp.up_proj.weight"), c.intermediate, h),
                .down = try w.linear(try n(&nb, i, "mlp.down_proj.weight"), h, c.intermediate),
                .attn_conv = .{ .proj = try w.linear(try n(&nb, i, "attention_conv.kernel_projection.weight"), dyn, h), .base = try w.vector(try n(&nb, i, "attention_conv.base_kernel"), &.{ 2, 2, h }) },
                .mlp_conv = .{ .proj = try w.linear(try n(&nb, i, "mlp_conv.kernel_projection.weight"), dyn, h), .base = try w.vector(try n(&nb, i, "mlp_conv.base_kernel"), &.{ 2, 2, h }) },
                .keys = try buf(r, RING * kvw * 2),
                .vals = try buf(r, RING * kvw * 2),
            };
        }
        if (w.seen() != src.tensors()) return error.FlashNextDFlash2Tensors; // a tensor this port does not read
        const lib = try r.ownResource(try mtl.Library.fromSource(r.device, ks.flashnext_dflash2, mtl.CompileOptions.mlx()));
        inline for (@typeInfo(Kernel).@"enum".field_names, 0..) |name, i| d.pipes[i] = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "df_" ++ name, false));
        const ffn: usize = c.intermediate;
        const tw: usize = c.tapWidth();
        d.s = .{
            .ids = try buf(r, BLOCK * 4),
            .h = .{ try buf(r, BLOCK * h * 2), try buf(r, BLOCK * h * 2) },
            .xn = try buf(r, BLOCK * h * 2),
            .xc = try buf(r, BLOCK * h * 2),
            .dyn = try buf(r, BLOCK * dyn * 2),
            .q = try buf(r, BLOCK * qw * 2),
            .qr = try buf(r, BLOCK * qw * 2),
            .kr = try buf(r, CHUNK * kvw * 2),
            .vr = try buf(r, CHUNK * kvw * 2),
            .attn = try buf(r, BLOCK * qw * 2),
            .ob = try buf(r, BLOCK * h * 2),
            .g = try buf(r, BLOCK * ffn * 2),
            .u = try buf(r, BLOCK * ffn * 2),
            .act = try buf(r, BLOCK * ffn * 2),
            .fin = try buf(r, BLOCK * h * 2),
            .logits = try buf(r, BLOCK * VOCAB * 2),
            .proj = try buf(r, BLOCK * c.rank * 4), // fp32
            .tv = try buf(r, BLOCK * CHUNKS * c.topk * 4),
            .ti = try buf(r, BLOCK * CHUNKS * c.topk * 4),
            .uv = try buf(r, BLOCK * c.topk * 4),
            .ui = try buf(r, BLOCK * c.topk * 4),
            .probs = try buf(r, BLOCK * 4),
            .fcx = try buf(r, CHUNK * h * 2),
            .hn = try buf(r, CHUNK * h * 2),
        };
        d.taps = .{ .pipe = d.pipe(.tap), .win = try buf(r, MAXR * tw * 2), .pre = try buf(r, PRE * tw * 2), .ids = c.target_layer_ids, .width = c.hidden };
        d.bytes = r.device.allocated() - held0;
        d.chain = try chainRule(r.shape.id == .qwen4_35b);
        std.log.info("flash next: DFlash2 drafter from {s} ({s}{s}, {d} MiB on the device)", .{ dir, if (src == .fitq) "FITQ matrices decoded to " else "", if (bits == 4) "4-bit projections" else "bf16", d.bytes >> 20 });
        return d;
    }

    /// The struct alone: its buffers and pipelines belong to the target's Run, which frees them.
    pub fn deinit(d: *Drafter) void {
        d.gpa.destroy(d);
    }

    /// A reply's prompt from `from` to `end`: its passes keep the taps of the rows the first block can read.
    pub fn promptBegin(d: *Drafter, from: usize, end: usize) void {
        d.taps.lo = @max(from, end -| (d.c.window - 1));
    }
};

/// --drafter's directory and --drafter-bits (0: its bf16 weights, 4: its projections quantized at load); `target`
/// is the served FITQ file's identity a FITQ drafter must name (null: the target is not a FITQ file).
pub const Open = struct { dir: []const u8, bits: u8, target: ?fitq.Target = null };

/// The drafter in `o` loaded onto `eng`'s device for its replies' rounds; `why` names a refusal or load failure.
pub fn attach(gpa: std.mem.Allocator, io: std.Io, eng: *@import("engine.zig").Engine, o: Open, a: std.mem.Allocator, why: *[]const u8) !void {
    if (eng.r.tp != null) {
        why.* = "--drafter drafts on one Mac: serve Flash Next without --speed-up, or without --drafter";
        return error.DrafterOnPair;
    }
    eng.df = Drafter.load(gpa, io, eng.r, o.dir, o.bits, o.target) catch |err| {
        why.* = try std.fmt.allocPrint(a, "the DFlash2 drafter in {s} cannot load for Flash Next ({s})", .{ o.dir, @errorName(err) });
        return err;
    };
}

/// CUDA's greedy chain for one request (cuda_lanes_dflash.zig): up to `depth` drafts, cut by the stop rule on the
/// selector's chances. Only FITQ rounds cut (they wait for the drafter on the host anyway); others draft `depth`.
pub const Chain = struct { depth: usize, stop: f64 };

/// TF_FLASHNEXT_DFLASH2_ADAPTIVE=0: the chain at TF_FLASHNEXT_DRAFTS_GREEDY (capped at a block's seven) and
/// TF_FLASHNEXT_CONFIDENCE, as CUDA reads them; 1 keeps the engine's adaptive depth. Unset: the chain for Qwen4-35B-A3B
/// (on the M5 Ultra it drafts code 11% faster and prose as fast), the adaptive depth for every other target.
fn chainRule(qwen4: bool) !?Chain {
    const environment = @import("sys").environment;
    if (try environment.read(bool, "TF_FLASHNEXT_DFLASH2_ADAPTIVE", !qwen4)) return null;
    const greedy = try environment.read(usize, "TF_FLASHNEXT_DRAFTS_GREEDY", 8);
    return .{ .depth = @max(1, @min(greedy, BLOCK - 1)), .stop = try environment.read(f64, "TF_FLASHNEXT_CONFIDENCE", -0.4) };
}

/// The drafts a chain proposes from its chances, as CUDA's Stop (cuda_mtp.zig) takes them: c > 0, a later draft only
/// at or above c; c < 0, while the running product stays at or above -c (the first draft always); 0, every draft.
pub fn chainCut(probs: []const f32, c: f64) usize {
    var product: f64 = 1.0;
    for (probs, 0..) |pf, j| {
        const p: f64 = pf;
        if (c > 0) {
            if (p < c) return if (j == 0) 1 else j;
        } else if (c < 0) {
            product *= p;
            if (product < -c) return if (j == 0) 1 else j;
        }
    }
    return probs.len;
}

test "a chain's cut matches CUDA's stop rule" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 2), chainCut(&.{ 0.8, 0.6, 0.8, 0.9 }, -0.4)); // 0.8, 0.48, then 0.384
    try t.expectEqual(@as(usize, 1), chainCut(&.{ 0.3, 0.9 }, -0.4)); // the first always
    try t.expectEqual(@as(usize, 3), chainCut(&.{ 0.9, 0.9, 0.9 }, -0.4));
    try t.expectEqual(@as(usize, 1), chainCut(&.{ 0.5, 0.9 }, 0.6)); // per draft: the first proposed, then stop
    try t.expectEqual(@as(usize, 2), chainCut(&.{ 0.7, 0.7, 0.5 }, 0.6));
    try t.expectEqual(@as(usize, 3), chainCut(&.{ 0.01, 0.01, 0.01 }, 0));
    try t.expectEqual(@as(usize, 0), chainCut(&.{}, -0.4));
}

fn buf(r: *Run, n: usize) !Buf {
    return .{ .b = try r.buffer(n) };
}

fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, want: Config) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    return cfg.parseForTarget(gpa, text, want);
}

/// The served FITQ folder's identity a FITQ drafter must name (core.fitq.pairDrafter); null when `dir` holds no FITQ file.
pub fn fitqTarget(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?fitq.Target {
    if (!try fitq.present(io, dir)) return null;
    var h = try fitq.Header.read(gpa, io, dir, null);
    defer h.deinit();
    return h.target;
}

/// Where the drafter's tensors are read: model.safetensors (every tensor bf16) or a FITQ drafter (model.fitq).
const Src = union(enum) {
    st: struct { file: st.File, seen: usize = 0 },
    fitq: struct { file: fitq.File, gpa: std.mem.Allocator, rd: ?fitq_read.Reader = null },

    /// `dir`'s drafter: a FITQ one (every SPEC check, paired with `target`) or model.safetensors; both is refused.
    fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: ?fitq.Target) !Src {
        const coded = try fitq.present(io, dir);
        const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(path);
        const plain = blk: {
            std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
                error.FileNotFound => break :blk false,
                else => return err,
            };
            break :blk true;
        };
        if (coded and plain) {
            std.log.err("flash next DFlash2: {s} holds both a FITQ file and model.safetensors", .{dir});
            return error.FlashNextDFlash2Folder;
        }
        if (!coded) return .{ .st = .{ .file = try st.File.open(gpa, io, path) } };
        const want = target orelse {
            std.log.err("flash next DFlash2: {s} is a FITQ drafter, but the served target is not a FITQ file: nothing to pair it with", .{dir});
            return error.FlashNextDFlash2TargetNotFitq;
        };
        var f = try fitq.File.open(gpa, io, dir, .{ .records = .home });
        errdefer f.close(io);
        try checkFitq(&f, dir, want);
        return .{ .fitq = .{ .file = f, .gpa = gpa } };
    }

    fn close(s: *Src, io: std.Io) void {
        switch (s.*) {
            .st => |*x| x.file.closeCopied(io),
            .fitq => |*x| {
                if (x.rd) |*rd| rd.deinit();
                x.file.close(io);
            },
        }
    }

    /// The tensors the port must read: every safetensors name, or every FITQ record but its sign vectors.
    fn tensors(s: *Src) usize {
        return switch (s.*) {
            .st => |*x| x.file.names.count(),
            .fitq => |*x| fitq_read.tensors(&x.file),
        };
    }
};

/// A FITQ drafter's meta and roles: a complete file for `target`, its layers named `layers.`, every tensor `drafter`.
fn checkFitq(f: *const fitq.File, dir: []const u8, target: fitq.Target) !void {
    if (f.partial != null) {
        std.log.err("flash next DFlash2: {s}'s FITQ file is a layer-set file (meta.partial), not a drafter", .{dir});
        return error.FlashNextDFlash2Fitq;
    }
    var why: fitq.Why = .{};
    fitq.pairDrafter(f, target, &why) catch |err| {
        std.log.err("flash next DFlash2: {s} is not the served target's drafter: {s}", .{ dir, why.text() });
        return err;
    };
    for (f.records()) |r| {
        if (r.kind == .signs or std.mem.eql(u8, r.role, "drafter")) continue;
        std.log.err("flash next DFlash2: {s}'s {s} has role {s}, not drafter", .{ dir, r.name, r.role });
        return error.FlashNextDFlash2Fitq;
    }
}

/// The checkpoint's tensors copied (or quantized) into device buffers the target's Run holds.
const Weights = struct {
    r: *Run,
    src: *Src,
    q4: bool,

    fn seen(w: *const Weights) usize {
        return switch (w.src.*) {
            .st => |x| x.seen,
            .fitq => |x| if (x.rd) |rd| rd.seen else 0,
        };
    }

    /// `name`'s bf16 bytes [shape]: as stored in model.safetensors, or a FITQ record's (valid until the next call).
    fn get(w: *Weights, name: []const u8, shape: []const usize) ![]const u8 {
        switch (w.src.*) {
            .st => |*x| {
                const t = x.file.get(name) orelse {
                    std.log.err("flash next DFlash2: no tensor {s}", .{name});
                    return error.FlashNextDFlash2Tensors;
                };
                if (!t.is(.bf16, shape)) {
                    std.log.err("flash next DFlash2: {s} is not bf16 {any}", .{ name, shape });
                    return error.FlashNextDFlash2Tensors;
                }
                x.seen += 1;
                return t.bytes;
            },
            .fitq => |*x| {
                if (x.rd == null) x.rd = .init(x.gpa, &x.file); // on first use: `file` sits at its final address
                return x.rd.?.bf16Bytes(name, shape);
            },
        }
    }

    fn vector(w: *Weights, name: []const u8, shape: []const usize) !Buf {
        const bytes = try w.get(name, shape);
        const b = try buf(w.r, bytes.len);
        @memcpy(b.b.contents()[0..bytes.len], bytes);
        return b;
    }

    fn linear(w: *Weights, name: []const u8, n: usize, k: usize) !Linear {
        if (!w.q4) {
            const b = try w.vector(name, &.{ n, k });
            return .{ .w = b, .n = @intCast(n), .k = @intCast(k) };
        }
        const bytes = try w.get(name, &.{ n, k });
        if (k % 64 != 0) return error.FlashNextDFlash2Tensors;
        const groups = k / 64;
        const l: Linear = .{ .w = try buf(w.r, n * k / 2), .s = try buf(w.r, n * groups * 2), .b = try buf(w.r, n * groups * 2), .n = @intCast(n), .k = @intCast(k), .q4 = true };
        const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, bytes);
        q4.quantize(src, n, k, l.w.b.slice(u32, n * k / 8), l.s.b.slice(u16, n * groups), l.b.b.slice(u16, n * groups));
        return l;
    }
};
