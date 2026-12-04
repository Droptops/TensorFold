//! Resolve names from the engine against checkpoint tensor keys.
const std = @import("std");

pub fn storedName(store: anytype, requested: []const u8, buf: []u8) !?[]const u8 {
    if (store.contains(requested)) return requested;
    const aliases = .{
        .{ "language_model.model.", "model.language_model." },
        .{ "language_model.lm_head.", "lm_head." },
        .{ "language_model.mtp.", "mtp." },
    };
    inline for (aliases) |pair| {
        if (std.mem.startsWith(u8, requested, pair[0])) {
            const name = try std.fmt.bufPrint(buf, "{s}{s}", .{ pair[1], requested[pair[0].len..] });
            if (store.contains(name)) return name;
        }
    }
    return null;
}
