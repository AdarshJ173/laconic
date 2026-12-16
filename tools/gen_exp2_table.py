"""Generate the fixed-point 2^x table used by laconic-core (src/fixed.rs).

EXP2_Q30[i] = round(2^30 * 2^(i/256)) for i in 0..=256. float64 has 53 bits of
mantissa, more than enough to round these 31-bit integers exactly. The codec never
evaluates floating point at runtime; this table is the only bridge from the reals.
"""
vals = [round((1 << 30) * 2 ** (i / 256)) for i in range(257)]
assert vals[0] == 1 << 30 and vals[256] == 1 << 31
lines = []
for i in range(0, 257, 8):
    lines.append("    " + ", ".join(str(v) for v in vals[i:i + 8]) + ",")
print("pub(crate) const EXP2_Q30: [u32; 257] = [\n" + "\n".join(lines) + "\n];")
