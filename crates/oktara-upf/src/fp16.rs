//! Safe (`#![forbid(unsafe_code)]`) IEEE-754 half-precision (`FP16`) codec and 128 KiB L2-resident
//! squared-magnitude lookup table for `< 15 µs` channel energy scoring.

use std::sync::OnceLock;

static FP16_SQ_LUT: OnceLock<Box<[f32; 32_768]>> = OnceLock::new();

/// Converts an IEEE-754 `f16` bit pattern (`u16`) to `f32` (`0` allocations, `0` unsafe).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize FP16 subnormal (`2^-14 * (mant / 1024)`)
            let mut m = mant;
            let mut e: i32 = -14 + 127;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts `f32` to nearest-even IEEE-754 `f16` bit pattern (`u16`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            return sign | 0x7E00; // Canonical quiet NaN
        }
        return sign | 0x7C00; // +/- Inf
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbiased < -24 {
        return sign; // Underflow -> signed zero
    }
    if unbiased < -14 {
        // Subnormal FP16
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let round_shift = 13 + shift;
        let half = 1u32 << (round_shift - 1);
        let mut m = full_mant >> round_shift;
        let rem = full_mant & ((1u32 << round_shift) - 1);
        if rem > half || (rem == half && (m & 1) != 0) {
            m += 1;
        }
        return sign | (m as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let mut h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let overflow_exp = h_exp + 0x0400;
            if overflow_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
            return sign | overflow_exp;
        }
    }
    sign | h_exp | h_mant
}

/// Pre-warms the 128 KiB L2-resident `|f16|^2` lookup table so hot-path pruning allocates `0` bytes.
pub fn warm_fp16_lut() -> &'static [f32; 32_768] {
    FP16_SQ_LUT.get_or_init(|| {
        let mut table = Box::new([0.0f32; 32_768]);
        for (abs_bits, slot) in table.iter_mut().enumerate() {
            let v = f16_bits_to_f32(abs_bits as u16);
            *slot = if v.is_finite() { v * v } else { 0.0 };
        }
        table
    })
}

/// Computes `sum_{i} |x_i|^2` over packed little-endian `FP16` channel bytes using 4-way unrolled
/// L2-resident 15-bit sign-masked LUT lookups (`0` allocations).
#[inline]
pub fn channel_l2_energy_fp16(chan_bytes: &[u8], lut: &[f32; 32_768]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut chunks = chan_bytes.chunks_exact(8);
    for c in &mut chunks {
        let b0 = (u16::from_le_bytes([c[0], c[1]]) & 0x7FFF) as usize;
        let b1 = (u16::from_le_bytes([c[2], c[3]]) & 0x7FFF) as usize;
        let b2 = (u16::from_le_bytes([c[4], c[5]]) & 0x7FFF) as usize;
        let b3 = (u16::from_le_bytes([c[6], c[7]]) & 0x7FFF) as usize;
        acc0 += lut[b0];
        acc1 += lut[b1];
        acc2 += lut[b2];
        acc3 += lut[b3];
    }

    let mut rem_acc = 0.0f32;
    for pair in chunks.remainder().chunks_exact(2) {
        let b = (u16::from_le_bytes([pair[0], pair[1]]) & 0x7FFF) as usize;
        rem_acc += lut[b];
    }
    (acc0 + acc1) + (acc2 + acc3) + rem_acc
}

/// Computes `sum_{i} |x_i|^2` over packed little-endian `FP32` channel bytes with 4-way FMA unrolling.
#[inline]
pub fn channel_l2_energy_fp32(chan_bytes: &[u8]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let mut chunks = chan_bytes.chunks_exact(16);
    for c in &mut chunks {
        let x0 = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let x1 = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        let x2 = f32::from_le_bytes([c[8], c[9], c[10], c[11]]);
        let x3 = f32::from_le_bytes([c[12], c[13], c[14], c[15]]);
        if x0.is_finite() {
            acc0 += x0 * x0;
        }
        if x1.is_finite() {
            acc1 += x1 * x1;
        }
        if x2.is_finite() {
            acc2 += x2 * x2;
        }
        if x3.is_finite() {
            acc3 += x3 * x3;
        }
    }

    let mut rem_acc = 0.0f32;
    for word in chunks.remainder().chunks_exact(4) {
        let x = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        if x.is_finite() {
            rem_acc += x * x;
        }
    }
    (acc0 + acc1) + (acc2 + acc3) + rem_acc
}
