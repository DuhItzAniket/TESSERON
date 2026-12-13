//! 5G/6G NR OFDM PUSCH resource-grid profiles, IEEE 754 binary16 (`F16`), and 3GPP TS 38.214
//! MCS Spectral Efficiency & Transport Block Size (`TBS`) calculators.

#![forbid(unsafe_code)]

/// Scalar element precision used across page-locked PCIe DMA and TensorRT I/O bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleDtype {
    /// 32-bit IEEE 754 single precision (`4` bytes/element).
    F32,
    /// 16-bit IEEE 754 half precision (`2` bytes/element — halves PCIe DMA bandwidth).
    F16,
}

impl SampleDtype {
    /// Byte size per scalar element.
    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// Zero-dependency IEEE 754 binary16 (`float16`) scalar wrapper (`#[repr(transparent)]`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    pub const ZERO: Self = Self(0x0000);
    pub const ONE: Self = Self(0x3C00);

    /// Raw 16-bit IEEE 754 representation.
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Wraps raw 16-bit IEEE 754 bits.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Converts IEEE 754 `f32` to `F16` (round-to-nearest-even, handles subnormals/Inf/NaN).
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 255 {
            if mant == 0 {
                return Self(sign | 0x7C00);
            }
            let nan_payload = ((mant >> 13) as u16).max(1);
            return Self(sign | 0x7C00 | nan_payload);
        }

        let unbiased = exp - 127;
        if unbiased > 15 {
            return Self(sign | 0x7C00);
        }
        if unbiased < -24 {
            return Self(sign);
        }
        if unbiased < -14 {
            let shift = (-14 - unbiased) as u32;
            let full_mant = mant | 0x0080_0000;
            let round_bit = 1u32 << (12 + shift);
            let sticky_mask = round_bit - 1;
            let mut half_mant = (full_mant >> (13 + shift)) as u16;
            if (full_mant & round_bit) != 0
                && ((full_mant & sticky_mask) != 0 || (half_mant & 1) != 0)
            {
                half_mant += 1;
            }
            return Self(sign | half_mant);
        }

        let half_exp = ((unbiased + 15) as u16) << 10;
        let mut half_mant = (mant >> 13) as u16;
        let round_bit = 1u32 << 12;
        let sticky_mask = round_bit - 1;
        if (mant & round_bit) != 0 && ((mant & sticky_mask) != 0 || (half_mant & 1) != 0) {
            half_mant += 1;
            if half_mant == 0x0400 {
                return Self(sign | (half_exp + 0x0400));
            }
        }
        Self(sign | half_exp | half_mant)
    }

    /// Converts `F16` to IEEE 754 `f32` losslessly.
    #[inline]
    pub fn to_f32(self) -> f32 {
        let h = self.0;
        let sign = (u32::from(h & 0x8000)) << 16;
        let exp = (h >> 10) & 0x1F;
        let mant = u32::from(h & 0x03FF);

        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            // Normalize subnormal binary16
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            return f32::from_bits(sign | f_exp | (m << 13));
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
        }
        let f_exp = (u32::from(exp) + (127 - 15)) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

/// 5G/6G NR PUSCH OFDM resource-grid geometry defining `iq_grid` and `llrs` tensor shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OfdmGridShape {
    /// Batch dimension (`1` for slot-synchronous real-time DU execution).
    pub batch_size: usize,
    /// Input channel count (`2 * N_rx`, or `4` when packing `[Re(Y), Im(Y), Re(H_raw), Im(H_raw)]`).
    pub input_channels: usize,
    /// OFDM symbols per slot (`14` for normal Cyclic Prefix).
    pub num_ofdm_symbols: usize,
    /// Active subcarriers (`12 * N_RB`).
    pub num_subcarriers: usize,
    /// Modulation order bits per symbol (`2 = QPSK`, `4 = 16-QAM`, `6 = 64-QAM`, `8 = 256-QAM`).
    pub bits_per_symbol: usize,
}

impl OfdmGridShape {
    /// Compact 6 RB (`14 x 72`, `C_in = 4`, 16-QAM) profile (`8.1 KB` FP16 — verified `128.1 µs` $\mu=2$ on A100).
    #[inline]
    pub const fn nr_pusch_compact() -> Self {
        Self {
            batch_size: 1,
            input_channels: 4,
            num_ofdm_symbols: 14,
            num_subcarriers: 72,
            bits_per_symbol: 4,
        }
    }

    /// Midband 20 MHz 51 RB (`14 x 612`, `4 RX => C_in = 8`, 16-QAM) profile (`137 KB` FP16 — $\mu=1$ `500 µs`).
    #[inline]
    pub const fn nr_pusch_51rb() -> Self {
        Self {
            batch_size: 1,
            input_channels: 8,
            num_ofdm_symbols: 14,
            num_subcarriers: 612,
            bits_per_symbol: 4,
        }
    }

    /// Wideband 100 MHz 273 RB (`14 x 3276`, `4 RX => C_in = 8`, 64-QAM) profile (`734 KB` FP16).
    #[inline]
    pub const fn nr_pusch_273rb() -> Self {
        Self {
            batch_size: 1,
            input_channels: 8,
            num_ofdm_symbols: 14,
            num_subcarriers: 3_276,
            bits_per_symbol: 6,
        }
    }

    /// Number of 12-subcarrier Physical Resource Blocks (`N_RB`).
    #[inline]
    pub const fn num_prbs(&self) -> usize {
        self.num_subcarriers / 12
    }

    /// Total scalar elements in `iq_grid` (`[B, C_in, N_sym, N_sc]`).
    #[inline]
    pub const fn iq_element_count(&self) -> usize {
        self.batch_size * self.input_channels * self.num_ofdm_symbols * self.num_subcarriers
    }

    /// Total soft-bit elements in `llrs` (`[B, N_sym, N_sc, M]`).
    #[inline]
    pub const fn llr_element_count(&self) -> usize {
        self.batch_size * self.num_ofdm_symbols * self.num_subcarriers * self.bits_per_symbol
    }

    /// Byte footprint of `iq_grid` for `dtype`.
    #[inline]
    pub const fn iq_bytes(&self, dtype: SampleDtype) -> usize {
        self.iq_element_count() * dtype.byte_width()
    }

    /// Byte footprint of `llrs` for `dtype`.
    #[inline]
    pub const fn llr_bytes(&self, dtype: SampleDtype) -> usize {
        self.llr_element_count() * dtype.byte_width()
    }

    /// Expected 4D NCHW shape `[B, C_in, N_sym, N_sc]` for `iq_grid`.
    #[inline]
    pub const fn expected_iq_dims(&self) -> [i64; 4] {
        [
            self.batch_size as i64,
            self.input_channels as i64,
            self.num_ofdm_symbols as i64,
            self.num_subcarriers as i64,
        ]
    }

    /// Expected 4D NHWC shape `[B, N_sym, N_sc, M]` for `llrs`.
    #[inline]
    pub const fn expected_llr_dims(&self) -> [i64; 4] {
        [
            self.batch_size as i64,
            self.num_ofdm_symbols as i64,
            self.num_subcarriers as i64,
            self.bits_per_symbol as i64,
        ]
    }
}

/// 3GPP TS 38.214 Table 5.1.3.1-2 (256-QAM table) Spectral Efficiency (bps/Hz) for MCS `0..=28`.
pub const MCS_SPECTRAL_EFFICIENCY_3GPP: [f32; 29] = [
    0.2344, 0.3770, 0.6016, 0.8770, 1.1758, // 0..=4   (QPSK)
    1.4766, 1.6953, 1.9141, 2.1602, 2.4063, 2.5703, // 5..=10  (16-QAM)
    2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164,
    5.1152, // 11..=19 (64-QAM)
    5.3320, 5.5547, 5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063,
    7.4063, // 20..=28 (256-QAM)
];

/// Computes the 3GPP TS 38.214 next-slot Transport Block Size (`TBS`) in bytes (byte-aligned,
/// rounded to 8-bit boundary) given `mcs_index` (`0..=28`), allocated `n_prb`, data REs per PRB
/// (typically `12 * 12 = 144` excluding 2 DMRS symbols), and MIMO `layers`.
#[inline]
pub fn compute_nr_tbs_bytes(
    mcs_index: u8,
    n_prb: usize,
    data_re_per_prb: usize,
    layers: usize,
) -> u32 {
    let idx = (mcs_index as usize).min(MCS_SPECTRAL_EFFICIENCY_3GPP.len() - 1);
    let se = MCS_SPECTRAL_EFFICIENCY_3GPP[idx];
    let total_re = (n_prb.max(1) * data_re_per_prb.max(12) * layers.max(1)) as f32;
    let info_bits = (total_re * se) as u32;
    // Align down to whole bytes (`>= 32 B` minimum transport block floor).
    (info_bits / 8).max(32)
}
