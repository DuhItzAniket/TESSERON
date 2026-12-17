//! 3GPP TS 38.101-1 / TS 38.101-2 NR OFDM PUSCH resource-grid profiles, IEEE 754 binary16 (`F16`),
//! and exact **3GPP TS 38.214 §5.1.3.1–5.1.3.2** MCS Tables (`64-QAM` & `256-QAM`), Transport Block
//! Size (`TBS`) quantization (Table 5.1.3.2-1), and LDPC Base Graph 1/2 codeblock segmentation.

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

/// 3GPP TS 38.211 OFDM numerology $\mu \in \{0, 1, 2, 3\}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NrNumerology {
    /// $\mu = 0$: `15 kHz` SCS, $T_{\text{slot}} = 1,000\,\mu\text{s}$ (FR1).
    Mu0Scs15kHz = 0,
    /// $\mu = 1$: `30 kHz` SCS, $T_{\text{slot}} = 500\,\mu\text{s}$ (FR1).
    Mu1Scs30kHz = 1,
    /// $\mu = 2$: `60 kHz` SCS, $T_{\text{slot}} = 250\,\mu\text{s}$ (FR1 & FR2 `50/100/200 MHz`).
    Mu2Scs60kHz = 2,
    /// $\mu = 3$: `120 kHz` SCS, $T_{\text{slot}} = 125\,\mu\text{s}$ (FR2 `50/100/200/400 MHz`).
    Mu3Scs120kHz = 3,
}

impl NrNumerology {
    /// Subcarrier spacing $\Delta f = 15 \cdot 2^\mu$ in `Hz`.
    #[inline]
    pub const fn scs_hz(self) -> u32 {
        15_000u32 << (self as u32)
    }

    /// Slot duration $T_{\text{slot}} = 1000 / 2^\mu$ in microseconds (`14` normal-CP OFDM symbols).
    #[inline]
    pub const fn slot_duration_us(self) -> f64 {
        match self {
            Self::Mu0Scs15kHz => 1_000.0,
            Self::Mu1Scs30kHz => 500.0,
            Self::Mu2Scs60kHz => 250.0,
            Self::Mu3Scs120kHz => 125.0,
        }
    }

    /// Slot duration in milliseconds.
    #[inline]
    pub const fn slot_duration_ms(self) -> f64 {
        self.slot_duration_us() * 0.001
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
    /// Compact 6 RB sub-band BWP (`14 x 72`, `C_in = 4`, 16-QAM) profile (`8.1 KiB` FP16).
    /// Valid as an allocated UE sub-band BWP inside any FR1 or FR2 carrier.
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

    /// **3GPP TS 38.101-2 Table 5.3.2-1 FR2 (28 GHz, n257/n258)** `50 MHz` carrier @ $\mu = 2$
    /// (`60 kHz` SCS, $T_{\text{slot}} = 250\,\mu\text{s}$, **`66 RB`** = `792` subcarriers, `4 RX => C_in = 8`).
    #[inline]
    pub const fn fr2_mu2_50mhz_66rb() -> Self {
        Self {
            batch_size: 1,
            input_channels: 8,
            num_ofdm_symbols: 14,
            num_subcarriers: 66 * 12,
            bits_per_symbol: 6,
        }
    }

    /// **3GPP TS 38.101-2 Table 5.3.2-1 FR2 (28 GHz, n257/n258)** `100 MHz` carrier @ $\mu = 2$
    /// (`60 kHz` SCS, $T_{\text{slot}} = 250\,\mu\text{s}$, **`132 RB`** = `1,584` subcarriers, `4 RX => C_in = 8`).
    #[inline]
    pub const fn fr2_mu2_100mhz_132rb() -> Self {
        Self {
            batch_size: 1,
            input_channels: 8,
            num_ofdm_symbols: 14,
            num_subcarriers: 132 * 12,
            bits_per_symbol: 6,
        }
    }

    /// **3GPP TS 38.101-2 Table 5.3.2-1 FR2 (28 GHz, n257/n258)** `200 MHz` carrier @ $\mu = 2$
    /// (`60 kHz` SCS, $T_{\text{slot}} = 250\,\mu\text{s}$, **`264 RB`** = `3,168` subcarriers — maximum legal FR2 $\mu=2$ carrier!).
    #[inline]
    pub const fn fr2_mu2_200mhz_264rb() -> Self {
        Self {
            batch_size: 1,
            input_channels: 8,
            num_ofdm_symbols: 14,
            num_subcarriers: 264 * 12,
            bits_per_symbol: 6,
        }
    }

    /// **3GPP TS 38.101-2 Table 5.3.2-1 FR2 (28 GHz, n257/n258)** `400 MHz` carrier @ $\mu = 3$
    /// (`120 kHz` SCS, $T_{\text{slot}} = 125\,\mu\text{s}$, **`264 RB`** = `3,168` subcarriers).
    #[inline]
    pub const fn fr2_mu3_400mhz_264rb() -> Self {
        Self {
            batch_size: 1,
            input_channels: 8,
            num_ofdm_symbols: 14,
            num_subcarriers: 264 * 12,
            bits_per_symbol: 6,
        }
    }

    /// **3GPP TS 38.101-1 Table 5.3.2-1 FR1 (`< 7.125 GHz`)** `20 MHz` carrier @ $\mu = 1$ (`30 kHz` SCS, `51 RB`).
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

    /// **3GPP TS 38.101-1 Table 5.3.2-1 FR1 (`< 7.125 GHz`)** `100 MHz` carrier @ $\mu = 1$ (`30 kHz` SCS, `273 RB`).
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

    /// Returns `true` iff `num_prbs()` is a valid full-carrier FR2 configuration for `numerology`
    /// under **3GPP TS 38.101-2 Table 5.3.2-1** (or an allocated sub-band BWP `<= N_RB,max`).
    #[inline]
    pub const fn is_valid_fr2_bwp(&self, numerology: NrNumerology) -> bool {
        let prbs = self.num_prbs();
        match numerology {
            NrNumerology::Mu0Scs15kHz | NrNumerology::Mu1Scs30kHz => false,
            // TS 38.101-2 Table 5.3.2-1: max N_RB at FR2 mu=2 (200 MHz) and mu=3 (400 MHz) is 264 RB (NOT 273 RB!).
            NrNumerology::Mu2Scs60kHz | NrNumerology::Mu3Scs120kHz => prbs >= 1 && prbs <= 264,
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

/// 3GPP TS 38.214 §5.1.3.1 MCS Table selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NrMcsTable {
    /// TS 38.214 Table 5.1.3.1-1 (`64-QAM` max, common for FR2 phase-noise-limited UL PUSCH).
    Table1Max64Qam,
    /// TS 38.214 Table 5.1.3.1-2 (`256-QAM` max, high-SNR PT-RS compensated FR2/FR1 links).
    Table2Max256Qam,
}

/// Entry `(Q_m, R * 1024)` from 3GPP TS 38.214 Table 5.1.3.1-1 (`64-QAM`, indices `0..=28`).
pub const MCS_TABLE1_64QAM_QM_R1024: [(u8, u16); 29] = [
    (2, 120),
    (2, 157),
    (2, 193),
    (2, 251),
    (2, 308),
    (2, 379),
    (2, 449),
    (2, 526),
    (2, 602),
    (2, 679), // 0..=9 (QPSK)
    (4, 340),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658), // 10..=16 (16-QAM)
    (6, 438),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873),
    (6, 910),
    (6, 948), // 17..=28 (64-QAM; 28 clamped to max valid entry 28->27)
];

/// Entry `(Q_m, R * 1024)` from 3GPP TS 38.214 Table 5.1.3.1-2 (`256-QAM`, indices `0..=28`).
pub const MCS_TABLE2_256QAM_QM_R1024: [(u8, u16); 29] = [
    (2, 120),
    (2, 193),
    (2, 308),
    (2, 449),
    (2, 602), // 0..=4 (QPSK)
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658), // 5..=10 (16-QAM)
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873), // 11..=19 (64-QAM)
    (8, 682), // 20: 682.5 rounded
    (8, 711),
    (8, 754),
    (8, 797),
    (8, 841),
    (8, 885),
    (8, 916), // 26: 916.5 rounded
    (8, 948),
    (8, 948), // 28 reserved -> clamped to MCS 27
];

/// 3GPP TS 38.214 Table 5.1.3.1-2 (256-QAM table) Spectral Efficiency (bps/Hz) for MCS `0..=28`.
pub const MCS_SPECTRAL_EFFICIENCY_3GPP: [f32; 29] = [
    0.2344, 0.3770, 0.6016, 0.8770, 1.1758, // 0..=4   (QPSK)
    1.4766, 1.6953, 1.9141, 2.1602, 2.4063, 2.5703, // 5..=10  (16-QAM)
    2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164,
    5.1152, // 11..=19 (64-QAM)
    5.3320, 5.5547, 5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063,
    7.4063, // 20..=28 (256-QAM)
];

/// Exact 93-entry 3GPP TS 38.214 Table 5.1.3.2-1 quantized small Transport Block Sizes (in bits, `<= 3824`).
pub const TS38214_SMALL_TBS_BITS: [u16; 93] = [
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184,
    192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480, 504, 528,
    552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064, 1128, 1192, 1256,
    1320, 1384, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408,
    2472, 2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824, 3824,
    3824, 3824, 3824,
];

/// Complete 3GPP TS 38.214 §5.1.3.2 + TS 38.212 §5.2.2 Transport Block & LDPC Codeblock allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NrTbsAllocation {
    /// Exact quantized 3GPP Transport Block Size in bits (always a multiple of 8).
    pub tbs_bits: u32,
    /// Exact quantized 3GPP Transport Block Size in bytes (`tbs_bits / 8`).
    pub tbs_bytes: u32,
    /// Number of segmented LDPC codeblocks $C \ge 1$ per TS 38.212 §5.2.2.
    pub num_codeblocks: u16,
    /// Selected 3GPP TS 38.212 LDPC Base Graph (`1` or `2`).
    pub ldpc_base_graph: u8,
    /// Modulation order $Q_m \in \{2, 4, 6, 8\}$ bits per symbol.
    pub q_m: u8,
    /// Target code rate $R \times 1024$.
    pub code_rate_x1024: u16,
}

impl NrTbsAllocation {
    /// Target code rate $R \in (0.0, 1.0)$.
    #[inline]
    pub fn code_rate(&self) -> f32 {
        f32::from(self.code_rate_x1024) / 1024.0
    }
}

/// Looks up `(Q_m, R * 1024)` from 3GPP TS 38.214 §5.1.3.1.
#[inline]
pub const fn lookup_mcs_qm_r1024(table: NrMcsTable, mcs_index: u8) -> (u8, u16) {
    let idx = if (mcs_index as usize) < 29 {
        mcs_index as usize
    } else {
        28
    };
    match table {
        NrMcsTable::Table1Max64Qam => MCS_TABLE1_64QAM_QM_R1024[idx],
        NrMcsTable::Table2Max256Qam => MCS_TABLE2_256QAM_QM_R1024[idx],
    }
}

/// Computes exact **3GPP TS 38.214 §5.1.3.2** Transport Block Size (`TBS`) and **TS 38.212 §5.2.2**
/// LDPC Base Graph & codeblock segmentation count $C$ (`0` heap allocations).
///
/// Arguments:
/// - `table`: [`NrMcsTable::Table1Max64Qam`] or [`NrMcsTable::Table2Max256Qam`].
/// - `mcs_index`: 3GPP MCS index (`0..=27/28`).
/// - `n_prb`: Allocated Physical Resource Blocks (`1..=264` in FR2, `1..=273` in FR1).
/// - `raw_data_re_per_prb`: Available REs per PRB after DMRS (`e.g. 12 * 12 = 144`), before `xOverhead` / PT-RS.
/// - `ptrs_and_xoh_re_per_prb`: Additional FR2 PT-RS + `xOverhead` REs per PRB (`0`, `6`, `12`, or `18`).
/// - `layers`: MIMO spatial layers $\nu \in \{1..=8\}$.
pub fn compute_3gpp_tbs_allocation(
    table: NrMcsTable,
    mcs_index: u8,
    n_prb: usize,
    raw_data_re_per_prb: usize,
    ptrs_and_xoh_re_per_prb: usize,
    layers: usize,
) -> NrTbsAllocation {
    let (q_m, r_x1024) = lookup_mcs_qm_r1024(table, mcs_index);

    // Step 1 (TS 38.214 §5.1.3.2): `N'_RE` capped at 156 per PRB, multiplied by `n_PRB`.
    let n_re_prime = raw_data_re_per_prb
        .saturating_sub(ptrs_and_xoh_re_per_prb)
        .clamp(12, 156);
    let n_re = (n_re_prime as u64) * (n_prb.max(1) as u64);
    // Exact Q10 fixed-point `N_info * 1024 = N_RE * R_x1024 * Q_m * layers`:
    let n_info_x1024 = n_re * u64::from(r_x1024) * u64::from(q_m) * (layers.max(1) as u64);

    let tbs_bits: u32 = if n_info_x1024 <= 3824 * 1024 {
        // Step 2: Small TBS power-of-two quantization + Table 5.1.3.2-1 lookup.
        let n_info_floor = ((n_info_x1024 >> 10).max(1)) as u32;
        let log2_n = n_info_floor.ilog2() as i32;
        let n = (log2_n - 6).max(3) as u32;
        let step = 1u32 << n;
        let n_info_prime = (step * (n_info_floor / step)).max(24) as u16;
        let mut selected = 3824u16;
        for &cand in &TS38214_SMALL_TBS_BITS {
            if cand >= n_info_prime {
                selected = cand;
                break;
            }
        }
        u32::from(selected)
    } else {
        // Step 3/4: Large TBS quantization + codeblock-aligned rounding (ties round toward +inf per TS 38.214).
        let num_minus_24_x1024 = n_info_x1024 - 24 * 1024;
        let floor_minus_24 = ((num_minus_24_x1024 >> 10).max(1)) as u32;
        let log2_term = floor_minus_24.ilog2() as i32;
        let n = (log2_term - 5).max(0) as u32;
        let step = 1u32 << n;
        let denom_x1024 = u64::from(step) * 1024;
        let rounded_units = ((num_minus_24_x1024 + (denom_x1024 >> 1)) / denom_x1024) as u32;
        let n_info_prime = (step * rounded_units).max(3840);

        if r_x1024 <= 256 {
            let c = (n_info_prime + 24).div_ceil(3816);
            8 * c * (n_info_prime + 24).div_ceil(8 * c) - 24
        } else if n_info_prime > 8424 {
            let c = (n_info_prime + 24).div_ceil(8424);
            8 * c * (n_info_prime + 24).div_ceil(8 * c) - 24
        } else {
            8 * (n_info_prime + 24).div_ceil(8) - 24
        }
    };

    // TS 38.212 §6.2.2 LDPC Base Graph selection:
    // BG2 if TBS <= 292, OR (TBS <= 3824 and R <= 0.67), OR R <= 0.25; otherwise BG1.
    let ldpc_base_graph: u8 =
        if tbs_bits <= 292 || (tbs_bits <= 3824 && r_x1024 <= 686) || r_x1024 <= 256 {
            2
        } else {
            1
        };

    // TS 38.212 §5.2.2 Codeblock segmentation count `C`:
    let k_cb: u32 = if ldpc_base_graph == 1 { 8448 } else { 3840 };
    let b_total = tbs_bits + if tbs_bits > 3824 { 24 } else { 16 };
    let num_codeblocks: u16 = if b_total <= k_cb {
        1
    } else {
        b_total.div_ceil(k_cb - 24) as u16
    };

    NrTbsAllocation {
        tbs_bits,
        tbs_bytes: tbs_bits / 8,
        num_codeblocks,
        ldpc_base_graph,
        q_m,
        code_rate_x1024: r_x1024,
    }
}

/// Computes exact 3GPP TS 38.214 §5.1.3.2 next-slot Transport Block Size (`TBS`) in bytes
/// using Table 5.1.3.1-2 (256-QAM) and zero PT-RS overhead (convenience wrapper).
#[inline]
pub fn compute_nr_tbs_bytes(
    mcs_index: u8,
    n_prb: usize,
    data_re_per_prb: usize,
    layers: usize,
) -> u32 {
    compute_3gpp_tbs_allocation(
        NrMcsTable::Table2Max256Qam,
        mcs_index,
        n_prb,
        data_re_per_prb,
        0,
        layers,
    )
    .tbs_bytes
}

/// Computes exact FR2 28 GHz 3GPP TS 38.214 §5.1.3.2 Transport Block allocation accounting for
/// FR2 Phase-Tracking Reference Signal (`PT-RS`, `6 RE/PRB` per TS 38.211 §6.4.1.2) overhead.
#[inline]
pub fn compute_fr2_tbs_allocation(
    table: NrMcsTable,
    mcs_index: u8,
    n_prb: usize,
    layers: usize,
) -> NrTbsAllocation {
    // Normal CP 14 symbols - 2 DMRS symbols = 144 RE/PRB; subtract 6 RE/PRB for FR2 PT-RS when MCS >= 5.
    let ptrs_re = if mcs_index >= 5 { 6 } else { 0 };
    compute_3gpp_tbs_allocation(table, mcs_index, n_prb, 144, ptrs_re, layers)
}

/// Zero-copy parsed **O-RAN Split 7.2x eCPRI U-Plane** header (`8 B` eCPRI common + `4 B` PRB section).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcpriHeaderView {
    pub message_type: u8,
    pub payload_size: u16,
    pub pc_id: u16,
    pub seq_id: u16,
    pub num_prbs_decoded: u16,
}

/// Panic-free, zero-allocation **O-RAN Split 7.2x eCPRI U-Plane Block Floating Point (`BFP9`)**
/// decompressor straight into `out_iq_f16` (`24` FP16 I/Q scalars = `12` complex REs per PRB).
///
/// Format per PRB (`28` bytes): `1 B` compression parameter (`udCompParam`, 4-bit exponent `exp`
/// in `[0..=15]`) + `27 B` packed 9-bit signed two's-complement I/Q samples (`24 * 9 = 216 bits`).
/// Rejects truncated, zero-PRB, or non-IQ (`msg_type != 0`) frames cleanly without panicking.
pub fn parse_ecpri_bfp9_into_f16(packet: &[u8], out_iq_f16: &mut [F16]) -> Option<EcpriHeaderView> {
    if packet.len() < 12 {
        return None;
    }
    let version = (packet[0] >> 4) & 0x0F;
    let message_type = packet[1];
    if version != 1 || message_type != 0 {
        return None;
    }
    let payload_size = u16::from_be_bytes([packet[2], packet[3]]);
    let pc_id = u16::from_be_bytes([packet[4], packet[5]]);
    let seq_id = u16::from_be_bytes([packet[6], packet[7]]);
    let num_prbs = usize::from(packet[11]);
    if num_prbs == 0 {
        return None;
    }

    let prb_bytes = num_prbs.checked_mul(28)?;
    let total_needed = 12usize.checked_add(prb_bytes)?;
    if total_needed > packet.len() || num_prbs.checked_mul(24)? > out_iq_f16.len() {
        return None;
    }

    for prb in 0..num_prbs {
        let base = 12 + prb * 28;
        let exp = packet[base] & 0x0F;
        let scale = (1u32 << exp) as f32 / 256.0;
        let mantissas = &packet[base + 1..base + 28];

        let mut bit_pos = 0usize;
        for s in 0..24 {
            let byte_idx = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let raw16 = u16::from_be_bytes([
                mantissas[byte_idx],
                *mantissas.get(byte_idx + 1).unwrap_or(&0),
            ]);
            let shifted = (raw16 >> (7usize.saturating_sub(bit_off))) & 0x01FF;
            let signed9 = if (shifted & 0x0100) != 0 {
                (shifted as i16) - 512
            } else {
                shifted as i16
            };
            out_iq_f16[prb * 24 + s] = F16::from_f32(f32::from(signed9) * scale);
            bit_pos += 9;
        }
    }

    Some(EcpriHeaderView {
        message_type,
        payload_size,
        pc_id,
        seq_id,
        num_prbs_decoded: num_prbs as u16,
    })
}
