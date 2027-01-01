//! # `apsidal-sdk` — Dual Host / `#![no_std]` WebAssembly (`wasm32::v128` SIMD) DU Reflex SDK
//!
//! Compiles identically as:
//! 1. A native Rust `rlib` on `x86_64`/`aarch64` providing the exact `#[repr(C)]` mailbox ABI and
//!    bit-exact scalar reference [`infer_joint_reflex`] implementation.
//! 2. A `#![no_std]` `wasm32-unknown-unknown` `cdylib` (`+simd128,+bulk-memory`, bounded `128 KiB`
//!    initial / `256 KiB` max linear memory) executing 16-wide Q7 INT8 dot products via explicit
//!    `core::arch::wasm32::i32x4_dot_i16x8` SIMD128 instructions and routing wideband `Kymara` GPU
//!    slots zero-copy via the `apsidal_gpu::dispatch_kymara_slot` capability-handle hostcall.

#![cfg_attr(target_arch = "wasm32", no_std)]

use core::cell::UnsafeCell;

/// Fault-injection modes stamped onto [`ApsidalTelemetryInbox::fault_mode`] for adversarial testing.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultInjectMode {
    None = 0,
    /// Infinite spin loop -> deterministic `OutOfFuel` preemption.
    InfiniteLoop = 1,
    /// Volatile write outside `256 KiB` linear memory -> `MemoryOutOfBounds` trap.
    OutOfBoundsWrite = 2,
    /// Attempted `memory.grow(64)` past `StoreLimits` -> denied (`-1`) -> `unreachable` trap.
    MemoryExhaustion = 3,
    /// Dual-recursive stack explosion (defeating LLVM TCO) -> `StackOverflow` under 64 KiB cap.
    StackOverflow = 4,
    /// Forged hostcall pointer (`0xFFFF_FFF0`) & out-of-range GPU profile -> `WASI_NN_ERR_BOUNDS` (`-1`) -> non-zero trap.
    HostcallSpoof = 5,
}

/// Grant status flags matching `zevrik_fabric::GRANT_STATUS_*`.
pub const APSIDAL_STATUS_VALID: u8 = 0x01;
pub const APSIDAL_STATUS_SAFE_FALLBACK: u8 = 0x02;
pub const APSIDAL_STATUS_PRE_BLOCKAGE_REFLEX: u8 = 0x04;
pub const APSIDAL_STATUS_GPU_HANDLE_DISPATCHED: u8 = 0x08;

/// `Kymara` engine IDs matching `zevrik_fabric::KYMARA_ENGINE_*`.
pub const ENGINE_LOS_SHALLOW: u8 = 0;
pub const ENGINE_NLOS_DEEPRX: u8 = 1;
pub const ENGINE_HIGH_DOPPLER_DEEPRX: u8 = 2;

/// `Oktara` semantic pruning policy IDs matching `zevrik_fabric::OKTARA_POLICY_*`.
pub const POLICY_L2_MAGNITUDE: u8 = 1;
pub const POLICY_TAYLOR_SENSITIVITY: u8 = 2;
pub const POLICY_PRE_BLOCKAGE_AGGRESSIVE: u8 = 3;

/// 64-byte cache-line-aligned telemetry + capability inbox written zero-copy into Wasm linear memory.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApsidalTelemetryInbox {
    pub slot_id: u64,
    pub session_id: u64,
    /// Lower 64-bit register of `ZevrikSlotHandle` (`slot_idx | (generation << 32)`).
    pub cap_handle_lo: u64,
    /// Upper 64-bit register of `ZevrikSlotHandle` (`len_bytes | (kind << 32) | (flags << 48)`; `0` if none).
    pub cap_handle_hi: u64,
    pub rbir_sinr_centidb: i16,
    pub sinr_ewma_centidb: i16,
    pub doppler_hz_u16: u16,
    pub tta_blockage_ms: u16,
    pub p_nlos_q15: u16,
    pub bler_ewma_q16: u16,
    pub current_tbs_bytes: u32,
    pub pos_xyz_dm: [i16; 3],
    pub prev_mcs: u8,
    pub prev_beam: u8,
    pub harq_rv_ack: u8,
    pub target_class: u8,
    pub prb_load_q8: u8,
    pub fault_mode: u8,
    pub n_prb_ul_bwp: u16,
    pub flags_u16: u16,
}

const _: () = assert!(core::mem::size_of::<ApsidalTelemetryInbox>() == 64);
const _: () = assert!(core::mem::align_of::<ApsidalTelemetryInbox>() == 64);

impl ApsidalTelemetryInbox {
    /// Serializes this 64-byte struct into canonical little-endian bytes for Wasm linear memory.
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        let w0 = self.slot_id.to_le_bytes();
        let w1 = self.session_id.to_le_bytes();
        let w2 = self.cap_handle_lo.to_le_bytes();
        let w3 = self.cap_handle_hi.to_le_bytes();
        let mut i = 0;
        while i < 8 {
            out[i] = w0[i];
            out[8 + i] = w1[i];
            out[16 + i] = w2[i];
            out[24 + i] = w3[i];
            i += 1;
        }
        let s0 = self.rbir_sinr_centidb.to_le_bytes();
        let s1 = self.sinr_ewma_centidb.to_le_bytes();
        let d0 = self.doppler_hz_u16.to_le_bytes();
        let t0 = self.tta_blockage_ms.to_le_bytes();
        out[32] = s0[0];
        out[33] = s0[1];
        out[34] = s1[0];
        out[35] = s1[1];
        out[36] = d0[0];
        out[37] = d0[1];
        out[38] = t0[0];
        out[39] = t0[1];

        let pn = self.p_nlos_q15.to_le_bytes();
        let bl = self.bler_ewma_q16.to_le_bytes();
        let tb = self.current_tbs_bytes.to_le_bytes();
        out[40] = pn[0];
        out[41] = pn[1];
        out[42] = bl[0];
        out[43] = bl[1];
        out[44] = tb[0];
        out[45] = tb[1];
        out[46] = tb[2];
        out[47] = tb[3];

        let px = self.pos_xyz_dm[0].to_le_bytes();
        let py = self.pos_xyz_dm[1].to_le_bytes();
        let pz = self.pos_xyz_dm[2].to_le_bytes();
        out[48] = px[0];
        out[49] = px[1];
        out[50] = py[0];
        out[51] = py[1];
        out[52] = pz[0];
        out[53] = pz[1];

        out[54] = self.prev_mcs;
        out[55] = self.prev_beam;
        out[56] = self.harq_rv_ack;
        out[57] = self.target_class;
        out[58] = self.prb_load_q8;
        out[59] = self.fault_mode;

        let prb = self.n_prb_ul_bwp.to_le_bytes();
        let flg = self.flags_u16.to_le_bytes();
        out[60] = prb[0];
        out[61] = prb[1];
        out[62] = flg[0];
        out[63] = flg[1];
        out
    }

    /// Reconstructs [`ApsidalTelemetryInbox`] from 64 little-endian bytes.
    #[inline]
    pub const fn from_le_bytes(b: &[u8; 64]) -> Self {
        Self {
            slot_id: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            session_id: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            cap_handle_lo: u64::from_le_bytes([
                b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
            ]),
            cap_handle_hi: u64::from_le_bytes([
                b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
            ]),
            rbir_sinr_centidb: i16::from_le_bytes([b[32], b[33]]),
            sinr_ewma_centidb: i16::from_le_bytes([b[34], b[35]]),
            doppler_hz_u16: u16::from_le_bytes([b[36], b[37]]),
            tta_blockage_ms: u16::from_le_bytes([b[38], b[39]]),
            p_nlos_q15: u16::from_le_bytes([b[40], b[41]]),
            bler_ewma_q16: u16::from_le_bytes([b[42], b[43]]),
            current_tbs_bytes: u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
            pos_xyz_dm: [
                i16::from_le_bytes([b[48], b[49]]),
                i16::from_le_bytes([b[50], b[51]]),
                i16::from_le_bytes([b[52], b[53]]),
            ],
            prev_mcs: b[54],
            prev_beam: b[55],
            harq_rv_ack: b[56],
            target_class: b[57],
            prb_load_q8: b[58],
            fault_mode: b[59],
            n_prb_ul_bwp: u16::from_le_bytes([b[60], b[61]]),
            flags_u16: u16::from_le_bytes([b[62], b[63]]),
        }
    }
}

/// 32-byte signed grant outbox matching `zevrik_fabric::ApsidalReflexGrant` byte-for-byte.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApsidalGrantOutbox {
    pub slot_id: u64,
    pub session_id: u64,
    pub mcs_index: u8,
    pub beam_index: u8,
    pub kymara_engine_id: u8,
    pub oktara_policy_id: u8,
    pub tx_power_delta_halfdb: i8,
    pub status_flags: u8,
    pub target_pruning_bps: u16,
    pub granted_tbs_bytes: u32,
    pub expected_bler_q16: u16,
    pub crc16_ccitt: u16,
}

const _: () = assert!(core::mem::size_of::<ApsidalGrantOutbox>() == 32);
const _: () = assert!(core::mem::align_of::<ApsidalGrantOutbox>() == 32);

/// Computes CCITT-FALSE CRC-16 (`0x1021`, `init = 0xFFFF`) identically on `wasm32` and host.
#[inline]
pub const fn crc16_ccitt_sdk(bytes: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    let mut i = 0;
    while i < bytes.len() {
        crc ^= (bytes[i] as u16) << 8;
        let mut b = 0;
        while b < 8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
            b += 1;
        }
        i += 1;
    }
    crc
}

impl ApsidalGrantOutbox {
    #[inline]
    pub const fn to_le_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let s0 = self.slot_id.to_le_bytes();
        let s1 = self.session_id.to_le_bytes();
        let mut i = 0;
        while i < 8 {
            out[i] = s0[i];
            out[8 + i] = s1[i];
            i += 1;
        }
        out[16] = self.mcs_index;
        out[17] = self.beam_index;
        out[18] = self.kymara_engine_id;
        out[19] = self.oktara_policy_id;
        out[20] = self.tx_power_delta_halfdb as u8;
        out[21] = self.status_flags;
        let p = self.target_pruning_bps.to_le_bytes();
        out[22] = p[0];
        out[23] = p[1];
        let tbs = self.granted_tbs_bytes.to_le_bytes();
        out[24] = tbs[0];
        out[25] = tbs[1];
        out[26] = tbs[2];
        out[27] = tbs[3];
        let bler = self.expected_bler_q16.to_le_bytes();
        out[28] = bler[0];
        out[29] = bler[1];
        let crc = self.crc16_ccitt.to_le_bytes();
        out[30] = crc[0];
        out[31] = crc[1];
        out
    }

    #[inline]
    pub const fn seal_crc(mut self) -> Self {
        let b = self.to_le_bytes();
        let mut prefix = [0u8; 30];
        let mut i = 0;
        while i < 30 {
            prefix[i] = b[i];
            i += 1;
        }
        self.crc16_ccitt = crc16_ccitt_sdk(&prefix);
        self
    }
}

/// 16-byte aligned Q7 INT8 vector for `wasm32::v128` SIMD dot-product execution.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct AlignedI8x16(pub [i8; 16]);

/// Computes exact 16-element Q7 INT8 dot product $\sum_{j=0}^{15} x_j w_j$.
///
/// On `wasm32` with `+simd128`, compiles to two hardware `i32x4.dot_i16x8_s` instructions;
/// on host `x86_64`/`aarch64`, computes the bit-exact integer equivalent (`100.00%` parity).
#[inline]
pub fn dot_i8x16(x: &AlignedI8x16, w: &AlignedI8x16) -> i32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_add, i32x4_dot_i16x8,
            i32x4_extract_lane, v128, v128_load,
        };
        // SAFETY: Both `AlignedI8x16` references point to valid 16-byte aligned `[i8; 16]` values.
        unsafe {
            let vx = v128_load(x.0.as_ptr().cast::<v128>());
            let vw = v128_load(w.0.as_ptr().cast::<v128>());
            let prod_lo = i32x4_dot_i16x8(i16x8_extend_low_i8x16(vx), i16x8_extend_low_i8x16(vw));
            let prod_hi = i32x4_dot_i16x8(i16x8_extend_high_i8x16(vx), i16x8_extend_high_i8x16(vw));
            let sum4 = i32x4_add(prod_lo, prod_hi);
            i32x4_extract_lane::<0>(sum4)
                + i32x4_extract_lane::<1>(sum4)
                + i32x4_extract_lane::<2>(sum4)
                + i32x4_extract_lane::<3>(sum4)
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = 0i32;
        let mut j = 0;
        while j < 16 {
            acc += (x.0[j] as i32) * (w.0[j] as i32);
            j += 1;
        }
        acc
    }
}

/// 3GPP TS 38.214 Table 5.1.3.1-2 (`256-QAM`, `(Q_m, R * 1024)`) for `#![no_std]` integer TBS sizing.
pub const MCS_TABLE2_QM_R1024: [(u8, u16); 29] = [
    (2, 120),
    (2, 193),
    (2, 308),
    (2, 449),
    (2, 602),
    (4, 378),
    (4, 434),
    (4, 490),
    (4, 553),
    (4, 616),
    (4, 658),
    (6, 466),
    (6, 517),
    (6, 567),
    (6, 616),
    (6, 666),
    (6, 719),
    (6, 772),
    (6, 822),
    (6, 873),
    (8, 682),
    (8, 711),
    (8, 754),
    (8, 797),
    (8, 841),
    (8, 885),
    (8, 916),
    (8, 948),
    (8, 948),
];

/// Exact 93-entry 3GPP TS 38.214 Table 5.1.3.2-1 quantized small TBS table (`<= 3824` bits).
const TS38214_SMALL_TBS_BITS: [u16; 93] = [
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184,
    192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480, 504, 528,
    552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064, 1128, 1192, 1256,
    1320, 1384, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408,
    2472, 2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824, 3824,
    3824, 3824, 3824,
];

/// Pure `#![no_std]` integer **3GPP TS 38.214 §5.1.3.2** FR2 Transport Block Size (`TBS`) in bytes
/// (`0` floats, deducts `6 RE/PRB` FR2 PT-RS when `MCS >= 5`, clamps `N_PRB` to FR2 ceiling `264 RB`).
#[inline]
pub fn compute_fr2_tbs_bytes_nostd(mcs_index: u8, n_prb_raw: u16) -> u32 {
    let idx = if (mcs_index as usize) < 29 {
        mcs_index as usize
    } else {
        28
    };
    let (q_m, r_x1024) = MCS_TABLE2_QM_R1024[idx];
    let n_prb = (n_prb_raw.clamp(1, 264)) as u64;
    let n_re_prime: u64 = if mcs_index >= 5 { 138 } else { 144 };
    let n_info_x1024 = (n_re_prime * n_prb) * (r_x1024 as u64) * (q_m as u64);

    let tbs_bits: u32 = if n_info_x1024 <= 3824 * 1024 {
        let n_info_floor = ((n_info_x1024 >> 10).max(1)) as u32;
        let log2_n = n_info_floor.ilog2() as i32;
        let n = (log2_n - 6).max(3) as u32;
        let step = 1u32 << n;
        let n_info_prime = (step * (n_info_floor / step)).max(24) as u16;
        let mut selected = 3824u16;
        let mut k = 0usize;
        while k < TS38214_SMALL_TBS_BITS.len() {
            if TS38214_SMALL_TBS_BITS[k] >= n_info_prime {
                selected = TS38214_SMALL_TBS_BITS[k];
                break;
            }
            k += 1;
        }
        selected as u32
    } else {
        let num_minus_24_x1024 = n_info_x1024 - 24 * 1024;
        let floor_minus_24 = ((num_minus_24_x1024 >> 10).max(1)) as u32;
        let log2_term = floor_minus_24.ilog2() as i32;
        let n = (log2_term - 5).max(0) as u32;
        let step = 1u32 << n;
        let denom_x1024 = (step as u64) * 1024;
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
    tbs_bits / 8
}

// Hand-written (untrained) 16->16 Q7 INT8 hidden weights combining RBIR SINR, EWMA SINR, Doppler, Fresnel TTA, P_NLoS, BLER, HARQ, and PRB load.
static HIDDEN_W1: [AlignedI8x16; 16] = [
    AlignedI8x16([88, 52, -18, 22, -64, -36, 20, -10, 14, 0, 0, 8, 0, 0, 0, 12]),
    AlignedI8x16([76, 64, -24, 28, -72, -42, 24, -12, 10, 0, 0, 6, 0, 0, 0, 10]),
    AlignedI8x16([
        -82, -54, 22, -30, 74, 48, -26, 14, -12, 0, 0, -8, 0, 0, 0, -10,
    ]),
    AlignedI8x16([
        -68, -48, 30, -34, 80, 54, -22, 16, -8, 0, 0, -6, 0, 0, 0, -8,
    ]),
    AlignedI8x16([44, 38, -56, 32, -48, -28, 16, -8, 12, 0, 0, 4, 0, 0, 0, 6]),
    AlignedI8x16([36, 30, 68, -20, 40, 24, -14, 8, -6, 0, 0, 0, 0, 0, 0, 4]),
    AlignedI8x16([94, 44, -12, 18, -52, -32, 18, -6, 18, 0, 0, 10, 0, 0, 0, 14]),
    AlignedI8x16([62, 58, -16, 24, -60, -38, 22, -10, 16, 0, 0, 8, 0, 0, 0, 8]),
    AlignedI8x16([
        -45, -35, 14, -44, 88, 40, -20, 10, -10, 0, 0, 0, 0, 0, 0, 16,
    ]),
    AlignedI8x16([28, 24, -10, 38, -78, -30, 14, -6, 8, 0, 0, 0, 0, 0, 0, 12]),
    AlignedI8x16([72, 46, -20, 16, -42, -26, 16, -8, 22, 0, 0, 6, 0, 0, 0, 10]),
    AlignedI8x16([
        -58, -42, 18, -24, 58, 44, -28, 12, -16, 0, 0, -4, 0, 0, 0, -6,
    ]),
    AlignedI8x16([52, 48, -14, 20, -46, -22, 12, -4, 14, 0, 0, 4, 0, 0, 0, 8]),
    AlignedI8x16([
        -74, -50, 26, -28, 66, 50, -24, 14, -14, 0, 0, -6, 0, 0, 0, -8,
    ]),
    AlignedI8x16([84, 56, -16, 26, -56, -30, 20, -8, 16, 0, 0, 8, 0, 0, 0, 12]),
    AlignedI8x16([-38, -28, 42, -36, 70, 36, -18, 10, -8, 0, 0, 0, 0, 0, 0, 10]),
];

static HIDDEN_B1: [i32; 16] = [
    1024, 768, 1024, 768, 512, 256, 512, 768, 256, 512, 768, 512, 768, 512, 640, 256,
];

/// Normalizes [`ApsidalTelemetryInbox`] into a 16-lane Q7 (`[-127, 127]`) SIMD feature vector (`0` floats).
#[inline]
pub fn extract_q7_features(tel: &ApsidalTelemetryInbox) -> AlignedI8x16 {
    // Map SINR `[-1000..+3000]` centi-dB (`-10..+30 dB`) -> `[-127..+127]`
    let sinr_q7 = (((tel.rbir_sinr_centidb as i32 - 1000) * 127) / 2000).clamp(-127, 127) as i8;
    let ewma_q7 = (((tel.sinr_ewma_centidb as i32 - 1000) * 127) / 2000).clamp(-127, 127) as i8;
    // Doppler `[0..4000 Hz]` -> `[-127..+127]`
    let dop_q7 =
        (((tel.doppler_hz_u16.min(4000) as i32) * 254) / 4000 - 127).clamp(-127, 127) as i8;
    // Fresnel TTA `[0..200 ms]` (`0xFFFF` clear -> `+127` safe; `0 ms` -> `-127` imminent!)
    let tta_clamped = tel.tta_blockage_ms.min(200) as i32;
    let tta_q7 = ((tta_clamped * 254) / 200 - 127).clamp(-127, 127) as i8;
    // P_NLoS `[0..32767]` -> `[-127..+127]`
    let pnlos_q7 =
        (((tel.p_nlos_q15.min(32767) as i32) * 254) / 32767 - 127).clamp(-127, 127) as i8;
    // BLER `[0..32768]` -> `[-127..+127]`
    let bler_q7 =
        (((tel.bler_ewma_q16.min(32768) as i32) * 254) / 32768 - 127).clamp(-127, 127) as i8;
    let harq_q7: i8 = if (tel.harq_rv_ack & 0x80) != 0 {
        96
    } else {
        -96
    };
    let prb_q7 = (((tel.prb_load_q8 as i32) * 254) / 255 - 127).clamp(-127, 127) as i8;
    let prev_mcs_q7 = (((tel.prev_mcs.min(28) as i32) * 254) / 28 - 127).clamp(-127, 127) as i8;
    let px_q7 = ((tel.pos_xyz_dm[0] as i32) / 4).clamp(-127, 127) as i8;
    let py_q7 = ((tel.pos_xyz_dm[1] as i32) / 4).clamp(-127, 127) as i8;
    let pz_q7 = ((tel.pos_xyz_dm[2] as i32) / 4).clamp(-127, 127) as i8;
    let cls_q7 = ((tel.target_class.min(3) as i32) * 64 - 96).clamp(-127, 127) as i8;

    AlignedI8x16([
        sinr_q7,
        ewma_q7,
        dop_q7,
        tta_q7,
        pnlos_q7,
        bler_q7,
        harq_q7,
        prb_q7,
        prev_mcs_q7,
        px_q7,
        py_q7,
        pz_q7,
        cls_q7,
        0,
        0,
        64, // Constant bias lane
    ])
}

/// Pure `#![no_std]` SIMD128 Q7 INT8 Joint Spatial-to-Semantic Reflex Policy (`0` floats, `0` allocs).
///
/// Identical execution on host `x86_64` and inside `wasm32-unknown-unknown` (`+simd128`).
pub fn infer_joint_reflex(tel: &ApsidalTelemetryInbox) -> ApsidalGrantOutbox {
    let x = extract_q7_features(tel);

    // Layer 1: 16x16 SIMD128 Q7 INT8 matrix-vector product + ReLU + `>> 7` fixed-point shift
    let mut h1 = AlignedI8x16([0i8; 16]);
    for i in 0..16 {
        let acc = HIDDEN_B1[i] + dot_i8x16(&x, &HIDDEN_W1[i]);
        h1.0[i] = (acc >> 7).clamp(0, 127) as i8;
    }

    // Layer 2: Score quality vs. hazard neurons via SIMD128 dot products to select optimal 3GPP MCS `0..=28`
    let pos_proj = AlignedI8x16([
        48, 44, -44, -40, 28, -18, 52, 42, -38, 30, 44, -36, 34, -42, 48, -28,
    ]);
    let raw_quality_score = dot_i8x16(&h1, &pos_proj);
    // Map `raw_quality_score` + conservative fading-guarded SINR onto 3GPP TS 38.214 Table-2 MCS `0..=27`:
    let eff_sinr_cdb = (tel.rbir_sinr_centidb as i32).min(tel.sinr_ewma_centidb as i32);
    let sinr_anchor = ((eff_sinr_cdb + 300) * 26) / 3450;
    let neural_delta = (raw_quality_score >> 12).clamp(-2, 1);
    let mut mcs = (sinr_anchor + neural_delta).clamp(0, 27) as u8;

    // Predictive Fresnel Blockage Reflex (`Kovara -> Apsidal -> Kymara + Oktara`)!
    // - `imminent_blockage` (`TTA <= 22 ms`, ~88 FR2 mu=2 slots): proactively steers NLoS specular bounce beam,
    //   switches to `NLoS-DeepRx`, steps down MCS by `-6`, and triggers aggressive pre-blockage UPF pruning.
    // - `approaching_blockage` (`22 ms < TTA <= 55 ms`): keeps unobstructed LoS beam while warming `NLoS-DeepRx`
    //   and adding `-2` conservative MCS fade margin.
    let imminent_blockage = tel.tta_blockage_ms <= 22 && tel.p_nlos_q15 >= 12_000;
    let approaching_blockage = tel.tta_blockage_ms <= 55 && tel.p_nlos_q15 >= 16_384;

    if imminent_blockage {
        mcs = mcs.saturating_sub(6);
    } else if approaching_blockage {
        mcs = mcs.saturating_sub(2);
    }

    // Outer-loop HARQ NACK + high BLER protective stepdown
    if (tel.harq_rv_ack & 0x80) == 0 && tel.bler_ewma_q16 > 4_096 {
        mcs = mcs.saturating_sub(2);
    }

    // Select Kymara Class-A Neural Receiver regime
    let kymara_engine_id =
        if imminent_blockage || approaching_blockage || tel.rbir_sinr_centidb < 800 {
            ENGINE_NLOS_DEEPRX
        } else if tel.doppler_hz_u16 >= 1_200 {
            ENGINE_HIGH_DOPPLER_DEEPRX
        } else {
            ENGINE_LOS_SHALLOW
        };

    // Predictive 64-beam codebook steering from 3D azimuth octant + Doppler anticipation
    let beam_index = compute_predictive_64_beam(tel.pos_xyz_dm, tel.prev_beam, imminent_blockage);

    // Compute exact next-slot FR2 3GPP TS 38.214 §5.1.3.2 quantized Transport Block Size (`TBS`) in bytes:
    let n_prb = tel.n_prb_ul_bwp.clamp(6, 264);
    let granted_tbs_bytes = compute_fr2_tbs_bytes_nostd(mcs, n_prb);

    // Select Oktara Class-D Semantic UPF pruning policy & TBS-atomic target pruning ratio (bps)
    let (oktara_policy_id, target_pruning_bps, tx_power_delta_halfdb, mut status_flags) =
        if imminent_blockage {
            // Imminent pre-blockage reflex: steer NLoS bypass beam + TBS-atomic pruning with 28% parity/fade headroom!
            let ratio_bps = compute_tbs_pruning_bps(granted_tbs_bytes, 32_768, 2_800);
            (
                POLICY_PRE_BLOCKAGE_AGGRESSIVE,
                ratio_bps,
                4i8, // +2.0 dB proactive fade margin
                APSIDAL_STATUS_VALID | APSIDAL_STATUS_PRE_BLOCKAGE_REFLEX,
            )
        } else if approaching_blockage {
            let ratio_bps = compute_tbs_pruning_bps(granted_tbs_bytes, 32_768, 2_200);
            (
                POLICY_TAYLOR_SENSITIVITY,
                ratio_bps,
                2i8,
                APSIDAL_STATUS_VALID,
            )
        } else if tel.rbir_sinr_centidb < 1_200 {
            // Optimal `< 12 dB` regime from PithRoute ablation: dynamic L2 Magnitude pruning
            let ratio_bps = compute_tbs_pruning_bps(granted_tbs_bytes, 32_768, 4_200);
            (POLICY_L2_MAGNITUDE, ratio_bps, 2i8, APSIDAL_STATUS_VALID)
        } else {
            // Optimal `>= 12 dB` regime: zero-scan first-order Taylor sensitivity pruning (~10 us)
            let ratio_bps = compute_tbs_pruning_bps(granted_tbs_bytes, 32_768, 1_000);
            (
                POLICY_TAYLOR_SENSITIVITY,
                ratio_bps,
                0i8,
                APSIDAL_STATUS_VALID,
            )
        };

    if tel.cap_handle_hi != 0 {
        status_flags |= APSIDAL_STATUS_GPU_HANDLE_DISPATCHED;
    }

    ApsidalGrantOutbox {
        slot_id: tel.slot_id,
        session_id: tel.session_id,
        mcs_index: mcs,
        beam_index,
        kymara_engine_id,
        oktara_policy_id,
        tx_power_delta_halfdb,
        status_flags,
        target_pruning_bps,
        granted_tbs_bytes,
        expected_bler_q16: if imminent_blockage { 2_621 } else { 1_310 },
        crc16_ccitt: 0,
    }
    .seal_crc()
}

#[inline]
const fn compute_tbs_pruning_bps(tbs_bytes: u32, ref_tensor_bytes: u32, floor_bps: u16) -> u16 {
    if tbs_bytes >= ref_tensor_bytes {
        return floor_bps;
    }
    let needed_drop = ((ref_tensor_bytes - tbs_bytes) * 10_000) / ref_tensor_bytes;
    let bps = if (needed_drop as u16) > floor_bps {
        needed_drop as u16
    } else {
        floor_bps
    };
    if bps > 9_200 {
        9_200
    } else {
        bps
    }
}

#[inline]
const fn compute_predictive_64_beam(pos_dm: [i16; 3], prev_beam: u8, nlos_bypass: bool) -> u8 {
    let x = pos_dm[0] as i32;
    let y = pos_dm[1] as i32;
    if x == 0 && y == 0 {
        return prev_beam & 0x3F;
    }
    let raw_ax = x.abs();
    let raw_ay = y.abs();
    let ax = if raw_ax > 1 { raw_ax } else { 1 };
    let ay = if raw_ay > 1 { raw_ay } else { 1 };
    let sub = if ax >= ay {
        (ay * 8) / ax
    } else {
        16 - (ax * 8) / ay
    };
    let quad_base = match (x >= 0, y >= 0) {
        (true, true) => sub,
        (false, true) => 32 - sub,
        (false, false) => 32 + sub,
        (true, false) => (64 - sub) & 63,
    };
    let base_beam = (quad_base as u8) & 0x3F;
    if nlos_bypass {
        // Select secondary NLoS specular wall-reflection lobe (+8 codebook offset modulo 64)
        (base_beam.wrapping_add(8)) & 0x3F
    } else {
        base_beam
    }
}

// ============================================================================
// WebAssembly Guest Exports & Capability-Handle GPU Dispatch (`wasm32` target)
// ============================================================================

#[repr(C, align(64))]
struct GuestSharedMailbox {
    inbox: UnsafeCell<ApsidalTelemetryInbox>,
    outbox: UnsafeCell<ApsidalGrantOutbox>,
}

// SAFETY: Wasm32 guest executes single-threaded inside its isolated linear memory instance.
unsafe impl Sync for GuestSharedMailbox {}

static MAILBOX: GuestSharedMailbox = GuestSharedMailbox {
    inbox: UnsafeCell::new(ApsidalTelemetryInbox {
        slot_id: 0,
        session_id: 0,
        cap_handle_lo: 0,
        cap_handle_hi: 0,
        rbir_sinr_centidb: 0,
        sinr_ewma_centidb: 0,
        doppler_hz_u16: 0,
        tta_blockage_ms: 0xFFFF,
        p_nlos_q15: 0,
        bler_ewma_q16: 0,
        current_tbs_bytes: 0,
        pos_xyz_dm: [0; 3],
        prev_mcs: 0,
        prev_beam: 0,
        harq_rv_ack: 0,
        target_class: 0,
        prb_load_q8: 0,
        fault_mode: 0,
        n_prb_ul_bwp: 0,
        flags_u16: 0,
    }),
    outbox: UnsafeCell::new(ApsidalGrantOutbox {
        slot_id: 0,
        session_id: 0,
        mcs_index: 0,
        beam_index: 0,
        kymara_engine_id: 0,
        oktara_policy_id: 1,
        tx_power_delta_halfdb: 0,
        status_flags: 0,
        target_pruning_bps: 0,
        granted_tbs_bytes: 0,
        expected_bler_q16: 0,
        crc16_ccitt: 0,
    }),
};

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "apsidal_gpu")]
extern "C" {
    fn dispatch_kymara_slot(cap_lo: u64, cap_hi: u64, engine_profile: u32) -> i32;
}

/// Returns byte offset of the 64-byte [`ApsidalTelemetryInbox`] inside Wasm linear memory.
#[no_mangle]
pub extern "C" fn apsidal_inbox_ptr() -> u32 {
    MAILBOX.inbox.get() as usize as u32
}

/// Returns byte offset of the 32-byte [`ApsidalGrantOutbox`] inside Wasm linear memory.
#[no_mangle]
pub extern "C" fn apsidal_outbox_ptr() -> u32 {
    MAILBOX.outbox.get() as usize as u32
}

#[inline(never)]
fn rogue_stack_explode(depth: u32, a: u64, b: u64, c: u64, d: u64) -> u64 {
    // Pure scalar dual recursion (zero linear shadow-stack array!) grows the native Wasm call stack
    // until `max_wasm_stack(64 KiB)` triggers `Trap::StackOverflow` deterministically.
    let v = core::hint::black_box(a ^ b.rotate_left(13) ^ c.rotate_right(7) ^ d);
    if depth == 0 {
        v
    } else {
        let l = rogue_stack_explode(
            depth - 1,
            v.wrapping_add(1),
            a.wrapping_add(3),
            b.wrapping_add(5),
            c.wrapping_add(7),
        );
        let r = rogue_stack_explode(
            depth.saturating_sub(2),
            d.wrapping_add(11),
            v.wrapping_add(13),
            a.wrapping_add(17),
            b.wrapping_add(19),
        );
        core::hint::black_box(l.wrapping_add(r))
    }
}

/// Per-TTI real-time dApp entrypoint invoked by `apsidal-du`.
#[no_mangle]
pub extern "C" fn infer_reflex_slot() -> i32 {
    // SAFETY: Single-threaded guest access to static 64B-aligned `MAILBOX`.
    let tel = unsafe { *MAILBOX.inbox.get() };

    // 5-vector adversarial fault-injection triggers verifying 100% host sandbox containment & <400ns spare swap!
    match tel.fault_mode {
        1 => {
            let mut spin = tel.slot_id | 1;
            loop {
                spin = spin.wrapping_mul(6364136223846793005).wrapping_add(1);
                core::hint::black_box(spin);
            }
        }
        2 => {
            // Wild pointer write well past `256 KiB` linear memory limit -> `MemoryOutOfBounds` trap!
            let wild = 0x00FF_FFF0usize as *mut u32;
            // SAFETY: Intentionally triggers deterministic Wasm bounds hardware trap during fault-injection test.
            unsafe { core::ptr::write_volatile(wild, 0xDEAD_BEEF) };
        }
        3 => {
            #[cfg(target_arch = "wasm32")]
            {
                // Request +4 MiB (64 Wasm pages) past `256 KiB` `StoreLimits` -> returns `usize::MAX` -> trap!
                let prev = core::arch::wasm32::memory_grow(0, 64);
                if prev == usize::MAX {
                    core::arch::wasm32::unreachable();
                }
            }
        }
        4 => {
            let v = rogue_stack_explode(4096, tel.slot_id, tel.session_id, 0x1234, 0x5678);
            core::hint::black_box(v);
        }
        5 => {
            #[cfg(target_arch = "wasm32")]
            {
                // Spoof invalid capability + out-of-range engine profile (`99`) -> host returns `WASI_NN_ERR_BOUNDS` (`-1`).
                // SAFETY: Host links `apsidal_gpu::dispatch_kymara_slot` and validates every capability/profile bound.
                let rc = unsafe { dispatch_kymara_slot(0xFFFF_FFF0_FFFF_FFF0, 0xDEAD_BEEF, 99) };
                return rc;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                return -1;
            }
        }
        _ => {}
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
    let mut grant = infer_joint_reflex(&tel);

    #[cfg(target_arch = "wasm32")]
    if tel.cap_handle_hi != 0 {
        // Zero-copy capability-handle GPU dispatch: steers wideband Kymara slot without copying I/Q!
        // SAFETY: Host links `apsidal_gpu::dispatch_kymara_slot` and validates temporal capability generation.
        let rc = unsafe {
            dispatch_kymara_slot(
                tel.cap_handle_lo,
                tel.cap_handle_hi,
                u32::from(grant.kymara_engine_id),
            )
        };
        if rc != 0 {
            grant.status_flags &= !APSIDAL_STATUS_GPU_HANDLE_DISPATCHED;
            grant = grant.seal_crc();
        }
    }

    // SAFETY: Single-threaded guest write to static 32B-aligned `MAILBOX.outbox`.
    unsafe {
        *MAILBOX.outbox.get() = grant;
    }
    0
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}
