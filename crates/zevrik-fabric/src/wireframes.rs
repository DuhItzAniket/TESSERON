//! Canonical cross-engine `#[repr(C)]` actuation grants and MTU-safe QUIC RFC 9221 wireframes.
//!
//! Includes:
//! - [`ApsidalReflexGrant`] (`32 Bytes`, `#[repr(C, align(32))]`): Atomic joint actuation output
//!   emitted by `Apsidal` Wasm DU dApps to simultaneously command `Kymara` (L1 Neural RX profile &
//!   MCS), L2 Beamformer (64-beam codebook), and `Oktara` (Semantic UPF TBS byte budget & policy),
//!   protected by CCITT CRC-16.
//! - [`OktaraTileHeader`] (`24 Bytes`, Big-Endian network wire header) + Rate-1/3 Triple-Modular-
//!   Redundancy (TMR) majority-vote & CRC-16 protected tile bitmask codec: Solves the `1,400 B`
//!   QUIC RFC 9221 PMTU ceiling for `32–64 KiB` tensors while eliminating wireless bit-flip
//!   `POPCNT` desynchronization on channel bitmasks.

#![forbid(unsafe_code)]

use crate::seqlock::{ZevrikLinkState, LINK_FLAG_SAFE_FALLBACK};

/// `Apsidal` grant status flags.
pub const GRANT_STATUS_VALID: u8 = 0x01;
pub const GRANT_STATUS_SAFE_FALLBACK: u8 = 0x02;
pub const GRANT_STATUS_PRE_BLOCKAGE_REFLEX: u8 = 0x04;

/// `Kymara` neural receiver profile selectors inside [`ApsidalReflexGrant::kymara_engine_id`].
pub const KYMARA_ENGINE_LOS_SHALLOW: u8 = 0;
pub const KYMARA_ENGINE_NLOS_DEEPRX: u8 = 1;
pub const KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX: u8 = 2;

/// `Oktara` semantic pruning policy selectors inside [`ApsidalReflexGrant::oktara_policy_id`].
pub const OKTARA_POLICY_L2_MAGNITUDE: u8 = 1;
pub const OKTARA_POLICY_TAYLOR_SENSITIVITY: u8 = 2;
pub const OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE: u8 = 3;

/// Computes CCITT-FALSE CRC-16 (`poly = 0x1021`, `init = 0xFFFF`) with zero allocations.
#[inline]
pub const fn crc16_ccitt(bytes: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    let mut i = 0;
    while i < bytes.len() {
        crc ^= (bytes[i] as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        i += 1;
    }
    crc
}

/// 32-byte joint PHY + Beam + Semantic-UPF actuation grant emitted by `Apsidal` Wasm dApps.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApsidalReflexGrant {
    /// Echoed TTI slot index (`0..8`).
    pub slot_id: u64,
    /// Target UE / 6G Semantic PDU session ID (`8..16`).
    pub session_id: u64,
    /// Selected 3GPP TS 38.214 256-QAM MCS index `0..=28` (`16`).
    pub mcs_index: u8,
    /// Selected 64-element mmWave/FR3 beam index `0..=63` (`17`).
    pub beam_index: u8,
    /// Selected `Kymara` TensorRT neural receiver profile (`KYMARA_ENGINE_*`, `18`).
    pub kymara_engine_id: u8,
    /// Selected `Oktara` semantic pruning regime (`OKTARA_POLICY_*`, `19`).
    pub oktara_policy_id: u8,
    /// Closed-loop Tx power delta in `0.5 dB` steps (`-12..=+12` -> `-6..=+6 dB`, `20`).
    pub tx_power_delta_halfdb: i8,
    /// Bitflags (`GRANT_STATUS_*`, `21`).
    pub status_flags: u8,
    /// Recommended semantic pruning ratio in basis points (`0..=10000`, `22..24`).
    pub target_pruning_bps: u16,
    /// Exact next-slot 3GPP Transport Block Size capacity in bytes (`24..28`).
    pub granted_tbs_bytes: u32,
    /// Predicted post-adaptation slot BLER in Q16 fixed-point (`28..30`).
    pub expected_bler_q16: u16,
    /// CCITT-FALSE CRC-16 over bytes `0..30` (`30..32`).
    pub crc16_ccitt: u16,
}

const _: () = assert!(core::mem::size_of::<ApsidalReflexGrant>() == 32);
const _: () = assert!(core::mem::align_of::<ApsidalReflexGrant>() == 32);

impl ApsidalReflexGrant {
    /// Serializes bytes `0..32` in canonical little-endian ABI layout (matching `wasm32` memory).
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

    /// Deserializes a 32-byte little-endian mailbox buffer into [`ApsidalReflexGrant`].
    #[inline]
    pub const fn from_le_bytes(b: &[u8; 32]) -> Self {
        let slot_id = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let session_id = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        let target_pruning_bps = u16::from_le_bytes([b[22], b[23]]);
        let granted_tbs_bytes = u32::from_le_bytes([b[24], b[25], b[26], b[27]]);
        let expected_bler_q16 = u16::from_le_bytes([b[28], b[29]]);
        let crc16 = u16::from_le_bytes([b[30], b[31]]);
        Self {
            slot_id,
            session_id,
            mcs_index: b[16],
            beam_index: b[17],
            kymara_engine_id: b[18],
            oktara_policy_id: b[19],
            tx_power_delta_halfdb: b[20] as i8,
            status_flags: b[21],
            target_pruning_bps,
            granted_tbs_bytes,
            expected_bler_q16,
            crc16_ccitt: crc16,
        }
    }

    /// Computes and stamps [`Self::crc16_ccitt`] over the leading 30 bytes (`self` returned).
    #[inline]
    pub const fn seal_crc(mut self) -> Self {
        let bytes = self.to_le_bytes();
        let mut prefix = [0u8; 30];
        let mut i = 0;
        while i < 30 {
            prefix[i] = bytes[i];
            i += 1;
        }
        self.crc16_ccitt = crc16_ccitt(&prefix);
        self
    }

    /// Verifies CRC-16 integrity and basic 3GPP field bounds (`mcs <= 28`, `beam <= 63`).
    #[inline]
    pub const fn is_valid(&self) -> bool {
        if self.mcs_index > 28 || self.beam_index > 63 || self.target_pruning_bps > 10_000 {
            return false;
        }
        let bytes = self.to_le_bytes();
        let mut prefix = [0u8; 30];
        let mut i = 0;
        while i < 30 {
            prefix[i] = bytes[i];
            i += 1;
        }
        crc16_ccitt(&prefix) == self.crc16_ccitt
    }

    /// Deterministic conservative fallback grant emitted immediately if a third-party Wasm dApp traps.
    #[inline]
    pub const fn safe_fallback(state: &ZevrikLinkState) -> Self {
        // Conservative SINR-to-MCS stepdown with -4 dB safety margin; switch to robust NLoS DeepRx
        // and aggressive L2 pruning whenever blockage is imminent or fallback is triggered.
        let sinr_db_int = state.rbir_sinr_centidb / 100;
        let conservative_mcs = if sinr_db_int <= 0 {
            0
        } else if sinr_db_int >= 24 {
            20
        } else {
            ((sinr_db_int * 20) / 24) as u8
        };

        let imminent =
            state.is_imminent_blockage(15, 16_384) || (state.flags & LINK_FLAG_SAFE_FALLBACK) != 0;

        let (engine, policy, prune_bps) = if imminent || sinr_db_int < 12 {
            (
                KYMARA_ENGINE_NLOS_DEEPRX,
                OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE,
                7_500,
            )
        } else {
            (
                KYMARA_ENGINE_LOS_SHALLOW,
                OKTARA_POLICY_TAYLOR_SENSITIVITY,
                2_500,
            )
        };

        let fallback_tbs = if state.next_tbs_bytes >= 512 {
            state.next_tbs_bytes
        } else {
            2_048
        };

        Self {
            slot_id: state.slot_id,
            session_id: state.session_id,
            mcs_index: conservative_mcs,
            beam_index: state.active_beam & 0x3F,
            kymara_engine_id: engine,
            oktara_policy_id: policy,
            tx_power_delta_halfdb: 2, // +1.0 dB protective boost
            status_flags: GRANT_STATUS_VALID | GRANT_STATUS_SAFE_FALLBACK,
            target_pruning_bps: prune_bps,
            granted_tbs_bytes: fallback_tbs,
            expected_bler_q16: 3_277, // ~5.0% target
            crc16_ccitt: 0,
        }
        .seal_crc()
    }
}

/// Wire errors returned when parsing [`OktaraTileHeader`] or TMR-FEC protected tile masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    BufferTooShort,
    BadMagic,
    UnsupportedVersion,
    InvalidTileGeometry,
    MaskCrcMismatchAfterFec,
}

/// Default QUIC RFC 9221 safe datagram payload ceiling (`<= 1,350 B` fits inside `1,400–1,500 B` 5G N3 PMTU).
pub const OKTARA_DEFAULT_QUIC_TILE_MTU: usize = 1_350;
pub const OKTARA_TILE_MAGIC: [u8; 2] = *b"OK";
pub const OKTARA_TILE_VERSION: u8 = 1;

/// 24-byte network-endian (Big-Endian) MTU-safe sub-tensor tile header for `Oktara` QUIC RFC 9221 datagrams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OktaraTileHeader {
    /// Protocol version (`bits 0..4`, must be `1`) and flags (`bits 4..8`).
    pub flags: u8,
    /// Element wire dtype (`0=F32, 1=F16, 2=BF16, 3=I8`).
    pub dtype: u8,
    /// 6G Semantic PDU session ID (`u64` BE).
    pub session_id: u64,
    /// Monotonic tensor frame sequence number (`u32` BE).
    pub frame_seq: u32,
    /// Downstream split-AI task / model ID (`u16` BE, indexes Taylor sensitivity registry).
    pub task_id: u16,
    /// Zero-based tile index `0..num_tiles` (`u8`).
    pub tile_idx: u8,
    /// Total tiles $K$ comprising this tensor frame (`u8`, `>= 1`).
    pub num_tiles: u8,
    /// Starting channel index $c_{\text{start}}$ covered by this tile (`u16` BE).
    pub chan_start: u16,
    /// Number of logical channels covered by this tile's bitmask (`u16` BE, `>= 1`).
    pub chan_count: u16,
}

impl OktaraTileHeader {
    pub const ENCODED_LEN: usize = 24;

    /// Required raw (unprotected) bitmask length in bytes: `ceil(chan_count / 8)`.
    #[inline]
    pub const fn raw_mask_len(&self) -> usize {
        (self.chan_count as usize).div_ceil(8)
    }

    /// Required TMR-FEC + BatchNorm-mean + CRC-16 protected mask trailer length: `3 * raw_mask_len + 4`.
    #[inline]
    pub const fn protected_mask_wire_len(&self) -> usize {
        3 * self.raw_mask_len() + 4
    }

    /// Encodes this header into 24 big-endian wire bytes (`0` allocations).
    #[inline]
    pub const fn encode(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0] = OKTARA_TILE_MAGIC[0];
        out[1] = OKTARA_TILE_MAGIC[1];
        out[2] = (OKTARA_TILE_VERSION & 0x0F) | ((self.flags & 0x0F) << 4);
        out[3] = self.dtype;
        let sid = self.session_id.to_be_bytes();
        let mut i = 0;
        while i < 8 {
            out[4 + i] = sid[i];
            i += 1;
        }
        let seq = self.frame_seq.to_be_bytes();
        out[12] = seq[0];
        out[13] = seq[1];
        out[14] = seq[2];
        out[15] = seq[3];
        let tid = self.task_id.to_be_bytes();
        out[16] = tid[0];
        out[17] = tid[1];
        out[18] = self.tile_idx;
        out[19] = self.num_tiles;
        let cs = self.chan_start.to_be_bytes();
        out[20] = cs[0];
        out[21] = cs[1];
        let cc = self.chan_count.to_be_bytes();
        out[22] = cc[0];
        out[23] = cc[1];
        out
    }

    /// Decodes and validates a 24-byte big-endian [`OktaraTileHeader`] (`0` allocations).
    #[inline]
    pub fn decode(buf: &[u8]) -> Result<Self, WireError> {
        if buf.len() < Self::ENCODED_LEN {
            return Err(WireError::BufferTooShort);
        }
        if buf[0] != OKTARA_TILE_MAGIC[0] || buf[1] != OKTARA_TILE_MAGIC[1] {
            return Err(WireError::BadMagic);
        }
        let ver = buf[2] & 0x0F;
        if ver != OKTARA_TILE_VERSION {
            return Err(WireError::UnsupportedVersion);
        }
        let flags = (buf[2] >> 4) & 0x0F;
        let dtype = buf[3];
        let session_id = u64::from_be_bytes([
            buf[4], buf[5], buf[6], buf[7], buf[8], buf[9], buf[10], buf[11],
        ]);
        let frame_seq = u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let task_id = u16::from_be_bytes([buf[16], buf[17]]);
        let tile_idx = buf[18];
        let num_tiles = buf[19];
        let chan_start = u16::from_be_bytes([buf[20], buf[21]]);
        let chan_count = u16::from_be_bytes([buf[22], buf[23]]);

        if num_tiles == 0 || tile_idx >= num_tiles || chan_count == 0 {
            return Err(WireError::InvalidTileGeometry);
        }

        Ok(Self {
            flags,
            dtype,
            session_id,
            frame_seq,
            task_id,
            tile_idx,
            num_tiles,
            chan_start,
            chan_count,
        })
    }
}

/// Encodes a tile's channel bitmask + FP16 BatchNorm `mean_shift` (`u16` bits) with Rate-1/3
/// bitwise Triple-Modular-Redundancy (TMR) and CCITT CRC-16 (`0` allocations).
///
/// Wire layout (`3 * raw_mask.len() + 4` bytes):
/// - `[0 .. M]`: Copy 0 of `raw_mask`
/// - `[M .. 2M]`: Copy 1 of `raw_mask`
/// - `[2M .. 3M]`: Copy 2 of `raw_mask`
/// - `[3M .. 3M+2]`: `bn_mean_fp16_bits` (Big-Endian)
/// - `[3M+2 .. 3M+4]`: CCITT CRC-16 over `[raw_mask || bn_mean_fp16_bits]` (Big-Endian)
pub fn encode_protected_tile_mask(
    raw_mask: &[u8],
    bn_mean_fp16_bits: u16,
    out: &mut [u8],
) -> Result<usize, WireError> {
    let m = raw_mask.len();
    let needed = 3 * m + 4;
    if out.len() < needed {
        return Err(WireError::BufferTooShort);
    }

    out[0..m].copy_from_slice(raw_mask);
    out[m..2 * m].copy_from_slice(raw_mask);
    out[2 * m..3 * m].copy_from_slice(raw_mask);

    let bn_bytes = bn_mean_fp16_bits.to_be_bytes();
    out[3 * m] = bn_bytes[0];
    out[3 * m + 1] = bn_bytes[1];

    // Incremental CRC-16 over canonical `(raw_mask || bn_bytes)` so post-FEC majority output is verified!
    let crc = crc16_mask_and_bn(raw_mask, bn_bytes);
    let crc_bytes = crc.to_be_bytes();
    out[3 * m + 2] = crc_bytes[0];
    out[3 * m + 3] = crc_bytes[1];
    Ok(needed)
}

/// Decodes a TMR-FEC protected tile bitmask via bitwise majority vote `(a & b) | (b & c) | (a & c)`
/// and verifies CRC-16 integrity (`0` allocations).
///
/// Returns `(bn_mean_fp16_bits, corrected_bit_flips)`.
pub fn decode_protected_tile_mask(
    wire: &[u8],
    raw_mask_len: usize,
    mask_out: &mut [u8],
) -> Result<(u16, u32), WireError> {
    let m = raw_mask_len;
    let needed = 3 * m + 4;
    if wire.len() < needed || mask_out.len() < m {
        return Err(WireError::BufferTooShort);
    }

    let mut corrected_bits: u32 = 0;
    for i in 0..m {
        let a = wire[i];
        let b = wire[m + i];
        let c = wire[2 * m + i];
        let maj = (a & b) | (b & c) | (a & c);
        corrected_bits += (a ^ maj).count_ones() + (b ^ maj).count_ones() + (c ^ maj).count_ones();
        mask_out[i] = maj;
    }

    let bn_bytes = [wire[3 * m], wire[3 * m + 1]];
    let expected_crc = u16::from_be_bytes([wire[3 * m + 2], wire[3 * m + 3]]);
    let actual_crc = crc16_mask_and_bn(&mask_out[..m], bn_bytes);
    if actual_crc != expected_crc {
        return Err(WireError::MaskCrcMismatchAfterFec);
    }

    Ok((u16::from_be_bytes(bn_bytes), corrected_bits))
}

#[inline]
const fn crc16_mask_and_bn(mask: &[u8], bn_be: [u8; 2]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    let mut i = 0;
    while i < mask.len() {
        crc ^= (mask[i] as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
            bit += 1;
        }
        i += 1;
    }
    let mut j = 0;
    while j < 2 {
        crc ^= (bn_be[j] as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
            bit += 1;
        }
        j += 1;
    }
    crc
}
