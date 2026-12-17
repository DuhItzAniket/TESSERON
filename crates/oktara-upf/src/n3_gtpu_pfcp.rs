//! Zero-allocation **3GPP TS 29.281 GTP-U + TS 38.415 QFI** N3 encapsulation/decapsulation and
//! **3GPP TS 29.244 PFCP (`PDR -> FAR -> QER`)** forwarding table (`100%` `#![forbid(unsafe_code)]`).
//!
//! Harmonizes `PithRoute v2.0.1`'s N3 operator-core interface cleanly with `Oktara`'s N6 mTLS 1.3
//! QUIC RFC 9221 backhaul interface:
//! - **N3 (gNB-DU -> `Oktara` UPF)**: GTP-U (TEID) + PDU Session Container extension (6-bit QFI),
//!   matched against lock-free `PDR -> FAR -> QER` rules with zero heap allocations.
//! - **N6 (`Oktara` UPF -> Edge Inference Server)**: mTLS 1.3 QUIC RFC 9221 unreliable datagrams.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU64, Ordering};

/// Standard 3GPP TS 29.281 GTP-U message type for G-PDU (`T-PDU` user payload).
pub const GTPU_MSG_TYPE_GPDU: u8 = 0xFF;
/// 3GPP TS 29.281 Next Extension Header type for PDU Session Container (`TS 38.415`).
pub const GTPU_EXT_PDU_SESSION_CONTAINER: u8 = 0x85;
/// Canonical encoded byte length of a GTP-U + Sequence/N-PDU + 4-byte PDU Session Container (`QFI`) header.
pub const GTPU_QFI_HEADER_LEN: usize = 16;

/// Zero-copy parsed view of a 3GPP TS 29.281 GTP-U + TS 38.415 QFI N3 packet (`0` allocs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GtpuHeaderView<'a> {
    /// 32-bit Tunnel Endpoint Identifier (`TEID`).
    pub teid: u32,
    /// 6-bit 5G/6G QoS Flow Identifier (`QFI`, `0..=63`) from the PDU Session Container extension (`0` if absent).
    pub qfi: u8,
    /// Uplink (`1`) vs. Downlink (`0`) PDU type flag inside the PDU Session Container.
    pub pdu_type_ul: bool,
    /// Zero-copy slice referencing the encapsulated semantic T-PDU payload.
    pub payload: &'a [u8],
}

/// Encodes a 16-byte 3GPP TS 29.281 GTP-U + TS 38.415 PDU Session Container (`QFI`) header and
/// copies `payload` into `out_buf` (`0` heap allocations). Returns total encoded packet length.
#[inline]
pub fn encode_gtpu_qfi_pdu(
    teid: u32,
    qfi: u8,
    pdu_type_ul: bool,
    payload: &[u8],
    out_buf: &mut [u8],
) -> Option<usize> {
    let total_len = GTPU_QFI_HEADER_LEN.checked_add(payload.len())?;
    if total_len > out_buf.len() {
        return None;
    }
    // Length field in GTP-U header = payload + 4B optional header + 4B PDU Session Container extension.
    let gtpu_len = payload.len().checked_add(8)?;
    if gtpu_len > usize::from(u16::MAX) {
        return None;
    }

    // Flags: Version=1 (0x20) | PT=1 (0x10) | E=1 Extension Header present (0x04) = 0x34.
    out_buf[0] = 0x34;
    out_buf[1] = GTPU_MSG_TYPE_GPDU;
    let len_be = (gtpu_len as u16).to_be_bytes();
    out_buf[2] = len_be[0];
    out_buf[3] = len_be[1];
    let teid_be = teid.to_be_bytes();
    out_buf[4..8].copy_from_slice(&teid_be);
    // Optional header: Sequence Number (0), N-PDU (0), Next Ext Header = 0x85 (PDU Session Container).
    out_buf[8] = 0;
    out_buf[9] = 0;
    out_buf[10] = 0;
    out_buf[11] = GTPU_EXT_PDU_SESSION_CONTAINER;
    // PDU Session Container (length = 1 * 4 bytes = 4 bytes):
    out_buf[12] = 0x01;
    out_buf[13] = if pdu_type_ul { 0x10 } else { 0x00 }; // UL PDU Session Information (PDU Type = 1)
    out_buf[14] = qfi & 0x3F;
    out_buf[15] = 0x00; // Next Extension Header = No more extension headers

    out_buf[GTPU_QFI_HEADER_LEN..total_len].copy_from_slice(payload);
    Some(total_len)
}

/// Zero-copy, panic-free 3GPP TS 29.281 GTP-U + TS 38.415 QFI parser (`0` allocs).
#[inline]
pub fn parse_gtpu_qfi_pdu(packet: &[u8]) -> Option<GtpuHeaderView<'_>> {
    if packet.len() < 8 {
        return None;
    }
    let flags = packet[0];
    let version = (flags >> 5) & 0x07;
    let pt = (flags >> 4) & 0x01;
    if version != 1 || pt != 1 || packet[1] != GTPU_MSG_TYPE_GPDU {
        return None;
    }
    let msg_len = usize::from(u16::from_be_bytes([packet[2], packet[3]]));
    let end = 8usize.checked_add(msg_len)?;
    if end > packet.len() {
        return None;
    }
    let teid = u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]);

    let has_ext = (flags & 0x04) != 0;
    let has_seq = (flags & 0x02) != 0;
    let has_npdu = (flags & 0x01) != 0;

    let mut offset = 8usize;
    let mut qfi = 0u8;
    let mut pdu_type_ul = true;

    if has_ext || has_seq || has_npdu {
        if offset + 4 > end {
            return None;
        }
        let mut next_ext = packet[offset + 3];
        offset += 4;
        while has_ext && next_ext != 0 {
            if offset >= end {
                return None;
            }
            let ext_units = usize::from(packet[offset]);
            if ext_units == 0 {
                return None;
            }
            let ext_bytes = ext_units * 4;
            if offset.checked_add(ext_bytes)? > end {
                return None;
            }
            if next_ext == GTPU_EXT_PDU_SESSION_CONTAINER && ext_bytes >= 4 {
                pdu_type_ul = ((packet[offset + 1] >> 4) & 0x0F) == 1;
                qfi = packet[offset + 2] & 0x3F;
            }
            next_ext = packet[offset + ext_bytes - 1];
            offset += ext_bytes;
        }
    }

    Some(GtpuHeaderView {
        teid,
        qfi,
        pdu_type_ul,
        payload: &packet[offset..end],
    })
}

/// 3GPP TS 29.244 Packet Detection Rule (`PDR`) matching N3 `(teid, qfi)` -> `(far_id, qer_id, session_id)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PfcpPdrRule {
    pub active: bool,
    pub teid: u32,
    pub qfi: u8,
    pub far_id: u16,
    pub qer_id: u16,
    pub session_id: u64,
    pub task_id: u16,
}

/// 3GPP TS 29.244 Forwarding Action Rule (`FAR`) specifying N6 egress mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PfcpForwardAction {
    /// Forward over N6 mTLS 1.3 QUIC RFC 9221 unreliable datagrams with 0-RTT XOR erasure parity.
    ForwardN6Quic9221 { peer_slot: u16 },
    /// Bypass directly to co-located edge GPU inference ring over `Zevrik` shared memory.
    ForwardLocalZevrikShm { ring_id: u16 },
    /// Drop unmatched or revoked bearer traffic immediately.
    Drop,
}

/// 3GPP TS 29.244 QoS Enforcement Rule (`QER`) enforcing bit-rate & INT8/FP16 semantic policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PfcpQerProfile {
    pub qer_id: u16,
    /// Maximum Bit Rate ceiling in kbps (`0` = unlimited).
    pub mbr_kbps: u32,
    /// Prefer symmetric per-channel INT8 wire quantization (`true`) vs. FP16 (`false`).
    pub prefer_int8_wire: bool,
    /// Allow N3 UDP-Lite / RLC-UM fault-tolerant bitmask recovery (`true`) vs. strict AEAD drop (`false`).
    pub n3_tolerant_bitmask: bool,
}

/// Resolved `PDR -> FAR -> QER` forwarding decision emitted by [`PfcpForwardingTable::match_n3`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PfcpMatchDecision {
    pub session_id: u64,
    pub task_id: u16,
    pub action: PfcpForwardAction,
    pub qer: PfcpQerProfile,
}

/// Fixed-capacity zero-allocation **3GPP TS 29.244 PFCP (`PDR -> FAR -> QER`)** table (`64` active bearers).
pub struct PfcpForwardingTable {
    pdrs: [PfcpPdrRule; 64],
    fars: [PfcpForwardAction; 64],
    qers: [PfcpQerProfile; 64],
    packets_matched: AtomicU64,
    packets_dropped: AtomicU64,
}

impl Default for PfcpForwardingTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PfcpForwardingTable {
    pub const fn new() -> Self {
        Self {
            pdrs: [PfcpPdrRule {
                active: false,
                teid: 0,
                qfi: 0,
                far_id: 0,
                qer_id: 0,
                session_id: 0,
                task_id: 0,
            }; 64],
            fars: [PfcpForwardAction::Drop; 64],
            qers: [PfcpQerProfile {
                qer_id: 0,
                mbr_kbps: 0,
                prefer_int8_wire: true,
                n3_tolerant_bitmask: false,
            }; 64],
            packets_matched: AtomicU64::new(0),
            packets_dropped: AtomicU64::new(0),
        }
    }

    /// Installs or updates a `PDR -> FAR -> QER` binding for a 6G semantic PDU session (`0` allocs).
    pub fn install_rule(
        &mut self,
        slot: usize,
        pdr: PfcpPdrRule,
        far: PfcpForwardAction,
        qer: PfcpQerProfile,
    ) -> bool {
        if slot >= 64 || (pdr.far_id as usize) >= 64 || (pdr.qer_id as usize) >= 64 {
            return false;
        }
        self.fars[pdr.far_id as usize] = far;
        self.qers[pdr.qer_id as usize] = qer;
        self.pdrs[slot] = PfcpPdrRule {
            active: true,
            ..pdr
        };
        true
    }

    /// Evaluates an incoming N3 GTP-U packet against installed `PDR -> FAR -> QER` rules (`0` allocs).
    #[inline]
    pub fn match_n3(&self, gtpu: &GtpuHeaderView<'_>) -> Option<PfcpMatchDecision> {
        for pdr in &self.pdrs {
            if pdr.active && pdr.teid == gtpu.teid && (pdr.qfi == 0 || pdr.qfi == gtpu.qfi) {
                let action = self.fars[pdr.far_id as usize];
                let qer = self.qers[pdr.qer_id as usize];
                if matches!(action, PfcpForwardAction::Drop) {
                    self.packets_dropped.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                self.packets_matched.fetch_add(1, Ordering::Relaxed);
                return Some(PfcpMatchDecision {
                    session_id: pdr.session_id,
                    task_id: pdr.task_id,
                    action,
                    qer,
                });
            }
        }
        self.packets_dropped.fetch_add(1, Ordering::Relaxed);
        None
    }

    #[inline]
    pub fn packets_matched(&self) -> u64 {
        self.packets_matched.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn packets_dropped(&self) -> u64 {
        self.packets_dropped.load(Ordering::Relaxed)
    }
}
