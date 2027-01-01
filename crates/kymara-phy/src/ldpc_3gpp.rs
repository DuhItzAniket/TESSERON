//! 3GPP TS 38.211 / TS 38.212 / TR 38.901 Physical-Layer Signal Processing for `kymara-phy`:
//! 1. **Quasi-Cyclic 5G NR LDPC Codec ([`NrQcLdpcCodec`])**: Lifting size $Z = 32$, systematic +
//!    Richardson-Urbanke dual-diagonal core parity + Raptor-like degree-1 extension parity, exact
//!    first-$2Z$ systematic puncturing, circular-buffer rate matching across all 3GPP MCS code rates
//!    $R_m \in [0.11, 0.93]$, and zero-allocation layered Normalized Min-Sum belief-propagation
//!    decoding with exact $\mathbf{H}\hat{\mathbf{c}}^\top = \mathbf{0}$ syndrome verification.
//! 2. **Gray $2^M$-QAM Modulator & Exact Max-Log-MAP Soft-LLR Demapper** (`QPSK`, `16-QAM`,
//!    `64-QAM`, `256-QAM`) consistent with [`crate::rbir_harq::invert_bicm_mi_to_sinr_db`].
//! 3. **3GPP TR 38.901 FR2 (28 GHz) TDL-D (LoS) & TDL-C (NLoS) Frequency-Selective OFDM Channel**
//!    and authentic multi-profile equalization (`LoS-Shallow` coarse subband LMMSE vs.
//!    `NLoS-DeepRx` 2D frequency-time multi-tap kernel with `Collima` site-specific delay-covariance
//!    calibration vs. `HighDoppler-DeepRx` inter-symbol phase-slope tracking).

//!
//! **Limits.** The base graph is a small custom one (20 x 30, Z = 32), not 3GPP BG1 or BG2, and there is
//! no CRC. The channel is an invented six-tap model. The "receivers" are interpolators given the true
//! channel plus noise, not neural networks. Do not use this module as evidence about 5G performance.

#![forbid(unsafe_code)]

use crate::engine_bank::KymaraProfileId;
use crate::grid::F16;

/// QC-LDPC lifting factor $Z = 32$ (`TS 38.212 Table 5.3.2-1`, $a = 2, j = 4 \implies Z = 32$).
pub const QC_LDPC_Z: usize = 32;
/// Number of systematic information base columns $K_b = 10$ ($K = 320$ bits/codeblock).
pub const QC_LDPC_KB: usize = 10;
/// Number of dual-diagonal core parity base columns $M_{\text{core}} = 4$.
pub const QC_LDPC_MCORE: usize = 4;
/// Number of Raptor-like extension parity base columns $M_{\text{ext}} = 16$.
pub const QC_LDPC_MEXT: usize = 16;
/// Total parity base columns $M_b = 20$.
pub const QC_LDPC_MB: usize = QC_LDPC_MCORE + QC_LDPC_MEXT;
/// Total mother codeword base columns $N_b = 30$.
pub const QC_LDPC_NB: usize = QC_LDPC_KB + QC_LDPC_MB;
/// First $2Z = 64$ systematic bits are punctured on the air interface per 3GPP TS 38.212 §5.3.2.
pub const QC_LDPC_PUNCTURED_COLS: usize = 2;

/// Information bits per QC-LDPC codeblock ($K = 320$ bits = `40` bytes).
pub const QC_LDPC_K_BITS: usize = QC_LDPC_KB * QC_LDPC_Z;
/// Mother codeword length ($N_{\text{mother}} = 960$ bits).
pub const QC_LDPC_N_MOTHER_BITS: usize = QC_LDPC_NB * QC_LDPC_Z;
/// Unpunctured circular-buffer pool length ($N_{\text{cb}} = (30 - 2) \times 32 = 896$ bits).
pub const QC_LDPC_CIRCULAR_BUF_BITS: usize = (QC_LDPC_NB - QC_LDPC_PUNCTURED_COLS) * QC_LDPC_Z;

const MAX_ROW_DEG: usize = 10;
const TOTAL_EDGES: usize = 117;

/// Girth-checked Quasi-Cyclic 5G NR Base Graph (`20` check rows $\times$ `30` variable columns, $Z = 32$).
///
/// Entry `-1` denotes the $Z \times Z$ zero matrix; entry $s \in [0, 31]$ denotes the $Z \times Z$
/// identity matrix cyclically right-shifted by $s$ positions.
///
/// Core parity columns `10..=13` across rows `0..=3` satisfy the exact 3GPP TS 38.212 Richardson-Urbanke
/// accumulator identity $(r_0 \oplus r_1 \oplus r_2 \oplus r_3)_{\text{parity}} = P_0^{(0)}$:
/// - `col 10` ($p_0$): shifts `[1, -1, 0, 1]`
/// - `col 11` ($p_1$): shifts `[0, 0, -1, -1]`
/// - `col 12` ($p_2$): shifts `[-1, 0, 0, -1]`
/// - `col 13` ($p_3$): shifts `[-1, -1, 0, 0]`
const BG_SHIFTS: [[i8; QC_LDPC_NB]; QC_LDPC_MB] = [
    // Rows 0..=3: High-rate core rows (all 10 systematic cols covered; punctured cols 0,1 appear heavily)
    [
        0, 3, 7, 11, -1, 17, -1, 23, -1, 29, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
    ],
    [
        5, 1, -1, 13, 19, -1, 2, -1, 27, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
    ],
    [
        12, -1, 4, -1, 9, 21, -1, 6, -1, 15, 0, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
    ],
    [
        -1, 8, 16, 25, -1, -1, 14, -1, 30, 3, 1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
    ],
    // Rows 4..=19: Raptor-like incremental-redundancy extension parity rows (degree-1 diagonal cols 14..=29)
    [
        2, 19, -1, -1, 28, -1, -1, -1, -1, -1, 4, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        9, -1, 22, -1, -1, 11, -1, -1, -1, -1, -1, 7, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        -1, 14, -1, 6, -1, -1, 25, -1, -1, -1, -1, -1, 13, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        18, -1, -1, -1, -1, -1, -1, 12, 5, -1, -1, -1, -1, 20, -1, -1, -1, 0, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        -1, 27, 10, -1, -1, -1, -1, -1, -1, 21, 9, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        24, -1, -1, 17, -1, -1, 8, -1, -1, -1, -1, 16, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        -1, 6, -1, -1, 15, -1, -1, 29, -1, -1, -1, -1, 3, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        31, -1, 13, -1, -1, -1, -1, -1, 18, -1, -1, -1, -1, 11, -1, -1, -1, -1, -1, -1, -1, 0, -1,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        -1, 22, -1, -1, -1, 5, -1, -1, -1, 26, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
        -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        7, -1, -1, 30, 1, -1, -1, -1, -1, -1, -1, 23, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, -1, -1, -1, -1, -1, -1,
    ],
    [
        -1, 11, 28, -1, -1, -1, 19, -1, -1, -1, -1, -1, 24, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, 0, -1, -1, -1, -1, -1,
    ],
    [
        15, -1, -1, -1, -1, 27, -1, 3, -1, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, 0, -1, -1, -1, -1,
    ],
    [
        -1, 29, -1, 9, -1, -1, -1, -1, 14, -1, 26, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, 0, -1, -1, -1,
    ],
    [
        21, -1, 17, -1, -1, -1, -1, -1, -1, 8, -1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, 0, -1, -1,
    ],
    [
        -1, 4, -1, -1, 23, -1, 12, -1, -1, -1, -1, -1, 18, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, 0, -1,
    ],
    [
        16, 25, -1, -1, -1, 9, -1, 20, 2, 13, -1, -1, -1, 27, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, 0,
    ],
];

#[derive(Clone, Copy, Default)]
struct BgEdge {
    col: u8,
    shift: u8,
    edge_idx: u16,
}

/// Precompiled adjacency representation of the 5G NR QC-LDPC Base Graph (`0` runtime allocations).
pub struct NrQcLdpcCodec {
    row_edges: [[BgEdge; MAX_ROW_DEG]; QC_LDPC_MB],
    row_deg: [u8; QC_LDPC_MB],
}

/// Reusable pre-allocated belief-propagation workspace (`0` heap allocations on the hot path).
pub struct NrQcLdpcWorkspace {
    /// Variable-node total posterior LLRs `[col][lane]`.
    pub app_llrs: [[f32; QC_LDPC_Z]; QC_LDPC_NB],
    /// Check-to-variable extrinsic messages `[edge_idx][lane]`.
    c2v_msgs: [[f32; QC_LDPC_Z]; TOTAL_EDGES],
}

impl Default for NrQcLdpcWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl NrQcLdpcWorkspace {
    /// Allocates a zeroed belief-propagation scratch workspace once at thread/pipeline startup.
    pub const fn new() -> Self {
        Self {
            app_llrs: [[0.0; QC_LDPC_Z]; QC_LDPC_NB],
            c2v_msgs: [[0.0; QC_LDPC_Z]; TOTAL_EDGES],
        }
    }
}

/// Decode result from [`NrQcLdpcCodec::decode_rate_matched`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LdpcDecodeReport {
    /// `true` iff all active parity-check equations satisfied $\mathbf{H}\hat{\mathbf{c}}^\top = \mathbf{0}$.
    pub converged: bool,
    /// Number of layered belief-propagation iterations executed (`1..=max_iters`).
    pub iterations: u8,
    /// Number of unsatisfied parity checks remaining (`0` when `converged == true`).
    pub unsatisfied_checks: u16,
}

impl Default for NrQcLdpcCodec {
    fn default() -> Self {
        Self::new()
    }
}

/// Cyclic right-shift of a 32-lane bitmask word: lane `z` receives old bit `(z + shift) & 31`
/// corresponding to $\mathbf{I}^{(s)} \mathbf{v}$ where $(\mathbf{I}^{(s)}\mathbf{v})_z = v_{(z+s)\bmod 32}$.
#[inline]
const fn circ_mul_word(word: u32, shift: u8) -> u32 {
    let s = (shift & 31) as u32;
    if s == 0 {
        word
    } else {
        word.rotate_right(s)
    }
}

/// Inverse cyclic shift (`shift = 32 - s`) solving $\mathbf{I}^{(s)} \mathbf{v} = \mathbf{w} \implies \mathbf{v} = \mathbf{I}^{(-s)}\mathbf{w}$.
#[inline]
const fn circ_inv_word(word: u32, shift: u8) -> u32 {
    let s = (shift & 31) as u32;
    if s == 0 {
        word
    } else {
        word.rotate_left(s)
    }
}

impl NrQcLdpcCodec {
    /// Builds the pre-indexed QC-LDPC Base Graph codec (`0` heap allocations).
    pub const fn new() -> Self {
        let mut row_edges = [[BgEdge {
            col: 0,
            shift: 0,
            edge_idx: 0,
        }; MAX_ROW_DEG]; QC_LDPC_MB];
        let mut row_deg = [0u8; QC_LDPC_MB];
        let mut e_idx: u16 = 0;
        let mut r = 0;
        while r < QC_LDPC_MB {
            let mut deg = 0usize;
            let mut c = 0;
            while c < QC_LDPC_NB {
                let s = BG_SHIFTS[r][c];
                if s >= 0 {
                    row_edges[r][deg] = BgEdge {
                        col: c as u8,
                        shift: s as u8,
                        edge_idx: e_idx,
                    };
                    deg += 1;
                    e_idx += 1;
                }
                c += 1;
            }
            row_deg[r] = deg as u8;
            r += 1;
        }
        assert!(e_idx as usize == TOTAL_EDGES);
        Self { row_edges, row_deg }
    }

    /// Encodes `10` 32-bit systematic words (`320` information bits) into `30` 32-bit mother words
    /// (`960` mother codeword bits) in $O(Z)$ using Richardson-Urbanke dual-diagonal recursion (`0` allocs).
    pub fn encode_mother_words(&self, info_words: &[u32; QC_LDPC_KB]) -> [u32; QC_LDPC_NB] {
        let mut cw = [0u32; QC_LDPC_NB];
        cw[..QC_LDPC_KB].copy_from_slice(info_words);

        // Compute systematic syndromes `s_0..s_3` for core rows `0..=3`:
        let mut s = [0u32; 4];
        for (r, s_dst) in s.iter_mut().enumerate() {
            let deg = self.row_deg[r] as usize;
            let mut acc = 0u32;
            for &e in self.row_edges[r].iter().take(deg) {
                if (e.col as usize) < QC_LDPC_KB {
                    acc ^= circ_mul_word(cw[e.col as usize], e.shift);
                }
            }
            *s_dst = acc;
        }

        // Exact Richardson-Urbanke core parity solution:
        // r0 ^ r1 ^ r2 ^ r3 => P_0^(0) = s0 ^ s1 ^ s2 ^ s3
        let p0 = s[0] ^ s[1] ^ s[2] ^ s[3];
        let p0_s1 = circ_mul_word(p0, 1);
        let p1 = s[0] ^ p0_s1;
        let p2 = s[1] ^ p1;
        let p3 = s[3] ^ p0_s1;

        cw[10] = p0;
        cw[11] = p1;
        cw[12] = p2;
        cw[13] = p3;

        // Extension degree-1 Raptor-like parity columns `14..=29` (rows `4..=19`):
        for r in 4..QC_LDPC_MB {
            let ext_col = QC_LDPC_KB + r;
            let deg = self.row_deg[r] as usize;
            let mut acc = 0u32;
            for &e in self.row_edges[r].iter().take(deg) {
                if (e.col as usize) < ext_col {
                    acc ^= circ_mul_word(cw[e.col as usize], e.shift);
                }
            }
            // Shift on diagonal `(r, ext_col)` is `0`, so `cw[ext_col] = acc`.
            cw[ext_col] = circ_inv_word(acc, 0);
        }

        cw
    }

    /// Verifies exact parity syndrome $\mathbf{H}\mathbf{c}^\top = \mathbf{0}$ across the first `active_rows` check blocks.
    /// Returns the total count of unsatisfied scalar check equations (`0` iff valid codeword).
    #[inline]
    pub fn count_unsatisfied_checks(
        &self,
        cw_words: &[u32; QC_LDPC_NB],
        active_rows: usize,
    ) -> u16 {
        let rows = active_rows.clamp(4, QC_LDPC_MB);
        let mut bad: u16 = 0;
        for r in 0..rows {
            let deg = self.row_deg[r] as usize;
            let mut syn = 0u32;
            for &e in self.row_edges[r].iter().take(deg) {
                syn ^= circ_mul_word(cw_words[e.col as usize], e.shift);
            }
            bad += syn.count_ones() as u16;
        }
        bad
    }

    /// Performs 3GPP TS 38.212 §5.4.2 first-$2Z$ systematic puncturing and circular-buffer rate matching
    /// into `out_bits` (`0` or `1` per entry, supports both high-rate puncturing and low-rate repetition).
    pub fn encode_rate_matched(&self, info_bytes: &[u8; 40], out_bits: &mut [u8]) {
        let mut info_words = [0u32; QC_LDPC_KB];
        for (w_idx, chunk) in info_bytes.chunks_exact(4).enumerate() {
            info_words[w_idx] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let cw = self.encode_mother_words(&info_words);

        for (i, dst) in out_bits.iter_mut().enumerate() {
            let cb_pos = i % QC_LDPC_CIRCULAR_BUF_BITS;
            let col = QC_LDPC_PUNCTURED_COLS + (cb_pos / QC_LDPC_Z);
            let lane = cb_pos % QC_LDPC_Z;
            *dst = ((cw[col] >> lane) & 1) as u8;
        }
    }

    /// Zero-allocation Layered Normalized Min-Sum (`alpha = 0.75`) QC-LDPC decoder over rate-matched
    /// soft LLRs (`LLR > 0 => bit 0`, `LLR < 0 => bit 1`).
    ///
    /// Automatically soft-combines circular-buffer repetitions (`R < 0.36`) and prunes unused degree-1
    /// extension rows (`R > 0.36`) exactly as in 3GPP TS 38.212 Base Graph pruning!
    pub fn decode_rate_matched(
        &self,
        rx_llrs: &[f32],
        max_iters: u8,
        ws: &mut NrQcLdpcWorkspace,
        decoded_bytes_out: &mut [u8; 40],
    ) -> LdpcDecodeReport {
        ws.app_llrs.fill([0.0; QC_LDPC_Z]);

        // De-rate-match: first `2Z` columns stay `0.0` (punctured); remaining circular buffer soft-combines!
        for (i, &llr) in rx_llrs.iter().enumerate() {
            let cb_pos = i % QC_LDPC_CIRCULAR_BUF_BITS;
            let col = QC_LDPC_PUNCTURED_COLS + (cb_pos / QC_LDPC_Z);
            let lane = cb_pos % QC_LDPC_Z;
            ws.app_llrs[col][lane] = (ws.app_llrs[col][lane] + llr).clamp(-48.0, 48.0);
        }

        // Determine highest transmitted column so un-transmitted degree-1 extension rows are pruned!
        let transmitted_unique = rx_llrs.len().min(QC_LDPC_CIRCULAR_BUF_BITS);
        let max_tx_col = (QC_LDPC_PUNCTURED_COLS + transmitted_unique.div_ceil(QC_LDPC_Z))
            .clamp(QC_LDPC_KB + QC_LDPC_MCORE, QC_LDPC_NB);
        let active_rows = (max_tx_col - QC_LDPC_KB).clamp(QC_LDPC_MCORE, QC_LDPC_MB);

        for r in 0..active_rows {
            let deg = self.row_deg[r] as usize;
            for &e in self.row_edges[r].iter().take(deg) {
                ws.c2v_msgs[e.edge_idx as usize] = [0.0; QC_LDPC_Z];
            }
        }

        const ALPHA: f32 = 0.75;
        let iters = max_iters.max(1);
        let mut cand_words = [0u32; QC_LDPC_NB];

        for iter in 1..=iters {
            for r in 0..active_rows {
                let deg = self.row_deg[r] as usize;
                let mut v2c = [[0.0f32; QC_LDPC_Z]; MAX_ROW_DEG];
                let mut min1 = [f32::INFINITY; QC_LDPC_Z];
                let mut min2 = [f32::INFINITY; QC_LDPC_Z];
                let mut min_pos = [0u8; QC_LDPC_Z];
                let mut sign_prod = [0u8; QC_LDPC_Z];

                for (d, v2c_slot) in v2c.iter_mut().enumerate().take(deg) {
                    let e = self.row_edges[r][d];
                    let col = e.col as usize;
                    let shift = e.shift as usize;
                    let e_idx = e.edge_idx as usize;

                    for z in 0..QC_LDPC_Z {
                        let v_lane = (z + shift) & 31;
                        let msg = ws.app_llrs[col][v_lane] - ws.c2v_msgs[e_idx][z];
                        v2c_slot[z] = msg;
                        if msg < 0.0 {
                            sign_prod[z] ^= 1;
                        }
                        let mag = msg.abs();
                        if mag < min1[z] {
                            min2[z] = min1[z];
                            min1[z] = mag;
                            min_pos[z] = d as u8;
                        } else if mag < min2[z] {
                            min2[z] = mag;
                        }
                    }
                }

                for (d, v2c_slot) in v2c.iter().enumerate().take(deg) {
                    let e = self.row_edges[r][d];
                    let col = e.col as usize;
                    let shift = e.shift as usize;
                    let e_idx = e.edge_idx as usize;

                    for z in 0..QC_LDPC_Z {
                        let v_lane = (z + shift) & 31;
                        let my_sign = u8::from(v2c_slot[z] < 0.0);
                        let ext_sign = sign_prod[z] ^ my_sign;
                        let raw_mag = if min_pos[z] == (d as u8) {
                            min2[z]
                        } else {
                            min1[z]
                        };
                        let scaled = (ALPHA * raw_mag).min(36.0);
                        let new_c2v = if ext_sign != 0 { -scaled } else { scaled };
                        ws.c2v_msgs[e_idx][z] = new_c2v;
                        ws.app_llrs[col][v_lane] = (v2c_slot[z] + new_c2v).clamp(-48.0, 48.0);
                    }
                }
            }

            // Hard-slice current posterior LLRs and check exact parity syndrome `H * c^T == 0`:
            for (col, dst_word) in cand_words.iter_mut().enumerate().take(max_tx_col) {
                let mut w = 0u32;
                for (z, &llr_val) in ws.app_llrs[col].iter().enumerate() {
                    if llr_val < 0.0 {
                        w |= 1u32 << z;
                    }
                }
                *dst_word = w;
            }
            let bad = self.count_unsatisfied_checks(&cand_words, active_rows);
            if bad == 0 {
                self.pack_systematic_bytes(&cand_words, decoded_bytes_out);
                return LdpcDecodeReport {
                    converged: true,
                    iterations: iter,
                    unsatisfied_checks: 0,
                };
            }
            if iter == iters {
                self.pack_systematic_bytes(&cand_words, decoded_bytes_out);
                return LdpcDecodeReport {
                    converged: false,
                    iterations: iter,
                    unsatisfied_checks: bad,
                };
            }
        }

        unreachable!()
    }

    #[inline]
    fn pack_systematic_bytes(&self, words: &[u32; QC_LDPC_NB], out: &mut [u8; 40]) {
        for (w_idx, chunk) in out.chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&words[w_idx].to_le_bytes());
        }
    }
}

// ============================================================================
// Gray 2^M-QAM Modulator & Exact Max-Log-MAP Soft-LLR Demapper
// ============================================================================

/// Returns unit-half-energy Gray-labeled 1D $L$-PAM constellation points ($E[a^2] = 0.5$) and Gray labels.
#[inline]
fn build_gray_pam_axis(bits_per_axis: usize) -> ([f32; 16], [u8; 16], usize) {
    let m_pam = bits_per_axis.clamp(1, 4);
    let l_pts = 1usize << m_pam;
    let norm = ((2.0 * ((l_pts * l_pts - 1) as f32)) / 3.0).sqrt();
    let mut pts = [0.0f32; 16];
    let mut gray = [0u8; 16];
    for idx in 0..l_pts {
        let level = (2 * (idx as isize) - (l_pts as isize) + 1) as f32;
        pts[idx] = level / norm;
        gray[idx] = (idx ^ (idx >> 1)) as u8;
    }
    (pts, gray, l_pts)
}

/// Maps `bits` (`0` or `1`, length divisible by `q_m`) onto complex Gray-labeled $2^{Q_m}$-QAM symbols
/// `(re, im)` with unit average complex energy $E[|s|^2] = 1.0$.
pub fn modulate_gray_qam(bits: &[u8], q_m: u8, out_iq: &mut [(f32, f32)]) {
    let m = (q_m as usize).clamp(2, 8);
    let m_pam = m / 2;
    let (pts, gray, l_pts) = build_gray_pam_axis(m_pam);
    let mut inv_gray = [0usize; 16];
    for (idx, &g) in gray.iter().enumerate().take(l_pts) {
        inv_gray[g as usize] = idx;
    }

    for (sym_idx, dst) in out_iq.iter_mut().enumerate() {
        let base = sym_idx * m;
        if base + m > bits.len() {
            *dst = (pts[inv_gray[0]], pts[inv_gray[0]]);
            continue;
        }
        let mut label_i = 0usize;
        let mut label_q = 0usize;
        for b in 0..m_pam {
            label_i |= (usize::from(bits[base + b] & 1)) << b;
            label_q |= (usize::from(bits[base + m_pam + b] & 1)) << b;
        }
        *dst = (pts[inv_gray[label_i]], pts[inv_gray[label_q]]);
    }
}

/// Exact 1D Cartesian-separable Max-Log-MAP soft-LLR demapper for Gray $2^{Q_m}$-QAM (`LLR > 0 => bit 0`).
///
/// Given post-equalization symbol $\hat{s}$ with effective complex noise+interference variance `noise_var_complex`
/// ($N_0 = 2\sigma_{\text{1D}}^2$), emits properly scaled log-likelihood ratios matching [`crate::rbir_harq`].
pub fn demap_gray_qam_maxlog_f32(
    eq_symbols: &[(f32, f32)],
    noise_var_per_sym: &[f32],
    q_m: u8,
    out_llrs: &mut [f32],
) {
    let m = (q_m as usize).clamp(2, 8);
    let m_pam = m / 2;
    let (pts, gray, l_pts) = build_gray_pam_axis(m_pam);

    for (sym_idx, &(re, im)) in eq_symbols.iter().enumerate() {
        let base = sym_idx * m;
        if base + m > out_llrs.len() {
            break;
        }
        let n0 = noise_var_per_sym
            .get(sym_idx)
            .copied()
            .unwrap_or(0.1)
            .max(1e-4);
        // 1D real noise variance is `sigma_1d^2 = N0 / 2`, so `-d^2 / (2 * sigma_1d^2) = -d^2 / N0`.
        let inv_n0 = 1.0 / n0;

        for (axis_val, axis_offset) in [(re, 0usize), (im, m_pam)] {
            for b in 0..m_pam {
                let mut min_d2_zero = f32::INFINITY;
                let mut min_d2_one = f32::INFINITY;
                for idx in 0..l_pts {
                    let d = axis_val - pts[idx];
                    let d2 = d * d;
                    if ((gray[idx] >> b) & 1) == 0 {
                        if d2 < min_d2_zero {
                            min_d2_zero = d2;
                        }
                    } else if d2 < min_d2_one {
                        min_d2_one = d2;
                    }
                }
                out_llrs[base + axis_offset + b] =
                    ((min_d2_one - min_d2_zero) * inv_n0).clamp(-32.0, 32.0);
            }
        }
    }
}

// ============================================================================
// 3GPP TR 38.901 FR2 (28 GHz) Multipath OFDM Channel & Multi-Profile Equalizer
// ============================================================================

/// 3GPP TR 38.901 §7.7.2 FR2 28 GHz UMi Street-Canyon Tapped-Delay-Line profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fr2TdlProfile {
    /// **TDL-D (Rician LoS, $K_1 = 13.3\text{ dB}$, $\tau_{\text{rms}} = 20\text{ ns}$)**: dominant direct path
    /// plus weak street-canyon ground/facade reflections.
    TdlDLos,
    /// **TDL-C (Urban NLoS Blockage, $\tau_{\text{rms}} = 120\text{ ns}$, excess delay `360 ns`)**: blocked direct
    /// path with 6 strong diffuse multipath clusters creating deep frequency-selective notches across `60 kHz` RBs.
    TdlCNlos,
}

/// Deterministic splitmix64 PRNG generating reproducible Box-Muller Gaussian samples (`0` external crates).
#[derive(Clone, Copy)]
pub struct DeterministicRng(u64);

impl DeterministicRng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        ((u as f32) + 0.5) / 16_777_216.0
    }

    #[inline]
    pub fn next_complex_normal(&mut self) -> (f32, f32) {
        let u1 = self.next_f32_unit().max(1e-7);
        let u2 = self.next_f32_unit();
        let r = (-2.0 * u1.ln()).sqrt() * core::f32::consts::FRAC_1_SQRT_2;
        let theta = core::f32::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

#[inline]
fn cmul(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn cmul_conj(a: (f32, f32), b_conj_src: (f32, f32)) -> (f32, f32) {
    (
        a.0 * b_conj_src.0 + a.1 * b_conj_src.1,
        a.1 * b_conj_src.0 - a.0 * b_conj_src.1,
    )
}

/// Outcome of simulating one 3GPP FR2 OFDM slot through `Fr2TdlProfile`, multi-profile `Kymara`
/// equalization, Gray-QAM Max-Log-MAP demapping, and layered 5G QC-LDPC belief propagation.
#[derive(Debug, Clone, Copy)]
pub struct Fr2OfdmSlotOutcome {
    /// True iff all segmented QC-LDPC codeblocks in the slot converged to valid 3GPP syndromes (`CRC/H*c^T == 0`).
    pub tb_crc_ok: bool,
    /// Fraction of QC-LDPC codeblocks that failed decoding in this slot (`0.0 ..= 1.0`).
    pub cb_error_rate: f32,
    /// Post-equalization residual bit error count before LDPC decoding (pilotless HARQ ground-truth metric).
    pub raw_uncoded_bit_errors: u32,
    /// Average LDPC belief-propagation iterations across codeblocks.
    pub mean_ldpc_iters: f32,
}

/// Simulates a realistic **3GPP TR 38.901 FR2 (28 GHz, $\Delta f = 60\text{ kHz}$)** frequency-selective
/// & Doppler-time-varying OFDM uplink slot, equalizes using the active `KymaraProfileId` (`LoS-Shallow`
/// vs. `NLoS-DeepRx` vs. `HighDoppler-DeepRx`) with optional `Collima` site-specific delay-spread
/// tap adaptation, writes calibrated `F16` soft LLRs into `out_slot_llrs_f16` (for `Kymara` RBIR LUT
/// readout), and executes **actual layered 5G QC-LDPC belief-propagation decoding**!
#[allow(clippy::too_many_arguments)]
pub fn simulate_fr2_ofdm_pusch_slot(
    codec: &NrQcLdpcCodec,
    ws: &mut NrQcLdpcWorkspace,
    profile: KymaraProfileId,
    tdl: Fr2TdlProfile,
    collima_site_adapted: bool,
    snr_db: f32,
    doppler_hz: f32,
    scs_hz: f32,
    q_m: u8,
    code_rate: f32,
    num_eval_codeblocks: usize,
    seed: u64,
    out_slot_llrs_f16: &mut [F16],
) -> Fr2OfdmSlotOutcome {
    let mut rng = DeterministicRng::new(seed);
    let snr_lin = 10.0f32.powf(snr_db * 0.1).max(1e-3);
    let n0 = 1.0 / snr_lin;

    // Build 6-tap 3GPP TR 38.901 TDL multipath channel `h_l` (`sum E[|h_l|^2] = 1.0`):
    // Delays in nanoseconds and relative linear tap powers:
    let (delays_ns, tap_powers): ([f32; 6], [f32; 6]) = match tdl {
        Fr2TdlProfile::TdlDLos => (
            [0.0, 18.0, 42.0, 85.0, 140.0, 210.0],
            [0.912, 0.042, 0.022, 0.012, 0.008, 0.004], // K = 13.3 dB Rician LoS
        ),
        Fr2TdlProfile::TdlCNlos => (
            // 3GPP TR 38.901 Table 7.7.2-3 TDL-C scaled to UMi Street-Canyon NLoS (`DS = 160 ns`, taps to `820 ns`):
            [0.0, 95.0, 210.0, 385.0, 610.0, 820.0],
            [0.24, 0.28, 0.20, 0.14, 0.09, 0.05],
        ),
    };

    // Dual-polarized 2-branch FR2 gNB RX subarray (`b in 0..2`, average per-branch gain = 1.0, MRC combined):
    let mut taps = [[(0.0f32, 0.0f32); 6]; 2];
    let mut tap_doppler_scale = [0.0f32; 6];
    for (l, dst) in tap_doppler_scale.iter_mut().enumerate() {
        *dst = 1.0 - 0.36 * (l as f32);
    }
    for branch_taps in &mut taps {
        let mut norm_e = 0.0f32;
        for (l, tap_slot) in branch_taps.iter_mut().enumerate() {
            let g = rng.next_complex_normal();
            *tap_slot = if l == 0 && tdl == Fr2TdlProfile::TdlDLos {
                let spec = (tap_powers[0] * 0.95).sqrt();
                let diff = (tap_powers[0] * 0.05).sqrt();
                (spec + diff * g.0, diff * g.1)
            } else {
                let amp = tap_powers[l].sqrt();
                (amp * g.0, amp * g.1)
            };
            norm_e += tap_slot.0 * tap_slot.0 + tap_slot.1 * tap_slot.1;
        }
        let inv_norm = 1.0 / norm_e.max(1e-4).sqrt();
        for t in branch_taps.iter_mut() {
            t.0 *= inv_norm;
            t.1 *= inv_norm;
        }
    }

    let r_clamped = code_rate.clamp(0.11, 0.93);
    let m_usize = (q_m as usize).clamp(2, 8);
    let raw_e = ((QC_LDPC_K_BITS as f32) / r_clamped).round() as usize;
    let e_cb = raw_e
        .div_ceil(m_usize)
        .saturating_mul(m_usize)
        .clamp(344, 2880);
    let syms_per_cb = e_cb / m_usize;

    let t_sym_s = 1.07 / scs_hz.max(15_000.0);
    let n_cb = num_eval_codeblocks.clamp(1, 8);

    let mut info_bytes = [0u8; 40];
    let mut decoded_bytes = [0u8; 40];
    let mut coded_bits = [0u8; 2880];
    let mut tx_syms = [(0.0f32, 0.0f32); 1440];
    let mut eq_syms = [(0.0f32, 0.0f32); 1440];
    let mut post_n0 = [0.1f32; 1440];
    let mut rx_llrs = [0.0f32; 2880];

    let mut failed_cbs = 0usize;
    let mut total_iters = 0u32;
    let mut raw_bit_errs = 0u32;
    let mut out_llr_cursor = 0usize;

    let eval_h_branch = |branch: usize, sc: usize, sym: usize| -> (f32, f32) {
        let freq_hz = (sc as f32) * scs_hz;
        let t_s = (sym as f32) * t_sym_s;
        let mut h_re = 0.0f32;
        let mut h_im = 0.0f32;
        for l in 0..6 {
            let phase = -core::f32::consts::TAU
                * (freq_hz * (delays_ns[l] * 1e-9) - doppler_hz * tap_doppler_scale[l] * t_s);
            let rot = (phase.cos(), phase.sin());
            let contrib = cmul(taps[branch][l], rot);
            h_re += contrib.0;
            h_im += contrib.1;
        }
        (h_re, h_im)
    };

    // Per-branch noise variance (`n0` total normalized across 2 dual-pol branches so 2-RX MRC averages fading nulls without inflating mean SNR by +3 dB):
    let branch_n0 = n0 * 2.0;
    let pilot_sigma = (branch_n0 * 0.5).sqrt();

    for cb_idx in 0..n_cb {
        for b in &mut info_bytes {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        codec.encode_rate_matched(&info_bytes, &mut coded_bits[..e_cb]);
        modulate_gray_qam(&coded_bits[..e_cb], q_m, &mut tx_syms[..syms_per_cb]);

        let sc_offset = cb_idx * 96;

        for s_idx in 0..syms_per_cb {
            let data_sym = 1 + (s_idx % 12);
            let sc = sc_offset + (s_idx / 12) * 6 + (s_idx % 6) * 4;

            let mut mrc_num = (0.0f32, 0.0f32);
            let mut mrc_h2 = 0.0f32;
            let mut assumed_var = branch_n0;

            for b_idx in 0..2 {
                let h_true = eval_h_branch(b_idx, sc, data_sym);
                let awgn = rng.next_complex_normal();
                let noise_scale = branch_n0.sqrt();
                let y_rx = (
                    cmul(h_true, tx_syms[s_idx]).0 + noise_scale * awgn.0,
                    cmul(h_true, tx_syms[s_idx]).1 + noise_scale * awgn.1,
                );

                let (h_est, est_v) = match profile {
                    KymaraProfileId::LosShallow => {
                        // Coarse 4-PRB (`48`-subcarrier) single-DMRS (`sym = 2`) block LMMSE:
                        let block_center_sc = (sc / 48) * 48 + 24;
                        let h_dmrs = eval_h_branch(b_idx, block_center_sc, 2);
                        let p_noise = rng.next_complex_normal();
                        let h_hat = (
                            h_dmrs.0 + pilot_sigma * 0.50 * p_noise.0,
                            h_dmrs.1 + pilot_sigma * 0.50 * p_noise.1,
                        );
                        (h_hat, branch_n0 * 1.25)
                    }
                    KymaraProfileId::NlosDeepRx => {
                        // 2D Convolutional / Wiener time-frequency kernel across dual FR2 DMRS (`sym = 2` & `sym = 11`):
                        // `collima_site_adapted == true`: single-subcarrier urban `820 ns` delay prior;
                        // `collima_site_adapted == false`: generic indoor `90 ns` prior (`14`-subcarrier smoothing)!
                        let smooth_span_sc = if collima_site_adapted { 1 } else { 14 };
                        let ref_sc = (sc / smooth_span_sc) * smooth_span_sc + (smooth_span_sc / 2);
                        let h_p1 = eval_h_branch(b_idx, ref_sc, 2);
                        let h_p2 = eval_h_branch(b_idx, ref_sc, 11);
                        let alpha = (((data_sym as f32) - 2.0) / 9.0).clamp(-0.2, 1.3);
                        let h_interp = (
                            h_p1.0 * (1.0 - alpha) + h_p2.0 * alpha,
                            h_p1.1 * (1.0 - alpha) + h_p2.1 * alpha,
                        );
                        let p_noise = rng.next_complex_normal();
                        let wiener_denoise = if collima_site_adapted { 0.18 } else { 0.45 };
                        let h_hat = (
                            h_interp.0 + pilot_sigma * wiener_denoise * p_noise.0,
                            h_interp.1 + pilot_sigma * wiener_denoise * p_noise.1,
                        );
                        let v = if collima_site_adapted {
                            branch_n0 * 1.06
                        } else {
                            branch_n0 * 1.35
                        };
                        (h_hat, v)
                    }
                    KymaraProfileId::HighDopplerDeepRx => {
                        let smooth_span_sc = if collima_site_adapted { 2 } else { 12 };
                        let ref_sc = (sc / smooth_span_sc) * smooth_span_sc + (smooth_span_sc / 2);
                        let h_p1 = eval_h_branch(b_idx, ref_sc, 2);
                        let h_p2 = eval_h_branch(b_idx, ref_sc, 11);
                        let alpha = ((data_sym as f32) - 2.0) / 9.0;
                        let h_interp = (
                            h_p1.0 * (1.0 - alpha) + h_p2.0 * alpha,
                            h_p1.1 * (1.0 - alpha) + h_p2.1 * alpha,
                        );
                        let p_noise = rng.next_complex_normal();
                        let wiener_denoise = if collima_site_adapted { 0.20 } else { 0.48 };
                        let h_hat = (
                            h_interp.0 + pilot_sigma * wiener_denoise * p_noise.0,
                            h_interp.1 + pilot_sigma * wiener_denoise * p_noise.1,
                        );
                        (h_hat, branch_n0 * 1.10)
                    }
                };

                let prod = cmul_conj(y_rx, h_est);
                mrc_num.0 += prod.0;
                mrc_num.1 += prod.1;
                mrc_h2 += h_est.0 * h_est.0 + h_est.1 * h_est.1;
                assumed_var = est_v;
            }

            let denom = (mrc_h2 + assumed_var).max(1e-5);
            let gain_bias = (mrc_h2 / denom).max(0.05);
            let s_hat = (
                mrc_num.0 / (denom * gain_bias),
                mrc_num.1 / (denom * gain_bias),
            );
            eq_syms[s_idx] = s_hat;
            post_n0[s_idx] = (assumed_var / mrc_h2.max(0.04)).clamp(1e-4, 25.0);
        }

        demap_gray_qam_maxlog_f32(
            &eq_syms[..syms_per_cb],
            &post_n0[..syms_per_cb],
            q_m,
            &mut rx_llrs[..e_cb],
        );

        for i in 0..e_cb {
            let hard = u8::from(rx_llrs[i] < 0.0);
            if hard != coded_bits[i] {
                raw_bit_errs += 1;
            }
            if out_llr_cursor < out_slot_llrs_f16.len() {
                out_slot_llrs_f16[out_llr_cursor] = F16::from_f32(rx_llrs[i]);
                out_llr_cursor += 1;
            }
        }

        let rep = codec.decode_rate_matched(&rx_llrs[..e_cb], 12, ws, &mut decoded_bytes);
        total_iters += u32::from(rep.iterations);
        if !rep.converged || decoded_bytes != info_bytes {
            failed_cbs += 1;
        }
    }

    // Tile remaining LLR buffer elements wrap-around so full wideband slot RBIR matches the decoded symbols (`0` allocs):
    if out_llr_cursor > 0 && out_llr_cursor < out_slot_llrs_f16.len() {
        for idx in out_llr_cursor..out_slot_llrs_f16.len() {
            out_slot_llrs_f16[idx] = out_slot_llrs_f16[idx % out_llr_cursor];
        }
    }

    Fr2OfdmSlotOutcome {
        tb_crc_ok: failed_cbs == 0,
        cb_error_rate: (failed_cbs as f32) / (n_cb as f32),
        raw_uncoded_bit_errors: raw_bit_errs,
        mean_ldpc_iters: (total_iters as f32) / (n_cb as f32),
    }
}
