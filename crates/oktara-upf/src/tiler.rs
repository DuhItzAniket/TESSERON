//! Zero-allocation MTU-safe sub-tensor channel tiler, **Systematic Cross-Tile XOR Packet-Erasure
//! Parity Coder** (for TLS 1.3 AEAD QUIC RFC 9221 whole-datagram losses), Rate-1/3 TMR-FEC bitmask
//! protector (strictly scoped to raw unencrypted L2/MAC shared-memory bypass), and hardware
//! `POPCNT` + BatchNorm mean-shift tensor reconstructor.

use zevrik_fabric::{
    decode_protected_tile_mask, encode_protected_tile_mask, ApsidalReflexGrant, OktaraTileHeader,
    WireError, ZevrikArena, ZevrikLinkState, ZevrikSlotHandle, OKTARA_DEFAULT_QUIC_TILE_MTU,
};

use crate::fp16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::pruner::{
    plan_tbs_atomic_pruning, OktaraPrunePlan, OktaraPruningRegime, TensorDtype, TensorShape,
};
use crate::registry::{OktaraTaskRegistry, MAX_TENSOR_CHANNELS};

/// Safe QUIC RFC 9221 1-RTT datagram payload ceiling inside a strict `1,400 B` IPv6+UDP+QUIC PMTU
/// (`1400 - 40 IPv6 - 8 UDP - ~32 QUIC 1-RTT/AEAD = ~1,320 B`; `1,280 B` leaves 40 B safety margin).
pub const OKTARA_QUIC_1400_SAFE_TILE_BYTES: usize = 1_280;

/// Maximum sub-tensor tiles (systematic data + erasure parity) per frame inside [`OktaraScratchWorkspace`].
pub const MAX_TILES_PER_FRAME: usize = 128;

/// Overhead of a cross-tile XOR erasure parity datagram header (`24 B` `OktaraTileHeader` + `2 B` XOR length).
const PARITY_ENCAP_OVERHEAD_BYTES: usize = OktaraTileHeader::ENCODED_LEN + 2;

/// Flag stamped into [`OktaraTileHeader::flags`] indicating BatchNorm mean-shift metadata is active.
pub const TILE_FLAG_BN_COMPENSATED: u8 = 0x01;
/// Flag stamped into [`OktaraTileHeader::flags`] indicating proactive Fresnel pre-blockage reflex.
pub const TILE_FLAG_PRE_BLOCKAGE: u8 = 0x02;
/// Flag stamped into [`OktaraTileHeader::flags`] indicating a systematic cross-tile packet-erasure parity datagram.
pub const TILE_FLAG_ERASURE_PARITY: u8 = 0x04;

/// Errors returned by `Oktara` tiling, erasure recovery, reconstruction, and mTLS QUIC transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OktaraError {
    InvalidTensorGeometry,
    TileMtuTooSmall {
        max_tile_bytes: usize,
        min_required_bytes: usize,
    },
    TooManyTilesRequired {
        required: usize,
        capacity: usize,
    },
    TbsTooSmallForSingleChannel {
        tbs_bytes: u32,
        min_tile_bytes: usize,
    },
    WireHeader(WireError),
    PopcntPayloadMismatch {
        expected_bytes: usize,
        actual_bytes: usize,
    },
    ChannelRangeOutOfBounds {
        chan_start: u16,
        chan_count: u16,
        total_channels: u16,
    },
    /// Rejected datagram whose `session_id` is not bound to the authenticated mTLS peer identity.
    UnauthorizedSession {
        session_id: u64,
    },
    /// Rejected datagram with conflicting `(session_id, task_id, num_tiles)` within an active `frame_seq`.
    InconsistentFrameHeader {
        frame_seq: u32,
    },
    ZevrikArena(zevrik_fabric::ArenaError),
    ZevrikSeqlock(zevrik_fabric::SeqlockError),
    QuicTransport(String),
}

/// Summary of an MTU-tiled, TBS-atomic pruned semantic frame inside [`OktaraScratchWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledFrameSummary {
    pub session_id: u64,
    pub frame_seq: u32,
    pub task_id: u16,
    pub regime: OktaraPruningRegime,
    pub total_channels: u16,
    pub retained_channels: u16,
    /// Number of systematic data tiles $K$.
    pub data_tiles: u8,
    /// Number of systematic cross-tile XOR erasure parity tiles $P \in \{0, 1, 2\}$.
    pub parity_tiles: u8,
    /// Total wire datagrams emitted ($K + P$).
    pub num_tiles: u8,
    pub total_wire_bytes: u32,
    pub tbs_budget_bytes: u32,
    pub max_single_tile_bytes: u16,
    pub actual_pruning_bps: u16,
}

/// Summary emitted by [`reconstruct_tensor_from_tiles`] on the cloud / split-DNN receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReconstructReport {
    pub tiles_received: u8,
    pub num_tiles_expected: u8,
    /// Number of dropped systematic data tiles losslessly recovered in `0 ms` via cross-tile XOR parity!
    pub erasure_recovered_tiles: u8,
    pub channels_reconstructed: u16,
    pub channels_bn_compensated: u16,
    pub fec_corrected_mask_bits: u32,
    pub complete_frame: bool,
}

/// Pre-allocated heap-backed workspace reused across frames so `prune_and_tile_*` allocates **`0` bytes**.
pub struct OktaraScratchWorkspace {
    tiles: Box<[[u8; OKTARA_DEFAULT_QUIC_TILE_MTU]; MAX_TILES_PER_FRAME]>,
    tile_lens: [u16; MAX_TILES_PER_FRAME],
    num_tiles: u8,
    data_tiles: u8,
    parity_tiles: u8,
    scores_scratch: Box<[(f32, u16); MAX_TENSOR_CHANNELS]>,
}

impl Default for OktaraScratchWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl OktaraScratchWorkspace {
    /// Allocates reusable scratch slabs once at worker startup.
    pub fn new() -> Self {
        Self {
            tiles: Box::new([[0u8; OKTARA_DEFAULT_QUIC_TILE_MTU]; MAX_TILES_PER_FRAME]),
            tile_lens: [0u16; MAX_TILES_PER_FRAME],
            num_tiles: 0,
            data_tiles: 0,
            parity_tiles: 0,
            scores_scratch: Box::new([(0.0f32, 0u16); MAX_TENSOR_CHANNELS]),
        }
    }

    /// Total populated wire datagrams ($K + P$) from the most recent `prune_and_tile_*` call.
    #[inline]
    pub const fn num_tiles(&self) -> usize {
        self.num_tiles as usize
    }

    /// Number of systematic data tiles ($K$) from the most recent `prune_and_tile_*` call.
    #[inline]
    pub const fn data_tiles(&self) -> usize {
        self.data_tiles as usize
    }

    /// Number of cross-tile erasure parity datagrams ($P$) from the most recent `prune_and_tile_*` call.
    #[inline]
    pub const fn parity_tiles(&self) -> usize {
        self.parity_tiles as usize
    }

    /// Zero-copy slice into the `idx`-th encoded QUIC RFC 9221 wire datagram (`<= max_tile_bytes`).
    #[inline]
    pub fn tile_bytes(&self, idx: usize) -> &[u8] {
        let len = self.tile_lens[idx] as usize;
        &self.tiles[idx][..len]
    }
}

/// Prunes `tensor_bytes` according to `ZevrikLinkState` / `ApsidalReflexGrant`, packs the sparse
/// channels into MTU-safe (`<= max_tile_bytes`) systematic data datagrams, appends $P \in \{0, 1, 2\}$
/// cross-tile XOR packet-erasure parity datagrams whenever `tbs_budget_bytes` headroom permits, and
/// strictly guarantees `total_wire_bytes <= tbs_budget_bytes` (`0` heap allocations!).
#[allow(clippy::too_many_arguments)]
pub fn prune_and_tile_tensor(
    tensor_bytes: &[u8],
    shape: TensorShape,
    session_id: u64,
    frame_seq: u32,
    task_id: u16,
    state: &ZevrikLinkState,
    grant: Option<&ApsidalReflexGrant>,
    registry: Option<&OktaraTaskRegistry>,
    max_tile_bytes: usize,
    workspace: &mut OktaraScratchWorkspace,
) -> Result<TiledFrameSummary, OktaraError> {
    let tile_cap = max_tile_bytes.min(OKTARA_DEFAULT_QUIC_TILE_MTU);
    let bpc = shape.bytes_per_channel();
    // Reserve 26 bytes when sizing data tiles so an encapsulating cross-tile parity datagram also fits `<= tile_cap`!
    let min_data_tile_bytes = OktaraTileHeader::ENCODED_LEN + 7 + bpc;
    if tile_cap < min_data_tile_bytes {
        return Err(OktaraError::TileMtuTooSmall {
            max_tile_bytes: tile_cap,
            min_required_bytes: min_data_tile_bytes,
        });
    }
    let data_tile_cap = if tile_cap >= min_data_tile_bytes + PARITY_ENCAP_OVERHEAD_BYTES {
        tile_cap - PARITY_ENCAP_OVERHEAD_BYTES
    } else {
        tile_cap
    };

    // Determine full TBS budget (`grant.granted_tbs_bytes` if valid, else `state.next_tbs_bytes`):
    let full_tbs_budget = match grant {
        Some(g) if g.granted_tbs_bytes > 0 => g.granted_tbs_bytes,
        _ => state.next_tbs_bytes.max(min_data_tile_bytes as u32),
    };
    let parity_reserve = if (full_tbs_budget as usize) >= 8 * tile_cap {
        (2 * tile_cap) as u32
    } else if (full_tbs_budget as usize) >= 3 * tile_cap {
        tile_cap as u32
    } else {
        0
    };
    let data_tbs_budget = full_tbs_budget.saturating_sub(parity_reserve);
    let mut data_state = *state;
    data_state.next_tbs_bytes = data_tbs_budget;
    let mut data_grant_copy;
    let data_grant_opt = match grant {
        Some(g) => {
            data_grant_copy = *g;
            data_grant_copy.granted_tbs_bytes = data_tbs_budget;
            Some(&data_grant_copy)
        }
        None => None,
    };

    let mut plan = plan_tbs_atomic_pruning(
        tensor_bytes,
        shape,
        task_id,
        &data_state,
        data_grant_opt,
        registry,
        data_tile_cap,
        &mut workspace.scores_scratch,
    )
    .ok_or(OktaraError::InvalidTensorGeometry)?;
    // Restore the true air-interface TBS budget so `pack_plan_with_erasure_parity` fills the reserved
    // headroom with P in {1, 2} cross-tile XOR erasure parity datagrams (`total_wire_bytes <= full_tbs_budget`)!
    plan.tbs_budget_bytes = full_tbs_budget;

    if plan.retained_channels == 0 {
        return Err(OktaraError::TbsTooSmallForSingleChannel {
            tbs_bytes: plan.tbs_budget_bytes,
            min_tile_bytes: min_data_tile_bytes,
        });
    }

    loop {
        let (data_tiles, parity_tiles, total_wire_bytes, max_single_tile) =
            pack_plan_with_erasure_parity(
                tensor_bytes,
                shape,
                session_id,
                frame_seq,
                task_id,
                &plan,
                registry,
                data_tile_cap,
                tile_cap,
                workspace,
            )?;

        if total_wire_bytes <= plan.tbs_budget_bytes || plan.retained_channels <= 1 {
            if total_wire_bytes > plan.tbs_budget_bytes {
                return Err(OktaraError::TbsTooSmallForSingleChannel {
                    tbs_bytes: plan.tbs_budget_bytes,
                    min_tile_bytes: total_wire_bytes as usize,
                });
            }
            return Ok(TiledFrameSummary {
                session_id,
                frame_seq,
                task_id,
                regime: plan.regime,
                total_channels: plan.total_channels,
                retained_channels: plan.retained_channels,
                data_tiles,
                parity_tiles,
                num_tiles: data_tiles + parity_tiles,
                total_wire_bytes,
                tbs_budget_bytes: plan.tbs_budget_bytes,
                max_single_tile_bytes: max_single_tile,
                actual_pruning_bps: plan.actual_pruning_bps,
            });
        }

        let marginal_idx = (plan.retained_channels as usize) - 1;
        let ch_to_drop = plan.importance_order[marginal_idx] as usize;
        plan.drop_channel(ch_to_drop);
    }
}

/// Zero-copy cross-layer pipeline: reads live `ZevrikLinkState` from `ZevrikStateTable`, borrows the
/// raw `[1, C, H, W]` tensor slab directly from `ZevrikArena`, and produces MTU-safe systematic +
/// erasure-parity QUIC datagrams in `workspace` with **`0` heap allocations**.
#[allow(clippy::too_many_arguments)]
pub fn prune_and_tile_from_zevrik_arena(
    arena: &ZevrikArena,
    table: &zevrik_fabric::ZevrikStateTable,
    tensor_handle: ZevrikSlotHandle,
    shape: TensorShape,
    session_id: u64,
    frame_seq: u32,
    task_id: u16,
    grant: Option<&ApsidalReflexGrant>,
    registry: Option<&OktaraTaskRegistry>,
    max_tile_bytes: usize,
    workspace: &mut OktaraScratchWorkspace,
) -> Result<TiledFrameSummary, OktaraError> {
    let (state, _seq) = table
        .read_session(session_id)
        .map_err(OktaraError::ZevrikSeqlock)?;
    let slab_guard = arena
        .read_frozen(tensor_handle)
        .map_err(OktaraError::ZevrikArena)?;

    prune_and_tile_tensor(
        &slab_guard,
        shape,
        session_id,
        frame_seq,
        task_id,
        &state,
        grant,
        registry,
        max_tile_bytes,
        workspace,
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_plan_with_erasure_parity(
    tensor_bytes: &[u8],
    shape: TensorShape,
    session_id: u64,
    frame_seq: u32,
    task_id: u16,
    plan: &OktaraPrunePlan,
    registry: Option<&OktaraTaskRegistry>,
    data_tile_cap: usize,
    wire_tile_cap: usize,
    workspace: &mut OktaraScratchWorkspace,
) -> Result<(u8, u8, u32, u16), OktaraError> {
    let c_total = shape.channels as usize;
    let bpc = shape.bytes_per_channel();
    let profile_opt = registry.and_then(|r| r.get(task_id, shape.channels));

    // Pass 1: Partition channels into `K` systematic data tiles (`<= data_tile_cap`).
    let mut ranges = [(0u16, 0u16, 0u16, 0usize); MAX_TILES_PER_FRAME];
    let mut k_data = 0usize;
    let mut cursor = 0usize;
    let mut data_wire_bytes = 0u32;

    while cursor < c_total {
        if k_data >= MAX_TILES_PER_FRAME - 2 {
            return Err(OktaraError::TooManyTilesRequired {
                required: k_data + 1,
                capacity: MAX_TILES_PER_FRAME - 2,
            });
        }
        let start = cursor;
        let mut count = 0usize;
        let mut retained = 0usize;
        let mut last_wire = 0usize;

        while cursor < c_total {
            let next_count = count + 1;
            let next_retained = retained + usize::from(plan.is_retained(cursor));
            let raw_mask_len = next_count.div_ceil(8);
            let prot_mask_len = 3 * raw_mask_len + 4;
            let wire_needed = OktaraTileHeader::ENCODED_LEN + prot_mask_len + next_retained * bpc;

            if wire_needed > data_tile_cap {
                break;
            }
            count = next_count;
            retained = next_retained;
            last_wire = wire_needed;
            cursor += 1;
        }

        ranges[k_data] = (start as u16, count as u16, retained as u16, last_wire);
        data_wire_bytes += last_wire as u32;
        k_data += 1;
    }

    // Determine how many cross-tile XOR erasure parity datagrams `P in {0, 1, 2}` fit cleanly inside
    // BOTH `wire_tile_cap` AND the remaining `tbs_budget_bytes` headroom!
    let mut p_parity = 0usize;
    if k_data >= 2 && data_tile_cap + PARITY_ENCAP_OVERHEAD_BYTES <= wire_tile_cap {
        // Test P = 2 interleaved even/odd parity tiles when K >= 6, else P = 1 single-group parity tile:
        for &cand_p in &[2usize, 1usize] {
            if cand_p == 2 && k_data < 6 {
                continue;
            }
            if k_data + cand_p > MAX_TILES_PER_FRAME {
                continue;
            }
            let mut parity_bytes_needed = 0u32;
            for g in 0..cand_p {
                let mut max_member = 0usize;
                let mut idx = g;
                while idx < k_data {
                    if ranges[idx].3 > max_member {
                        max_member = ranges[idx].3;
                    }
                    idx += cand_p;
                }
                parity_bytes_needed += (PARITY_ENCAP_OVERHEAD_BYTES + max_member) as u32;
            }
            if data_wire_bytes.saturating_add(parity_bytes_needed) <= plan.tbs_budget_bytes {
                p_parity = cand_p;
                break;
            }
        }
    }

    let total_tiles = k_data + p_parity;
    let mut base_flags = TILE_FLAG_BN_COMPENSATED;
    if plan.regime == OktaraPruningRegime::PreBlockageAggressive {
        base_flags |= TILE_FLAG_PRE_BLOCKAGE;
    }

    // Pass 2: Serialize `K` systematic data tiles with final `num_tiles = (K + P) as u8`.
    let mut total_wire_bytes = 0u32;
    let mut max_single_tile = 0u16;

    for (tile_idx, &(chan_start, chan_count, _retained_cnt, _est_len)) in
        ranges[..k_data].iter().enumerate()
    {
        let cs = chan_start as usize;
        let cc = chan_count as usize;
        let raw_mask_len = cc.div_ceil(8);
        let mut local_mask = [0u8; MAX_TENSOR_CHANNELS / 8];

        let mut pruned_bn_sum = 0.0f32;
        let mut pruned_bn_cnt = 0u32;

        for local_i in 0..cc {
            let global_c = cs + local_i;
            if plan.is_retained(global_c) {
                local_mask[local_i >> 3] |= 1u8 << (local_i & 7);
            } else if let Some(prof) = profile_opt {
                pruned_bn_sum += prof.bn_means_f32[global_c];
                pruned_bn_cnt += 1;
            }
        }

        let tile_bn_mean_fp16 = if pruned_bn_cnt > 0 {
            f32_to_f16_bits(pruned_bn_sum / (pruned_bn_cnt as f32))
        } else {
            0u16
        };

        let hdr = OktaraTileHeader {
            flags: base_flags,
            dtype: shape.dtype as u8,
            session_id,
            frame_seq,
            task_id,
            tile_idx: tile_idx as u8,
            num_tiles: total_tiles as u8,
            chan_start,
            chan_count,
        };

        let buf = &mut workspace.tiles[tile_idx];
        buf[..OktaraTileHeader::ENCODED_LEN].copy_from_slice(&hdr.encode());
        let prot_written = encode_protected_tile_mask(
            &local_mask[..raw_mask_len],
            tile_bn_mean_fp16,
            &mut buf[OktaraTileHeader::ENCODED_LEN..],
        )
        .map_err(OktaraError::WireHeader)?;

        let mut write_off = OktaraTileHeader::ENCODED_LEN + prot_written;
        for local_i in 0..cc {
            let global_c = cs + local_i;
            if plan.is_retained(global_c) {
                let src = &tensor_bytes[global_c * bpc..(global_c + 1) * bpc];
                buf[write_off..write_off + bpc].copy_from_slice(src);
                write_off += bpc;
            }
        }

        workspace.tile_lens[tile_idx] = write_off as u16;
        total_wire_bytes += write_off as u32;
        if (write_off as u16) > max_single_tile {
            max_single_tile = write_off as u16;
        }
    }

    // Pass 3: Serialize `P` systematic cross-tile XOR erasure parity datagrams (`tiles[K..K+P]`).
    // In parity tile `K + g`:
    // - `hdr.flags` carries `TILE_FLAG_ERASURE_PARITY` (`0x04`)
    // - `hdr.chan_start` encodes `K` (number of systematic data tiles)
    // - `hdr.chan_count` encodes `((P as u16) << 8) | (g as u16)`
    // - `buf[24..26]` holds `XOR_{i % P == g} u16::to_le_bytes(len_i)`
    // - `buf[26..26 + max_len_g]` holds `XOR_{i % P == g} zero_pad(data_tile_i)`
    for g in 0..p_parity {
        let p_tile_idx = k_data + g;
        let mut xor_len: u16 = 0;
        let mut max_member_len = 0usize;

        // Clear parity payload buffer slice before XOR accumulation
        let mut scan = g;
        while scan < k_data {
            let l = workspace.tile_lens[scan] as usize;
            xor_len ^= l as u16;
            if l > max_member_len {
                max_member_len = l;
            }
            scan += p_parity;
        }

        let p_hdr = OktaraTileHeader {
            flags: base_flags | TILE_FLAG_ERASURE_PARITY,
            dtype: shape.dtype as u8,
            session_id,
            frame_seq,
            task_id,
            tile_idx: p_tile_idx as u8,
            num_tiles: total_tiles as u8,
            chan_start: k_data as u16,
            chan_count: ((p_parity as u16) << 8) | (g as u16),
        };

        let (data_part, parity_part) = workspace.tiles.split_at_mut(k_data);
        let p_buf = &mut parity_part[g];
        p_buf[..OktaraTileHeader::ENCODED_LEN].copy_from_slice(&p_hdr.encode());
        p_buf[24..26].copy_from_slice(&xor_len.to_le_bytes());
        p_buf[26..26 + max_member_len].fill(0);

        let mut member = g;
        while member < k_data {
            let m_len = workspace.tile_lens[member] as usize;
            let src = &data_part[member][..m_len];
            let dst = &mut p_buf[26..26 + m_len];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d ^= s;
            }
            member += p_parity;
        }

        let p_total_len = PARITY_ENCAP_OVERHEAD_BYTES + max_member_len;
        workspace.tile_lens[p_tile_idx] = p_total_len as u16;
        total_wire_bytes += p_total_len as u32;
        if (p_total_len as u16) > max_single_tile {
            max_single_tile = p_total_len as u16;
        }
    }

    workspace.data_tiles = k_data as u8;
    workspace.parity_tiles = p_parity as u8;
    workspace.num_tiles = total_tiles as u8;
    Ok((
        k_data as u8,
        p_parity as u8,
        total_wire_bytes,
        max_single_tile,
    ))
}

/// Reconstructs a dense `[1, C, H, W]` tensor into `out_tensor` from an arbitrary subset/ordering
/// of received QUIC RFC 9221 datagrams using:
/// 1. **0-RTT Cross-Tile XOR Packet-Erasure Recovery** (reconstructing whole dropped QUIC datagrams),
/// 2. **Hardware `POPCNT` bit-scanning** (+ Rate-1/3 TMR mask FEC for raw L2 bypass), and
/// 3. **BatchNorm mean-shift concealment** when concurrent erasures exceed parity degree $P$ (`0` heap allocs!).
pub fn reconstruct_tensor_from_tiles<I, B>(
    tiles: I,
    shape: TensorShape,
    task_id: u16,
    registry: Option<&OktaraTaskRegistry>,
    enable_bn_compensation: bool,
    out_tensor: &mut [u8],
) -> Result<ReconstructReport, OktaraError>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    let c_total = shape.channels as usize;
    let bpc = shape.bytes_per_channel();
    if c_total == 0 || c_total > MAX_TENSOR_CHANNELS || out_tensor.len() < shape.total_bytes() {
        return Err(OktaraError::InvalidTensorGeometry);
    }

    let profile_opt = registry.and_then(|r| r.get(task_id, shape.channels));

    if enable_bn_compensation {
        if let Some(prof) = profile_opt {
            for ch in 0..c_total {
                fill_channel_constant(
                    &mut out_tensor[ch * bpc..(ch + 1) * bpc],
                    shape.dtype,
                    prof.bn_means_f32[ch],
                    prof.bn_means_fp16[ch],
                );
            }
        } else {
            out_tensor[..shape.total_bytes()].fill(0);
        }
    } else {
        out_tensor[..shape.total_bytes()].fill(0);
    }

    let mut seen_data_bitmap = 0u128;
    let mut seen_any_bitmap = 0u128;
    let mut tiles_received = 0u8;
    let mut num_tiles_expected = 0u8;
    let mut k_data_known: Option<u8> = None;
    let mut p_parity_known: u8 = 0;

    let mut reconstructed_chan_mask = [0u8; MAX_TENSOR_CHANNELS / 8];
    let mut fec_corrected_mask_bits = 0u32;

    // Stack-only XOR parity accumulators for up to P = 2 interleaved erasure groups (`0` heap allocs!):
    let mut parity_present = [false; 2];
    let mut parity_xor_len = [0u16; 2];
    let mut parity_body_len = [0usize; 2];
    let mut parity_xor_buf = [[0u8; OKTARA_DEFAULT_QUIC_TILE_MTU]; 2];
    // Deferred data-tile XOR contribution buffer: because data tiles may arrive *before* we learn `P`
    // from a parity tile (when `P = 1` vs `P = 2`), track both `i % 1 == 0` (full XOR) and `i % 2` (even/odd XOR)!
    let mut data_even_odd_xor_len = [0u16; 2];
    let mut data_even_odd_max_len = [0usize; 2];
    let mut data_even_odd_xor_buf = [[0u8; OKTARA_DEFAULT_QUIC_TILE_MTU]; 2];

    for tile_ref in tiles {
        let pkt = tile_ref.as_ref();
        let hdr = OktaraTileHeader::decode(pkt).map_err(OktaraError::WireHeader)?;
        if hdr.tile_idx >= MAX_TILES_PER_FRAME as u8 {
            return Err(OktaraError::WireHeader(WireError::InvalidTileGeometry));
        }

        let tile_bit = 1u128 << hdr.tile_idx;
        if (seen_any_bitmap & tile_bit) != 0 {
            continue;
        }
        seen_any_bitmap |= tile_bit;
        tiles_received = tiles_received.saturating_add(1);
        num_tiles_expected = hdr.num_tiles;

        if (hdr.flags & TILE_FLAG_ERASURE_PARITY) != 0 {
            if pkt.len() < PARITY_ENCAP_OVERHEAD_BYTES || pkt.len() > OKTARA_DEFAULT_QUIC_TILE_MTU {
                return Err(OktaraError::WireHeader(WireError::BufferTooShort));
            }
            let k_sys = hdr.chan_start as u8;
            let p_cnt = (hdr.chan_count >> 8) as u8;
            let g_idx = (hdr.chan_count & 0xFF) as usize;
            if (1..=2).contains(&p_cnt) && g_idx < (p_cnt as usize) && k_sys >= 2 {
                k_data_known = Some(k_sys);
                p_parity_known = p_cnt;
                let body = &pkt[PARITY_ENCAP_OVERHEAD_BYTES..];
                if body.len() <= OKTARA_DEFAULT_QUIC_TILE_MTU {
                    parity_present[g_idx] = true;
                    parity_xor_len[g_idx] = u16::from_le_bytes([pkt[24], pkt[25]]);
                    parity_body_len[g_idx] = body.len();
                    parity_xor_buf[g_idx][..body.len()].copy_from_slice(body);
                }
            }
            continue;
        }

        // Systematic data tile: scatter immediately AND fold into even/odd parity accumulators (`0` allocs)!
        if pkt.len() <= OKTARA_DEFAULT_QUIC_TILE_MTU {
            let eo = (hdr.tile_idx as usize) & 1;
            data_even_odd_xor_len[eo] ^= pkt.len() as u16;
            if pkt.len() > data_even_odd_max_len[eo] {
                data_even_odd_max_len[eo] = pkt.len();
            }
            for (d, &s) in data_even_odd_xor_buf[eo][..pkt.len()]
                .iter_mut()
                .zip(pkt.iter())
            {
                *d ^= s;
            }
        }

        let corrected = scatter_single_data_tile(
            pkt,
            &hdr,
            shape,
            profile_opt.is_some(),
            enable_bn_compensation,
            out_tensor,
            &mut reconstructed_chan_mask,
        )?;
        fec_corrected_mask_bits += corrected;
        seen_data_bitmap |= tile_bit;
    }

    // Attempt 0-RTT cross-tile XOR erasure recovery for any parity group missing *exactly 1* systematic data tile!
    let mut erasure_recovered_tiles = 0u8;
    if let Some(k_sys) = k_data_known {
        let p_cnt = p_parity_known as usize;
        for g in 0..p_cnt {
            if !parity_present[g] {
                continue;
            }
            let mut missing_count = 0usize;
            let mut missing_idx = 0u8;
            let mut member = g as u8;
            while member < k_sys {
                if (seen_data_bitmap & (1u128 << member)) == 0 {
                    missing_count += 1;
                    missing_idx = member;
                }
                member = member.saturating_add(p_parity_known);
            }

            if missing_count == 1 {
                // Recover `len_missing` and exact wire bytes of `missing_idx` on stack!
                let rec_len = if p_cnt == 2 {
                    (parity_xor_len[g] ^ data_even_odd_xor_len[g]) as usize
                } else {
                    (parity_xor_len[0] ^ data_even_odd_xor_len[0] ^ data_even_odd_xor_len[1])
                        as usize
                };

                if (OktaraTileHeader::ENCODED_LEN..=parity_body_len[g]).contains(&rec_len)
                    && rec_len <= OKTARA_DEFAULT_QUIC_TILE_MTU
                {
                    let mut rec_pkt = [0u8; OKTARA_DEFAULT_QUIC_TILE_MTU];
                    for i in 0..rec_len {
                        let known_xor = if p_cnt == 2 {
                            data_even_odd_xor_buf[g][i]
                        } else {
                            data_even_odd_xor_buf[0][i] ^ data_even_odd_xor_buf[1][i]
                        };
                        rec_pkt[i] = parity_xor_buf[g][i] ^ known_xor;
                    }

                    // Validate recovered datagram via CRC-16 header + POPCNT check before scattering!
                    if let Ok(rec_hdr) = OktaraTileHeader::decode(&rec_pkt[..rec_len]) {
                        if rec_hdr.tile_idx == missing_idx
                            && (rec_hdr.flags & TILE_FLAG_ERASURE_PARITY) == 0
                        {
                            if let Ok(corr) = scatter_single_data_tile(
                                &rec_pkt[..rec_len],
                                &rec_hdr,
                                shape,
                                profile_opt.is_some(),
                                enable_bn_compensation,
                                out_tensor,
                                &mut reconstructed_chan_mask,
                            ) {
                                fec_corrected_mask_bits += corr;
                                seen_data_bitmap |= 1u128 << missing_idx;
                                erasure_recovered_tiles = erasure_recovered_tiles.saturating_add(1);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut channels_reconstructed = 0u16;
    for &b in &reconstructed_chan_mask[..c_total.div_ceil(8)] {
        channels_reconstructed += b.count_ones() as u16;
    }
    let channels_bn_compensated = if enable_bn_compensation {
        shape.channels.saturating_sub(channels_reconstructed)
    } else {
        0
    };

    let complete_frame = if let Some(k_sys) = k_data_known {
        let full_data_mask = if k_sys >= 128 {
            u128::MAX
        } else {
            (1u128 << k_sys) - 1
        };
        (seen_data_bitmap & full_data_mask) == full_data_mask
    } else {
        num_tiles_expected > 0 && tiles_received == num_tiles_expected
    };

    Ok(ReconstructReport {
        tiles_received,
        num_tiles_expected,
        erasure_recovered_tiles,
        channels_reconstructed,
        channels_bn_compensated,
        fec_corrected_mask_bits,
        complete_frame,
    })
}

#[inline]
fn scatter_single_data_tile(
    pkt: &[u8],
    hdr: &OktaraTileHeader,
    shape: TensorShape,
    has_registry_profile: bool,
    enable_bn_compensation: bool,
    out_tensor: &mut [u8],
    reconstructed_chan_mask: &mut [u8; MAX_TENSOR_CHANNELS / 8],
) -> Result<u32, OktaraError> {
    let c_total = shape.channels as usize;
    let bpc = shape.bytes_per_channel();
    let cs = hdr.chan_start as usize;
    let cc = hdr.chan_count as usize;
    if cs.saturating_add(cc) > c_total {
        return Err(OktaraError::ChannelRangeOutOfBounds {
            chan_start: hdr.chan_start,
            chan_count: hdr.chan_count,
            total_channels: shape.channels,
        });
    }

    let raw_mask_len = hdr.raw_mask_len();
    let prot_mask_len = hdr.protected_mask_wire_len();
    let payload_off = OktaraTileHeader::ENCODED_LEN + prot_mask_len;
    if pkt.len() < payload_off {
        return Err(OktaraError::WireHeader(WireError::BufferTooShort));
    }

    let mut local_mask = [0u8; MAX_TENSOR_CHANNELS / 8];
    let (tile_bn_fp16, corrected) = decode_protected_tile_mask(
        &pkt[OktaraTileHeader::ENCODED_LEN..payload_off],
        raw_mask_len,
        &mut local_mask[..raw_mask_len],
    )
    .map_err(OktaraError::WireHeader)?;

    let rem_bits = cc & 7;
    if rem_bits != 0 {
        local_mask[raw_mask_len - 1] &= (1u8 << rem_bits) - 1;
    }

    let mut popcnt_retained = 0usize;
    for &b in &local_mask[..raw_mask_len] {
        popcnt_retained += b.count_ones() as usize;
    }

    let payload = &pkt[payload_off..];
    let expected_payload_bytes = popcnt_retained * bpc;
    if payload.len() != expected_payload_bytes {
        return Err(OktaraError::PopcntPayloadMismatch {
            expected_bytes: expected_payload_bytes,
            actual_bytes: payload.len(),
        });
    }

    if enable_bn_compensation && !has_registry_profile && tile_bn_fp16 != 0 {
        let tile_bn_f32 = f16_bits_to_f32(tile_bn_fp16);
        for local_i in 0..cc {
            if (local_mask[local_i >> 3] & (1u8 << (local_i & 7))) == 0 {
                let global_c = cs + local_i;
                fill_channel_constant(
                    &mut out_tensor[global_c * bpc..(global_c + 1) * bpc],
                    shape.dtype,
                    tile_bn_f32,
                    tile_bn_fp16,
                );
            }
        }
    }

    let mut read_off = 0usize;
    for (byte_idx, &mask_byte) in local_mask[..raw_mask_len].iter().enumerate() {
        let mut bits = mask_byte;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let local_i = (byte_idx << 3) + bit;
            let global_c = cs + local_i;
            out_tensor[global_c * bpc..(global_c + 1) * bpc]
                .copy_from_slice(&payload[read_off..read_off + bpc]);
            reconstructed_chan_mask[global_c >> 3] |= 1u8 << (global_c & 7);
            read_off += bpc;
            bits &= bits - 1;
        }
    }

    Ok(corrected)
}

#[inline]
fn fill_channel_constant(dst: &mut [u8], dtype: TensorDtype, val_f32: f32, val_fp16: u16) {
    match dtype {
        TensorDtype::F16 => {
            let le = val_fp16.to_le_bytes();
            for pair in dst.chunks_exact_mut(2) {
                pair[0] = le[0];
                pair[1] = le[1];
            }
        }
        TensorDtype::F32 => {
            let le = val_f32.to_le_bytes();
            for word in dst.chunks_exact_mut(4) {
                word.copy_from_slice(&le);
            }
        }
    }
}
