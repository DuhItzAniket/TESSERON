//! Zero-allocation MTU-safe sub-tensor channel tiler, Rate-1/3 TMR-FEC bitmask protector,
//! and hardware `POPCNT` + BatchNorm mean-shift tensor reconstructor.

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

/// Maximum sub-tensor tiles per frame inside pre-allocated [`OktaraScratchWorkspace`].
pub const MAX_TILES_PER_FRAME: usize = 128;

/// Flag stamped into [`OktaraTileHeader::flags`] indicating BatchNorm mean-shift metadata is active.
pub const TILE_FLAG_BN_COMPENSATED: u8 = 0x01;
/// Flag stamped into [`OktaraTileHeader::flags`] indicating proactive Fresnel pre-blockage reflex.
pub const TILE_FLAG_PRE_BLOCKAGE: u8 = 0x02;

/// Errors returned by `Oktara` tiling, FEC bitmask decoding, reconstruction, and QUIC transport.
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
            scores_scratch: Box::new([(0.0f32, 0u16); MAX_TENSOR_CHANNELS]),
        }
    }

    /// Number of populated wire tiles from the most recent `prune_and_tile_*` call.
    #[inline]
    pub const fn num_tiles(&self) -> usize {
        self.num_tiles as usize
    }

    /// Zero-copy slice into the `idx`-th encoded QUIC RFC 9221 wire datagram (`<= max_tile_bytes`).
    #[inline]
    pub fn tile_bytes(&self, idx: usize) -> &[u8] {
        let len = self.tile_lens[idx] as usize;
        &self.tiles[idx][..len]
    }
}

/// Prunes `tensor_bytes` according to `ZevrikLinkState` / `ApsidalReflexGrant` and packs the sparse
/// channels into MTU-safe (`<= max_tile_bytes`), TMR-FEC protected [`OktaraTileHeader`] datagrams
/// while strictly guaranteeing `total_wire_bytes <= tbs_budget_bytes` (`0` heap allocations!).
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
    // Minimum 1-channel tile: 24B header + (3*1 + 4 = 7B) TMR mask + 1 channel (`31 + bpc` bytes)
    let min_tile_bytes = OktaraTileHeader::ENCODED_LEN + 7 + bpc;
    if tile_cap < min_tile_bytes {
        return Err(OktaraError::TileMtuTooSmall {
            max_tile_bytes: tile_cap,
            min_required_bytes: min_tile_bytes,
        });
    }

    let mut plan = plan_tbs_atomic_pruning(
        tensor_bytes,
        shape,
        task_id,
        state,
        grant,
        registry,
        tile_cap,
        &mut workspace.scores_scratch,
    )
    .ok_or(OktaraError::InvalidTensorGeometry)?;

    if plan.retained_channels == 0 {
        return Err(OktaraError::TbsTooSmallForSingleChannel {
            tbs_bytes: plan.tbs_budget_bytes,
            min_tile_bytes,
        });
    }

    // Iteratively pack greedy contiguous sub-tensor tiles; if exact discrete tile headers push
    // `total_wire_bytes` slightly above `tbs_budget_bytes`, drop the lowest-importance retained
    // channel in O(1) until `total_wire_bytes <= tbs_budget_bytes` holds to the exact byte!
    loop {
        let (num_tiles, total_wire_bytes, max_single_tile) = pack_plan_into_workspace(
            tensor_bytes,
            shape,
            session_id,
            frame_seq,
            task_id,
            &plan,
            registry,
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
                num_tiles,
                total_wire_bytes,
                tbs_budget_bytes: plan.tbs_budget_bytes,
                max_single_tile_bytes: max_single_tile,
                actual_pruning_bps: plan.actual_pruning_bps,
            });
        }

        // Trim marginal lowest-ranked retained channel (`importance_order[retained - 1]`) and re-pack
        let marginal_idx = (plan.retained_channels as usize) - 1;
        let ch_to_drop = plan.importance_order[marginal_idx] as usize;
        plan.drop_channel(ch_to_drop);
    }
}

/// Zero-copy cross-layer pipeline: reads live `ZevrikLinkState` from `ZevrikStateTable`, borrows the
/// raw `[1, C, H, W]` tensor slab directly from `ZevrikArena`, and produces MTU-safe QUIC tiles in
/// `workspace` with **`0` heap allocations**.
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
fn pack_plan_into_workspace(
    tensor_bytes: &[u8],
    shape: TensorShape,
    session_id: u64,
    frame_seq: u32,
    task_id: u16,
    plan: &OktaraPrunePlan,
    registry: Option<&OktaraTaskRegistry>,
    tile_cap: usize,
    workspace: &mut OktaraScratchWorkspace,
) -> Result<(u8, u32, u16), OktaraError> {
    let c_total = shape.channels as usize;
    let bpc = shape.bytes_per_channel();
    let profile_opt = registry.and_then(|r| r.get(task_id, shape.channels));

    // Pass 1: Determine exact `(chan_start, chan_count, retained_count)` ranges on stack so every
    // header carries the final `num_tiles` count in a single write pass.
    let mut ranges = [(0u16, 0u16, 0u16); MAX_TILES_PER_FRAME];
    let mut num_tiles = 0usize;
    let mut cursor = 0usize;

    while cursor < c_total {
        if num_tiles >= MAX_TILES_PER_FRAME {
            return Err(OktaraError::TooManyTilesRequired {
                required: num_tiles + 1,
                capacity: MAX_TILES_PER_FRAME,
            });
        }
        let start = cursor;
        let mut count = 0usize;
        let mut retained = 0usize;

        while cursor < c_total {
            let next_count = count + 1;
            let next_retained = retained + usize::from(plan.is_retained(cursor));
            let raw_mask_len = next_count.div_ceil(8);
            let prot_mask_len = 3 * raw_mask_len + 4;
            let wire_needed = OktaraTileHeader::ENCODED_LEN + prot_mask_len + next_retained * bpc;

            if wire_needed > tile_cap {
                break;
            }
            count = next_count;
            retained = next_retained;
            cursor += 1;
        }

        ranges[num_tiles] = (start as u16, count as u16, retained as u16);
        num_tiles += 1;
    }

    let mut flags = TILE_FLAG_BN_COMPENSATED;
    if plan.regime == OktaraPruningRegime::PreBlockageAggressive {
        flags |= TILE_FLAG_PRE_BLOCKAGE;
    }

    // Pass 2: Serialize 24B `OktaraTileHeader` + Rate-1/3 TMR-FEC bitmask + retained channel slices
    let mut total_wire_bytes = 0u32;
    let mut max_single_tile = 0u16;

    for (tile_idx, &(chan_start, chan_count, _retained_cnt)) in
        ranges[..num_tiles].iter().enumerate()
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
            flags,
            dtype: shape.dtype as u8,
            session_id,
            frame_seq,
            task_id,
            tile_idx: tile_idx as u8,
            num_tiles: num_tiles as u8,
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

    workspace.num_tiles = num_tiles as u8;
    Ok((num_tiles as u8, total_wire_bytes, max_single_tile))
}

/// Reconstructs a dense `[1, C, H, W]` tensor into `out_tensor` from an arbitrary subset/ordering
/// of received QUIC RFC 9221 tile datagrams using hardware `POPCNT` bit-scanning, Rate-1/3 TMR
/// majority-vote bitmask FEC, and BatchNorm mean-shift compensation (`0` heap allocations!).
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

    // 1. Pre-fill tensor buffer: use exact per-channel BatchNorm expected activation means when
    //    compensation is enabled (preserving unbiased E[Z_c] across both pruned & lost-tile channels!),
    //    or zero-fill for uncompensated baseline comparisons.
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

    let mut seen_tile_bitmap = 0u128;
    let mut tiles_received = 0u8;
    let mut num_tiles_expected = 0u8;
    let mut reconstructed_chan_mask = [0u8; MAX_TENSOR_CHANNELS / 8];
    let mut fec_corrected_mask_bits = 0u32;

    // 2. Scatter received tiles independently (order-invariant, zero HoL dependency across tiles!)
    for tile_ref in tiles {
        let pkt = tile_ref.as_ref();
        let hdr = OktaraTileHeader::decode(pkt).map_err(OktaraError::WireHeader)?;
        if hdr.tile_idx >= MAX_TILES_PER_FRAME as u8 {
            return Err(OktaraError::WireHeader(WireError::InvalidTileGeometry));
        }

        let tile_bit = 1u128 << hdr.tile_idx;
        if (seen_tile_bitmap & tile_bit) != 0 {
            continue; // Duplicate datagram guard
        }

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
        fec_corrected_mask_bits += corrected;

        // Mask off any trailing unused bits in the final mask byte, then verify exact POPCNT match!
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

        // If task wasn't in local registry, apply wire-transmitted tile BN mean to pruned channels
        if enable_bn_compensation && profile_opt.is_none() && tile_bn_fp16 != 0 {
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

        // Hardware bit-scan (`trailing_zeros`) scatter of retained channels into dense NCHW tensor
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

        seen_tile_bitmap |= tile_bit;
        tiles_received = tiles_received.saturating_add(1);
        num_tiles_expected = hdr.num_tiles;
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

    Ok(ReconstructReport {
        tiles_received,
        num_tiles_expected,
        channels_reconstructed,
        channels_bn_compensated,
        fec_corrected_mask_bits,
        complete_frame: num_tiles_expected > 0 && tiles_received == num_tiles_expected,
    })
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
