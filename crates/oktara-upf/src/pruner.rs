//! Predictive TBS-atomic hybrid L2 / first-order Taylor semantic channel pruner.
//!
//! Automatically switches across three operating regimes read wait-free from `ZevrikLinkState`
//! and `ApsidalReflexGrant`:
//! 1. **`PreBlockageAggressive` (`policy = 3`)**: Triggered proactively when `Kovara` forecasts
//!    imminent 3D Fresnel occlusion ($\tau_{\text{TTA}} \le 120\text{ ms}$, $P_{\text{NLoS}} \ge 0.43$).
//!    Scores channels by joint Pareto importance $w_c \cdot (\|\mathbf{Z}_c\|_2^2 + \epsilon)$ and
//!    pre-shrinks payload before the 15–25 dB NLoS SINR cliff arrives.
//! 2. **`L2Magnitude` (`policy = 1`, SINR `< 12.0 dB`)**: Ranks channels by live per-frame L2 energy
//!    using the 128 KiB FP16 lookup table (`0` heap allocations).
//! 3. **`TaylorSensitivity` (`policy = 2`, SINR `>= 12.0 dB`)**: Bypasses payload scanning altogether
//!    and marks top-$k$ channels directly from [`TaskSemanticProfile::taylor_rank_order`] in `< 1 µs`.

use zevrik_fabric::{
    ApsidalReflexGrant, ZevrikLinkState, LINK_FLAG_NLOS_WARNING, OKTARA_POLICY_L2_MAGNITUDE,
    OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE, OKTARA_POLICY_TAYLOR_SENSITIVITY,
};

use crate::fp16::{channel_l2_energy_fp16, channel_l2_energy_fp32, warm_fp16_lut};
use crate::registry::{OktaraTaskRegistry, MAX_TENSOR_CHANNELS};

/// Element wire dtype inside `[1, C, H, W]` split-AI feature tensors.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    F32 = 0,
    F16 = 1,
}

impl TensorDtype {
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    #[inline]
    pub const fn from_wire(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            _ => None,
        }
    }
}

/// `[1, C, H, W]` NCHW split-AI latent tensor geometry (`C <= 1024`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorShape {
    pub channels: u16,
    pub height: u16,
    pub width: u16,
    pub dtype: TensorDtype,
}

impl TensorShape {
    /// Canonical `Split-ResNet-18` layer-3 tensor: `[1, 256, 8, 8]` FP16 (`32,768 B`, `128 B/chan`).
    #[inline]
    pub const fn split_resnet18_fp16() -> Self {
        Self {
            channels: 256,
            height: 8,
            width: 8,
            dtype: TensorDtype::F16,
        }
    }

    /// Canonical `Split-ViT-Tiny` token-channel tensor: `[1, 192, 8, 8]` FP16 (`24,576 B`, `128 B/chan`).
    #[inline]
    pub const fn split_vit_tiny_fp16() -> Self {
        Self {
            channels: 192,
            height: 8,
            width: 8,
            dtype: TensorDtype::F16,
        }
    }

    /// Canonical `Split-YOLOv8n` P3 neck tensor: `[1, 128, 16, 16]` FP16 (`65,536 B`, `512 B/chan`).
    #[inline]
    pub const fn split_yolov8n_fp16() -> Self {
        Self {
            channels: 128,
            height: 16,
            width: 16,
            dtype: TensorDtype::F16,
        }
    }

    #[inline]
    pub const fn elements_per_channel(&self) -> usize {
        (self.height as usize) * (self.width as usize)
    }

    #[inline]
    pub const fn bytes_per_channel(&self) -> usize {
        self.elements_per_channel() * self.dtype.elem_bytes()
    }

    #[inline]
    pub const fn total_bytes(&self) -> usize {
        (self.channels as usize) * self.bytes_per_channel()
    }
}

/// Active semantic pruning regime chosen for a tensor frame.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OktaraPruningRegime {
    L2Magnitude = OKTARA_POLICY_L2_MAGNITUDE,
    TaylorSensitivity = OKTARA_POLICY_TAYLOR_SENSITIVITY,
    PreBlockageAggressive = OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE,
}

/// Output of the zero-allocation channel selection stage prior to MTU sub-tensor tiling.
#[derive(Debug, Clone, Copy)]
pub struct OktaraPrunePlan {
    pub regime: OktaraPruningRegime,
    pub total_channels: u16,
    pub retained_channels: u16,
    pub tbs_budget_bytes: u32,
    pub target_pruning_bps: u16,
    pub actual_pruning_bps: u16,
    /// Bitset over `0..total_channels` (`bit (c & 7)` of `global_mask[c >> 3]` == `1` iff retained).
    pub global_mask: [u8; MAX_TENSOR_CHANNELS / 8],
    /// Channels ordered from highest to lowest importance (`0..total_channels`) so the MTU tiler
    /// can drop marginal lowest-importance channels in `O(1)` if tile header boundaries exceed `TBS`.
    pub importance_order: [u16; MAX_TENSOR_CHANNELS],
}

impl OktaraPrunePlan {
    #[inline]
    pub const fn is_retained(&self, ch: usize) -> bool {
        (self.global_mask[ch >> 3] & (1u8 << (ch & 7))) != 0
    }

    #[inline]
    pub fn drop_channel(&mut self, ch: usize) {
        let mask_bit = 1u8 << (ch & 7);
        if (self.global_mask[ch >> 3] & mask_bit) != 0 {
            self.global_mask[ch >> 3] &= !mask_bit;
            self.retained_channels = self.retained_channels.saturating_sub(1);
            let dropped = self.total_channels.saturating_sub(self.retained_channels) as u32;
            self.actual_pruning_bps =
                ((dropped * 10_000) / (self.total_channels.max(1) as u32)) as u16;
        }
    }
}

/// Computes the optimal channel selection plan and global bitmask on stack (`0` heap allocations).
#[allow(clippy::too_many_arguments)]
pub fn plan_tbs_atomic_pruning(
    tensor_bytes: &[u8],
    shape: TensorShape,
    task_id: u16,
    state: &ZevrikLinkState,
    grant: Option<&ApsidalReflexGrant>,
    registry: Option<&OktaraTaskRegistry>,
    max_tile_bytes: usize,
    scores_scratch: &mut [(f32, u16); MAX_TENSOR_CHANNELS],
) -> Option<OktaraPrunePlan> {
    let c = shape.channels as usize;
    let bpc = shape.bytes_per_channel();
    if c == 0 || c > MAX_TENSOR_CHANNELS || bpc == 0 || tensor_bytes.len() < shape.total_bytes() {
        return None;
    }

    // 1. Determine operating regime from predictive Fresnel TTA, Apsidal grant, and `< 12 dB` / `>= 12 dB` crossover
    let imminent_fresnel =
        state.is_imminent_blockage(120, 14_000) || (state.flags & LINK_FLAG_NLOS_WARNING) != 0;

    let grant_policy = grant.map(|g| g.oktara_policy_id);
    let regime = if imminent_fresnel || grant_policy == Some(OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE)
    {
        OktaraPruningRegime::PreBlockageAggressive
    } else if state.rbir_sinr_centidb < 1_200 || grant_policy == Some(OKTARA_POLICY_L2_MAGNITUDE) {
        OktaraPruningRegime::L2Magnitude
    } else {
        OktaraPruningRegime::TaylorSensitivity
    };

    // 2. Determine physical 3GPP TBS byte ceiling & minimum semantic pruning floor
    let raw_tbs = match grant {
        Some(g) if g.granted_tbs_bytes > 0 => g.granted_tbs_bytes,
        _ if state.next_tbs_bytes > 0 => state.next_tbs_bytes,
        _ => (shape.total_bytes() + 4_096) as u32,
    };

    let target_pruning_bps = match grant {
        Some(g) => g.target_pruning_bps.min(9_500),
        None => match regime {
            OktaraPruningRegime::PreBlockageAggressive => 6_800,
            OktaraPruningRegime::L2Magnitude => {
                // Smooth SINR-adaptive floor for `< 12 dB` when running standalone without Apsidal grant
                let deficit_centidb = (1_200 - state.rbir_sinr_centidb).clamp(0, 1_800) as u32;
                (1_500 + (deficit_centidb * 7_000) / 1_800).min(9_000) as u16
            }
            OktaraPruningRegime::TaylorSensitivity => 500,
        },
    };

    // Estimate per-tile framing overhead (`24B` header + `~28B` TMR-FEC mask = `~52B` per tile)
    let usable_tile_payload = max_tile_bytes.saturating_sub(64).max(bpc);
    let max_chans_per_tile = (usable_tile_payload / bpc).max(1);
    let per_chan_effective_bytes = bpc + (56usize).div_ceil(max_chans_per_tile);

    let max_by_tbs = (raw_tbs as usize) / per_chan_effective_bytes;
    let max_by_policy = ((c as u32) * (10_000u32.saturating_sub(target_pruning_bps as u32)))
        .div_ceil(10_000) as usize;

    let mut k_keep = max_by_tbs.min(max_by_policy).min(c);
    // Always retain at least 1 channel whenever `raw_tbs` can carry a single 1-channel tile (`24 + 7 + bpc`).
    if k_keep == 0 && (raw_tbs as usize) >= (31 + bpc) {
        k_keep = 1;
    }

    let profile_opt = registry.and_then(|r| r.get(task_id, shape.channels));
    let mut global_mask = [0u8; MAX_TENSOR_CHANNELS / 8];
    let mut importance_order = [0u16; MAX_TENSOR_CHANNELS];

    // 3. Zero-allocation top-k channel ranking
    if regime == OktaraPruningRegime::TaylorSensitivity {
        if let Some(profile) = profile_opt {
            // Fast path (`>= 12 dB`): O(C) zero-scan ranking directly from pre-sorted Taylor sensitivity!
            importance_order[..c].copy_from_slice(&profile.taylor_rank_order[..c]);
            for &ch_u16 in &importance_order[..k_keep] {
                let ch = ch_u16 as usize;
                global_mask[ch >> 3] |= 1u8 << (ch & 7);
            }
            let dropped = (c - k_keep) as u32;
            return Some(OktaraPrunePlan {
                regime,
                total_channels: shape.channels,
                retained_channels: k_keep as u16,
                tbs_budget_bytes: raw_tbs,
                target_pruning_bps,
                actual_pruning_bps: ((dropped * 10_000) / (c as u32)) as u16,
                global_mask,
                importance_order,
            });
        }
    }

    // L2 Magnitude (`< 12 dB`) or Joint Pareto Pre-Blockage Reflex (`w_c * ||Z_c||_2^2`)
    let lut = warm_fp16_lut();
    for (ch, slot) in scores_scratch[..c].iter_mut().enumerate() {
        let slice = &tensor_bytes[ch * bpc..(ch + 1) * bpc];
        let l2 = match shape.dtype {
            TensorDtype::F16 => channel_l2_energy_fp16(slice, lut),
            TensorDtype::F32 => channel_l2_energy_fp32(slice),
        };
        let score = match (regime, profile_opt) {
            (OktaraPruningRegime::PreBlockageAggressive, Some(p)) => {
                p.taylor_weights[ch] * (l2 + 1e-6)
            }
            (_, Some(p)) if regime == OktaraPruningRegime::L2Magnitude => {
                // Blend 85% live channel L2 energy with 15% task prior so dead noise channels never win
                l2 * (0.85 + 0.15 * p.taylor_weights[ch])
            }
            _ => l2,
        };
        *slot = (score, ch as u16);
    }

    // Partition top-`k_keep` in O(C) average time on stack, then sort only the top-`k_keep` tail so
    // `importance_order[k_keep - 1]` is deterministically the marginal channel if byte-trimming is needed.
    if k_keep > 0 && k_keep < c {
        scores_scratch[..c].select_nth_unstable_by(k_keep - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
    }
    if k_keep > 1 {
        scores_scratch[..k_keep]
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    }

    for (idx, &(_, ch_u16)) in scores_scratch[..c].iter().enumerate() {
        importance_order[idx] = ch_u16;
        if idx < k_keep {
            let ch = ch_u16 as usize;
            global_mask[ch >> 3] |= 1u8 << (ch & 7);
        }
    }

    let dropped = (c - k_keep) as u32;
    Some(OktaraPrunePlan {
        regime,
        total_channels: shape.channels,
        retained_channels: k_keep as u16,
        tbs_budget_bytes: raw_tbs,
        target_pruning_bps,
        actual_pruning_bps: ((dropped * 10_000) / (c as u32)) as u16,
        global_mask,
        importance_order,
    })
}
