//! Per-`task_id` first-order Taylor sensitivity and BatchNorm activation mean-shift registry.
//!
//! Closes two standalone `PithRoute` gaps:
//! 1. Holds per-model first-order Taylor gradient-activation weights
//!    $w_c = \mathbb{E}[|\sum_{h,w} z_{c,h,w} \partial\mathcal{L}/\partial z_{c,h,w}|]$ with a
//!    pre-sorted channel permutation so `>= 12 dB` Taylor pruning runs in `< 1 µs` without scanning
//!    payload bytes.
//! 2. Stores per-channel BatchNorm/LayerNorm activation expectations $\mu_{\text{BN},c}$ so pruned
//!    and dropped-tile channels are filled with unbiased expectations rather than zero-biasing the
//!    downstream split-DNN head.

use crate::fp16::f32_to_f16_bits;

/// Maximum supported channel dimension $C$ on the zero-allocation stack hot path.
pub const MAX_TENSOR_CHANNELS: usize = 1_024;
/// Maximum simultaneously registered split-AI task profiles in [`OktaraTaskRegistry`].
pub const MAX_REGISTERED_TASKS: usize = 16;

/// Canonical Split-ResNet-18 layer-3 cut (`[1, 256, 8, 8]` FP16 = `32 KiB`).
pub const TASK_SPLIT_RESNET18: u16 = 1;
/// Canonical Split-ViT-Tiny token-feature cut (`[1, 192, 8, 8]` FP16 = `24 KiB`).
pub const TASK_SPLIT_VIT_TINY: u16 = 2;
/// Canonical Split-YOLOv8n P3 detection neck cut (`[1, 128, 16, 16]` FP16 = `64 KiB`).
pub const TASK_SPLIT_YOLOV8N: u16 = 3;

/// Precomputed per-channel Taylor importance and BatchNorm mean profile for a split-AI task.
#[derive(Clone)]
pub struct TaskSemanticProfile {
    pub task_id: u16,
    pub num_channels: u16,
    /// First-order Taylor sensitivity weights $w_c > 0$ (`0..num_channels`).
    pub taylor_weights: [f32; MAX_TENSOR_CHANNELS],
    /// Channel indices `0..num_channels` pre-sorted in descending order of `taylor_weights`.
    pub taylor_rank_order: [u16; MAX_TENSOR_CHANNELS],
    /// Per-channel BatchNorm/activation expected value $\mu_{\text{BN},c}$ in `f32`.
    pub bn_means_f32: [f32; MAX_TENSOR_CHANNELS],
    /// Pre-encoded IEEE-754 `FP16` bit patterns of `bn_means_f32` (`u16` little-endian element value).
    pub bn_means_fp16: [u16; MAX_TENSOR_CHANNELS],
}

impl TaskSemanticProfile {
    /// Builds a validated [`TaskSemanticProfile`] with pre-sorted Taylor channel rankings.
    pub fn new(task_id: u16, weights: &[f32], bn_means: &[f32]) -> Option<Self> {
        let c = weights.len();
        if task_id == 0 || c == 0 || c > MAX_TENSOR_CHANNELS || bn_means.len() != c {
            return None;
        }

        let mut taylor_weights = [0.0f32; MAX_TENSOR_CHANNELS];
        let mut bn_means_f32 = [0.0f32; MAX_TENSOR_CHANNELS];
        let mut bn_means_fp16 = [0u16; MAX_TENSOR_CHANNELS];
        let mut ranked = Vec::with_capacity(c);

        for idx in 0..c {
            let w = if weights[idx].is_finite() && weights[idx] > 0.0 {
                weights[idx]
            } else {
                1e-6
            };
            let m = if bn_means[idx].is_finite() {
                bn_means[idx]
            } else {
                0.0
            };
            taylor_weights[idx] = w;
            bn_means_f32[idx] = m;
            bn_means_fp16[idx] = f32_to_f16_bits(m);
            ranked.push((w, idx as u16));
        }

        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut taylor_rank_order = [0u16; MAX_TENSOR_CHANNELS];
        for (pos, &(_, ch)) in ranked.iter().enumerate() {
            taylor_rank_order[pos] = ch;
        }

        Some(Self {
            task_id,
            num_channels: c as u16,
            taylor_weights,
            taylor_rank_order,
            bn_means_f32,
            bn_means_fp16,
        })
    }
}

/// Fixed-capacity zero-allocation lookup table of registered split-AI task profiles.
#[derive(Clone, Default)]
pub struct OktaraTaskRegistry {
    entries: Vec<TaskSemanticProfile>,
}

impl OktaraTaskRegistry {
    /// Creates an empty [`OktaraTaskRegistry`] with capacity `MAX_REGISTERED_TASKS`.
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(MAX_REGISTERED_TASKS),
        }
    }

    /// Creates a registry pre-populated with *synthetic* profiles (formulas, not measured from models) for `Split-ResNet-18` (`task_id=1`),
    /// `Split-ViT-Tiny` (`task_id=2`), and `Split-YOLOv8n` (`task_id=3`).
    pub fn with_canonical_split_models() -> Self {
        let mut reg = Self::new();
        reg.register_synthetic_profile(TASK_SPLIT_RESNET18, 256, 0.35);
        reg.register_synthetic_profile(TASK_SPLIT_VIT_TINY, 192, 0.12);
        reg.register_synthetic_profile(TASK_SPLIT_YOLOV8N, 128, 0.28);
        reg
    }

    /// Registers or replaces a [`TaskSemanticProfile`] (called at setup / `Collima` calibration time).
    pub fn register(&mut self, profile: TaskSemanticProfile) -> bool {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|p| p.task_id == profile.task_id)
        {
            *existing = profile;
            return true;
        }
        if self.entries.len() >= MAX_REGISTERED_TASKS {
            return false;
        }
        self.entries.push(profile);
        true
    }

    /// Deterministic calibration helper generating realistic power-law Taylor channel importance
    /// and non-zero post-ReLU/GELU BatchNorm channel expectations.
    pub fn register_synthetic_profile(&mut self, task_id: u16, channels: u16, base_bn_mean: f32) {
        let c = channels as usize;
        let mut weights = vec![0.0f32; c];
        let mut means = vec![0.0f32; c];
        for i in 0..c {
            // Deterministic permutation + power-law decay mimicking empirical ResNet/ViT Fisher spectra
            let perm = ((i * 73 + 19) % c) as f32;
            weights[i] = 1.0 / (1.0 + 0.045 * perm);
            let osc = (((i * 37 + 11) % 29) as f32 - 14.0) / 28.0;
            means[i] = base_bn_mean + 0.22 * osc;
        }
        if let Some(profile) = TaskSemanticProfile::new(task_id, &weights, &means) {
            let _ = self.register(profile);
        }
    }

    /// Zero-allocation hot-path lookup matching `(task_id, num_channels)`.
    #[inline]
    pub fn get(&self, task_id: u16, num_channels: u16) -> Option<&TaskSemanticProfile> {
        self.entries
            .iter()
            .find(|p| p.task_id == task_id && p.num_channels == num_channels)
    }
}
