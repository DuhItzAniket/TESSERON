//! Integral-image $O(1)$ 2D Guard/Training-Cell CA-CFAR multi-target detector with 2D parabolic
//! sub-bin peak interpolation and zero-allocation `DopplerNetV2` local patch classifier.

#![forbid(unsafe_code)]

use crate::frames::{DelayDopplerMap, TargetClass, NUM_DOPPLER_BINS, NUM_RANGE_BINS};

/// Maximum multi-target peaks extracted per cell per CPI (`0` heap allocations).
pub const MAX_PEAKS_PER_CELL: usize = 8;

/// Configuration for [`Cfar2dSubBinDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cfar2dConfig {
    /// Half-width of guard region around Cell Under Test (`CUT`) along Doppler (`default: 1`).
    pub guard_doppler: usize,
    /// Half-width of guard region around `CUT` along Range (`default: 1`).
    pub guard_range: usize,
    /// Additional training cells beyond guard region along Doppler (`default: 3`).
    pub train_doppler: usize,
    /// Additional training cells beyond guard region along Range (`default: 4`).
    pub train_range: usize,
    /// Minimum peak-over-local-noise-floor threshold in `dB` (`default: 11.5 dB`).
    pub threshold_db: f32,
}

impl Default for Cfar2dConfig {
    fn default() -> Self {
        // A 2D Hann-windowed pulse mainlobe spans ±2 bins (`5x5` null-to-null); setting guard
        // half-widths to `(2, 2)` prevents target mainlobe energy from contaminating training cells.
        Self {
            guard_doppler: 2,
            guard_range: 2,
            train_doppler: 4,
            train_range: 5,
            threshold_db: 11.5,
        }
    }
}

/// Single sub-bin interpolated radar detection from one gNB cell (`Copy`, `0` heap pointers).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellRadarObservation {
    pub cell_id: u16,
    pub cpi_idx: u32,
    pub peak_doppler_bin: usize,
    pub peak_range_bin: usize,
    /// Sub-bin interpolated slant range from this cell's gNB (`m`).
    pub slant_range_m: f32,
    /// Sub-bin interpolated monostatic radial velocity toward/away from this gNB (`m/s`).
    pub radial_velocity_mps: f32,
    /// Local post-CFAR signal-to-clutter-plus-noise ratio (`dB`).
    pub local_sinr_db: f32,
    /// Semantic target class predicted by [`SensingClassifier`] (`DopplerNetV2`).
    pub target_class: TargetClass,
    /// Softmax classification confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    pub t_ingress_ns: u64,
}

/// Fixed-capacity stack/struct output list holding up to [`MAX_PEAKS_PER_CELL`] detections (`0` allocs).
#[derive(Debug, Clone, Copy)]
pub struct CellObservationBatch {
    pub items: [CellRadarObservation; MAX_PEAKS_PER_CELL],
    pub len: usize,
}

impl Default for CellObservationBatch {
    fn default() -> Self {
        Self {
            items: [CellRadarObservation {
                cell_id: 0,
                cpi_idx: 0,
                peak_doppler_bin: 0,
                peak_range_bin: 0,
                slant_range_m: 0.0,
                radial_velocity_mps: 0.0,
                local_sinr_db: 0.0,
                target_class: TargetClass::Clutter,
                confidence: 0.0,
                t_ingress_ns: 0,
            }; MAX_PEAKS_PER_CELL],
            len: 0,
        }
    }
}

impl CellObservationBatch {
    #[inline]
    pub fn as_slice(&self) -> &[CellRadarObservation] {
        &self.items[..self.len]
    }
}

/// Extensible zero-allocation classifier trait over a detected Range-Doppler peak.
pub trait SensingClassifier: Send {
    fn classify_peak(
        &self,
        map: &DelayDopplerMap,
        d_bin: usize,
        r_bin: usize,
        local_sinr_db: f32,
        radial_vel_mps: f32,
    ) -> (TargetClass, f32);
}

/// Zero-allocation `5x5` local Range-Doppler ROI + kinematic micro-network (`29 -> 24 -> 4`).
///
/// Replaces `GlintSDF`'s range-collapsing `ReduceMax`/`ReduceMean` MLP by preserving local 2D
/// range-extent and micro-Doppler spread around each sub-bin peak, while supporting binary weight
/// imports from PyTorch/Sionna 2.2.1 (`load_weights_le_f32`).
pub struct DopplerNetV2 {
    w1: [[f32; 29]; 24],
    b1: [f32; 24],
    w2: [[f32; 24]; 4],
    b2: [f32; 4],
}

impl Default for DopplerNetV2 {
    fn default() -> Self {
        Self::new_physics_calibrated()
    }
}

impl DopplerNetV2 {
    /// Hand-written (untrained) starting weights meant to separate `[Clutter, Pedestrian, Vehicle, Uav]`
    /// from local `5x5` Range-Doppler contrast, kinematic speed, range extent, and rotor micro-Doppler spread.
    pub fn new_physics_calibrated() -> Self {
        let mut w1 = [[0.0f32; 29]; 24];
        let mut b1 = [0.0f32; 24];
        let mut w2 = [[0.0f32; 24]; 4];
        let b2 = [-1.5f32, 0.2, 0.2, 0.1];

        // Feature indices inside the 29-dim input vector:
        // [0..25]: normalized 5x5 local patch contrast `(patch_db - peak_db + 30) / 30` in `[0, 1]` (center = 12)
        // [25]: `sinr_norm = clamp(local_sinr_db / 30.0, 0.0, 1.5)`
        // [26]: `speed_norm = clamp(|v_rad_mps| / 25.0, 0.0, 1.5)`
        // [27]: `range_extent` (mean energy along range neighbors `[11, 13]` — high for extended VehicleRCS)
        // [28]: `doppler_spread` (mean energy along outer Doppler sidelobes `[2, 7, 17, 22]` — high for UAV rotor modulation)

        // Neuron group 0..6: Low-SINR / diffuse stationary clutter detector
        for h in 0..6 {
            w1[h][25] = -2.2;
            w1[h][26] = -2.5;
            b1[h] = 1.1;
            w2[0][h] = 1.4;
        }
        // Neuron group 6..12: Pedestrian detector (`0.5 .. 4.2 m/s`, compact point scatterer)
        for h in 6..12 {
            w1[h][12] = 0.8;
            w1[h][25] = 1.2;
            w1[h][26] = -2.4; // Penalizes high speed (> 5 m/s)
            w1[h][27] = -0.9; // Compact range profile
            w1[h][28] = -0.9;
            b1[h] = 0.45;
            w2[1][h] = 1.35;
        }
        // Neuron group 12..18: Ground Vehicle detector (`4.5 .. 22 m/s` or extended range RCS scatterer)
        for h in 12..18 {
            w1[h][25] = 1.1;
            w1[h][26] = 2.4;
            w1[h][27] = 1.6;
            w1[h][28] = -1.1;
            b1[h] = -0.55;
            w2[2][h] = 1.45;
        }
        // Neuron group 18..24: UAV detector (high radial velocity OR distinct rotor micro-Doppler spread `[28]`)
        for h in 18..24 {
            w1[h][25] = 1.0;
            w1[h][26] = 2.9;
            w1[h][28] = 2.6;
            b1[h] = -1.25;
            w2[3][h] = 1.55;
        }

        Self { w1, b1, w2, b2 }
    }

    /// Loads custom PyTorch-trained `DopplerNetV2` float32 weights (`(24*29 + 24 + 4*24 + 4) = 820` floats = `3,280` bytes).
    pub fn from_le_weight_bytes(bytes: &[u8]) -> Option<Self> {
        const EXPECTED_FLOATS: usize = 24 * 29 + 24 + 4 * 24 + 4;
        if bytes.len() != EXPECTED_FLOATS * 4 {
            return None;
        }
        let mut cursor = 0usize;
        let mut next_f32 = || -> f32 {
            let v = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            cursor += 4;
            v
        };

        let mut net = Self {
            w1: [[0.0; 29]; 24],
            b1: [0.0; 24],
            w2: [[0.0; 24]; 4],
            b2: [0.0; 4],
        };
        for row in &mut net.w1 {
            for val in row {
                *val = next_f32();
            }
        }
        for val in &mut net.b1 {
            *val = next_f32();
        }
        for row in &mut net.w2 {
            for val in row {
                *val = next_f32();
            }
        }
        for val in &mut net.b2 {
            *val = next_f32();
        }
        Some(net)
    }
}

impl SensingClassifier for DopplerNetV2 {
    #[inline]
    fn classify_peak(
        &self,
        map: &DelayDopplerMap,
        d_bin: usize,
        r_bin: usize,
        local_sinr_db: f32,
        radial_vel_mps: f32,
    ) -> (TargetClass, f32) {
        let peak_db = map.power_db[d_bin][r_bin];
        let mut feat = [0.0f32; 29];

        let mut idx = 0usize;
        for dd in -2isize..=2 {
            let d = ((d_bin as isize + dd).rem_euclid(NUM_DOPPLER_BINS as isize)) as usize;
            for dr in -2isize..=2 {
                let r = (r_bin as isize + dr).clamp(0, (NUM_RANGE_BINS - 1) as isize) as usize;
                feat[idx] = ((map.power_db[d][r] - peak_db + 30.0) / 30.0).clamp(0.0, 1.0);
                idx += 1;
            }
        }

        feat[25] = (local_sinr_db / 30.0).clamp(0.0, 1.5);
        feat[26] = (radial_vel_mps.abs() / 25.0).clamp(0.0, 1.5);
        feat[27] = 0.5 * (feat[11] + feat[13]); // Immediate range-bin spread
        feat[28] = 0.25 * (feat[2] + feat[7] + feat[17] + feat[22]); // Slow-time micro-Doppler spread

        let mut h = [0.0f32; 24];
        for i in 0..24 {
            let mut acc = self.b1[i];
            for j in 0..29 {
                acc = self.w1[i][j].mul_add(feat[j], acc);
            }
            h[i] = acc.max(0.0);
        }

        let mut logits = self.b2;
        for c in 0..4 {
            let mut acc = logits[c];
            for i in 0..24 {
                acc = self.w2[c][i].mul_add(h[i], acc);
            }
            logits[c] = acc;
        }

        // Numerically stable 4-class softmax (`0` allocations).
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; 4];
        let mut sum_exp = 0.0f32;
        for c in 0..4 {
            exps[c] = (logits[c] - max_l).exp();
            sum_exp += exps[c];
        }

        let mut best_c = 0usize;
        let mut best_p = exps[0] / sum_exp;
        for (c, &e) in exps.iter().enumerate().skip(1) {
            let p = e / sum_exp;
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }

        (TargetClass::from_u8(best_c as u8), best_p)
    }
}

/// Zero-allocation 2D Integral-Image CA-CFAR + 2D Parabolic Sub-Bin Multi-Target Detector.
pub struct Cfar2dSubBinDetector {
    cfg: Cfar2dConfig,
    /// Pre-allocated `(32+1) x (64+1)` summed-area table in linear power (`f64` avoids catastrophic cancellation).
    sat: [[f64; NUM_RANGE_BINS + 1]; NUM_DOPPLER_BINS + 1],
}

impl Cfar2dSubBinDetector {
    pub const fn new(cfg: Cfar2dConfig) -> Self {
        Self {
            cfg,
            sat: [[0.0f64; NUM_RANGE_BINS + 1]; NUM_DOPPLER_BINS + 1],
        }
    }

    /// Runs $O(1)$-per-bin 2D guard/training CA-CFAR, `3x3` local NMS, parabolic sub-bin peak
    /// refinement, and [`SensingClassifier`] inference into a stack-allocated [`CellObservationBatch`] (`0` allocs).
    pub fn detect_multi_target<C: SensingClassifier>(
        &mut self,
        map: &DelayDopplerMap,
        classifier: &C,
    ) -> CellObservationBatch {
        // 1. Build 2D Summed-Area Table of linear power `10^(dB / 10)` and per-range-column peak dB
        // for -22 dB Hann-window Doppler sidelobe blanking (`SLB`).
        self.sat[0].fill(0.0);
        let mut col_peak_db = [-120.0f32; NUM_RANGE_BINS];
        for d in 0..NUM_DOPPLER_BINS {
            self.sat[d + 1][0] = 0.0;
            let mut row_sum = 0.0f64;
            for (r, col_max) in col_peak_db.iter_mut().enumerate() {
                let db = map.power_db[d][r];
                if db > *col_max {
                    *col_max = db;
                }
                let lin = f64::from((db * 0.1).exp10_approx());
                row_sum += lin;
                self.sat[d + 1][r + 1] = self.sat[d][r + 1] + row_sum;
            }
        }

        let gd = self.cfg.guard_doppler;
        let gr = self.cfg.guard_range;
        let td = self.cfg.train_doppler;
        let tr = self.cfg.train_range;
        let outer_d = gd + td;
        let outer_r = gr + tr;

        let mut batch = CellObservationBatch::default();

        for d in 0..NUM_DOPPLER_BINS {
            for r in 1..(NUM_RANGE_BINS - 1) {
                let cut_db = map.power_db[d][r];

                // Reject Hann-window Doppler sidelobes (`-31.5 dB` below mainlobe in same range column).
                if cut_db < col_peak_db[r] - 22.0 {
                    continue;
                }

                // `3x3` Non-Maximum Suppression (cyclic along Doppler, clamped along Range)
                if !Self::is_local_3x3_max(&map.power_db, d, r, cut_db) {
                    continue;
                }

                // Compute outer window `[d0..d1, r0..r1]` minus guard window `[gd0..gd1, gr0..gr1]` in O(1)!
                let d0 = d.saturating_sub(outer_d);
                let d1 = (d + outer_d + 1).min(NUM_DOPPLER_BINS);
                let r0 = r.saturating_sub(outer_r);
                let r1 = (r + outer_r + 1).min(NUM_RANGE_BINS);

                let gd0 = d.saturating_sub(gd);
                let gd1 = (d + gd + 1).min(NUM_DOPPLER_BINS);
                let gr0 = r.saturating_sub(gr);
                let gr1 = (r + gr + 1).min(NUM_RANGE_BINS);

                let outer_sum = self.rect_sum(d0, r0, d1, r1);
                let guard_sum = self.rect_sum(gd0, gr0, gd1, gr1);
                let outer_cells = (d1 - d0) * (r1 - r0);
                let guard_cells = (gd1 - gd0) * (gr1 - gr0);
                let train_cells = outer_cells.saturating_sub(guard_cells).max(1);

                let noise_mean_lin = ((outer_sum - guard_sum) / (train_cells as f64)).max(1e-12);
                let noise_floor_db = (10.0 * noise_mean_lin.log10()) as f32;
                let local_sinr_db = cut_db - noise_floor_db;

                if local_sinr_db < self.cfg.threshold_db {
                    continue;
                }

                // 2D Parabolic Log-Magnitude Sub-Bin Peak Interpolation (`[-0.5, +0.5]`)
                let delta_r =
                    Self::parabolic_offset(map.power_db[d][r - 1], cut_db, map.power_db[d][r + 1]);
                let d_prev = (d + NUM_DOPPLER_BINS - 1) & (NUM_DOPPLER_BINS - 1);
                let d_next = (d + 1) & (NUM_DOPPLER_BINS - 1);
                let delta_d = Self::parabolic_offset(
                    map.power_db[d_prev][r],
                    cut_db,
                    map.power_db[d_next][r],
                );

                let refined_r = ((r as f32) + delta_r).max(0.0);
                let refined_d = ((d as f32) + delta_d) - ((NUM_DOPPLER_BINS / 2) as f32);

                let slant_range_m = refined_r * map.range_resolution_m;
                let radial_velocity_mps = refined_d * map.velocity_resolution_mps;

                let (target_class, confidence) =
                    classifier.classify_peak(map, d, r, local_sinr_db, radial_velocity_mps);
                if target_class == TargetClass::Clutter {
                    continue;
                }

                let obs = CellRadarObservation {
                    cell_id: map.cell_id,
                    cpi_idx: map.cpi_idx,
                    peak_doppler_bin: d,
                    peak_range_bin: r,
                    slant_range_m,
                    radial_velocity_mps,
                    local_sinr_db,
                    target_class,
                    confidence,
                    t_ingress_ns: map.t_ingress_ns,
                };
                Self::insert_top_k(&mut batch, obs);
            }
        }

        batch
    }

    #[inline]
    fn rect_sum(&self, d0: usize, r0: usize, d1: usize, r1: usize) -> f64 {
        self.sat[d1][r1] - self.sat[d0][r1] - self.sat[d1][r0] + self.sat[d0][r0]
    }

    #[inline]
    fn is_local_3x3_max(
        grid: &[[f32; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
        d: usize,
        r: usize,
        val: f32,
    ) -> bool {
        for dd in -2isize..=2 {
            let dn = ((d as isize + dd).rem_euclid(NUM_DOPPLER_BINS as isize)) as usize;
            for dr in -2isize..=2 {
                if dd == 0 && dr == 0 {
                    continue;
                }
                let rn = (r as isize + dr).clamp(0, (NUM_RANGE_BINS - 1) as isize) as usize;
                if grid[dn][rn] > val || (grid[dn][rn] == val && (dn < d || (dn == d && rn < r))) {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn parabolic_offset(left: f32, center: f32, right: f32) -> f32 {
        let denom = left - 2.0 * center + right;
        if denom.abs() < 1e-5 {
            0.0
        } else {
            (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
        }
    }

    #[inline]
    fn insert_top_k(batch: &mut CellObservationBatch, obs: CellRadarObservation) {
        // Keep observations sorted in descending order of `local_sinr_db` (`MAX_PEAKS_PER_CELL = 8`).
        if batch.len == MAX_PEAKS_PER_CELL
            && obs.local_sinr_db <= batch.items[MAX_PEAKS_PER_CELL - 1].local_sinr_db
        {
            return;
        }
        let mut pos = batch.len.min(MAX_PEAKS_PER_CELL - 1);
        if batch.len < MAX_PEAKS_PER_CELL {
            batch.len += 1;
        }
        while pos > 0 && obs.local_sinr_db > batch.items[pos - 1].local_sinr_db {
            batch.items[pos] = batch.items[pos - 1];
            pos -= 1;
        }
        batch.items[pos] = obs;
    }
}

trait Exp10Ext {
    fn exp10_approx(self) -> f32;
}

impl Exp10Ext for f32 {
    #[inline]
    fn exp10_approx(self) -> f32 {
        (self * core::f32::consts::LN_10).exp()
    }
}
