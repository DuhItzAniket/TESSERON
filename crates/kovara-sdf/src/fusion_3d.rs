//! 3D Multi-Static Slant-Range Damped Gauss-Newton Trilateration, 3D Doppler Velocity Least-Squares,
//! Analytical 3D Multi-Static Cramér-Rao Lower Bound (`CRLB`), and 64-Slot Kinematic Multi-Target Tracker.
//!
//! Resolves `GlintSDF`'s 2D-only `(x, y)` projection bias under elevated urban gNBs (`16–24 m`)
//! and 3D UAV targets, while eliminating single-target-per-CPI bottlenecks (`0` heap allocations).

#![forbid(unsafe_code)]

use crate::cfar_classify::CellRadarObservation;
use crate::frames::TargetClass;

/// Maximum gNB anchors fused simultaneously in a cooperative ISAC cluster.
pub const MAX_COOP_CELLS: usize = 16;
/// Fixed-capacity lock-free/single-writer 3D kinematic track table size.
pub const MAX_SPATIAL_TRACKS: usize = 64;
/// Maximum simultaneous fused 3D targets emitted per CPI epoch.
pub const MAX_TARGETS_PER_EPOCH: usize = 8;

/// 3D Cartesian coordinate of a gNB antenna array phase center in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnbAnchor3d {
    pub cell_id: u16,
    pub pos_m: [f32; 3],
}

/// Default 4-cell Munich street-canyon micro-gNB intersection layout with staggeredfacade/lamppost
/// heights (`5.5 m .. 15.0 m`), keeping the entire `20m x 20m x 15m` volume inside the 64-bin (`24 m`)
/// unambiguous range window while providing a `9.5 m` vertical baseline (`low VDOP`) for 3D fusion.
pub const fn default_munich_4cell_3d_anchors() -> [GnbAnchor3d; 4] {
    [
        GnbAnchor3d {
            cell_id: 0,
            pos_m: [0.0, 0.0, 13.5],
        },
        GnbAnchor3d {
            cell_id: 1,
            pos_m: [20.0, 0.0, 6.5],
        },
        GnbAnchor3d {
            cell_id: 2,
            pos_m: [20.0, 20.0, 15.0],
        },
        GnbAnchor3d {
            cell_id: 3,
            pos_m: [0.0, 20.0, 5.5],
        },
    ]
}

/// Single fused 3D multi-static target solution + analytical CRLB position uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedTarget3d {
    pub track_id: u32,
    pub cpi_idx: u32,
    pub contributing_cells_mask: u32,
    pub target_class: TargetClass,
    pub confidence: f32,
    /// Reconstructed 3D Cartesian coordinates `[x_m, y_m, z_m]`.
    pub pos_m: [f32; 3],
    /// Reconstructed 3D Cartesian velocity vector `[vx_mps, vy_mps, vz_mps]`.
    pub vel_mps: [f32; 3],
    /// Analytical 3D Multi-Static Cramér-Rao Lower Bound RMSE $\sqrt{\text{Tr}(\mathbf{J}_{\text{FIM}}^{-1})}$ (`m`).
    pub crlb_3d_rmse_m: f32,
    pub t_ingress_ns: u64,
}

impl FusedTarget3d {
    #[inline]
    pub fn speed_mps(&self) -> f32 {
        (self.vel_mps[0] * self.vel_mps[0]
            + self.vel_mps[1] * self.vel_mps[1]
            + self.vel_mps[2] * self.vel_mps[2])
            .sqrt()
    }

    /// Quantizes 3D position `(x, y, z)` in meters to decimeters (`[i16; 3]`, `±3.27 km`) for `ZevrikLinkState`.
    #[inline]
    pub fn pos_decimeters(&self) -> [i16; 3] {
        [
            (self.pos_m[0] * 10.0)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
            (self.pos_m[1] * 10.0)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
            (self.pos_m[2] * 10.0)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
        ]
    }
}

/// Fixed-capacity stack batch of fused 3D targets emitted for a CPI epoch (`0` heap allocations).
#[derive(Debug, Clone, Copy)]
pub struct FusedEpochBatch {
    pub targets: [FusedTarget3d; MAX_TARGETS_PER_EPOCH],
    pub len: usize,
}

impl Default for FusedEpochBatch {
    fn default() -> Self {
        Self {
            targets: [FusedTarget3d {
                track_id: 0,
                cpi_idx: 0,
                contributing_cells_mask: 0,
                target_class: TargetClass::Clutter,
                confidence: 0.0,
                pos_m: [0.0; 3],
                vel_mps: [0.0; 3],
                crlb_3d_rmse_m: 0.0,
                t_ingress_ns: 0,
            }; MAX_TARGETS_PER_EPOCH],
            len: 0,
        }
    }
}

impl FusedEpochBatch {
    #[inline]
    pub fn as_slice(&self) -> &[FusedTarget3d] {
        &self.targets[..self.len]
    }
}

/// Solves a $3 \times 3$ linear system $\mathbf{A} \mathbf{x} = \mathbf{b}$ directly via exact Cramer's rule (`0` allocs).
#[inline]
fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;

    let det_x = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);

    let det_y = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);

    let det_z = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);

    Some([det_x * inv_det, det_y * inv_det, det_z * inv_det])
}

/// Solves 3D Multi-Static Slant-Range Trilateration via 12-iteration SNR-weighted damped
/// Levenberg-Marquardt / Gauss-Newton (`0` heap allocations).
///
/// Requires `obs.len() >= 3` matching anchors in `anchors`.
pub fn solve_3d_multistatic_position(
    anchors: &[GnbAnchor3d],
    obs: &[CellRadarObservation],
    initial_z_hint_m: f32,
) -> Option<([f32; 3], f32)> {
    if obs.len() < 3 {
        return None;
    }

    // Initialize `(x, y)` at anchor XY centroid and `z` at `initial_z_hint_m` (below gNB plane to break mirror symmetry!).
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut count = 0.0f64;
    for o in obs {
        if let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) {
            cx += f64::from(a.pos_m[0]);
            cy += f64::from(a.pos_m[1]);
            count += 1.0;
        }
    }
    if count < 3.0 {
        return None;
    }
    let mut pos = [cx / count, cy / count, f64::from(initial_z_hint_m)];
    let damping = 1e-2f64;

    for _iter in 0..12 {
        let mut jtwj = [[0.0f64; 3]; 3];
        let mut jtwr = [0.0f64; 3];

        for o in obs {
            let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) else {
                continue;
            };
            let dx = pos[0] - f64::from(a.pos_m[0]);
            let dy = pos[1] - f64::from(a.pos_m[1]);
            let dz = pos[2] - f64::from(a.pos_m[2]);
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);

            let ux = dx / dist;
            let uy = dy / dist;
            let uz = dz / dist;
            let residual = f64::from(o.slant_range_m) - dist;

            // SNR-proportional Fisher weight `w_i ~ 10^(SINR_dB / 10)` clamped for numerical stability.
            let w = f64::from(
                (o.local_sinr_db.clamp(0.0, 35.0) * 0.1 * core::f32::consts::LN_10).exp(),
            );

            let u = [ux, uy, uz];
            for r_i in 0..3 {
                jtwr[r_i] += w * u[r_i] * residual;
                for c_i in 0..3 {
                    jtwj[r_i][c_i] += w * u[r_i] * u[c_i];
                }
            }
        }

        for (d_i, row) in jtwj.iter_mut().enumerate() {
            row[d_i] += damping;
        }

        let step = solve_3x3(jtwj, jtwr)?;
        pos[0] += step[0].clamp(-6.0, 6.0);
        pos[1] += step[1].clamp(-6.0, 6.0);
        pos[2] = (pos[2] + step[2].clamp(-6.0, 6.0)).clamp(0.0, 120.0);

        if (step[0] * step[0] + step[1] * step[1] + step[2] * step[2]) < 1e-8 {
            break;
        }
    }

    // Compute mean squared range residual to reject spurious cross-target ghost combinations.
    let mut err_sq = 0.0f64;
    let mut used = 0.0f64;
    for o in obs {
        if let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) {
            let dx = pos[0] - f64::from(a.pos_m[0]);
            let dy = pos[1] - f64::from(a.pos_m[1]);
            let dz = pos[2] - f64::from(a.pos_m[2]);
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let diff = f64::from(o.slant_range_m) - dist;
            err_sq += diff * diff;
            used += 1.0;
        }
    }
    let residual_rmse_m = ((err_sq / used.max(1.0)).sqrt()) as f32;
    Some((
        [pos[0] as f32, pos[1] as f32, pos[2] as f32],
        residual_rmse_m,
    ))
}

/// Reconstructs 3D Cartesian velocity `[vx, vy, vz]` (`m/s`) from multi-static radial Doppler projections
/// $v_{\text{rad},i} = \mathbf{u}_i \cdot \mathbf{v}$ where $\mathbf{u}_i = (\mathbf{p} - \mathbf{a}_i)/\|\mathbf{p} - \mathbf{a}_i\|$.
pub fn solve_3d_doppler_velocity(
    anchors: &[GnbAnchor3d],
    target_pos_m: [f32; 3],
    obs: &[CellRadarObservation],
) -> [f32; 3] {
    let mut utwu = [[0.0f64; 3]; 3];
    let mut utwv = [0.0f64; 3];

    for o in obs {
        let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) else {
            continue;
        };
        let dx = f64::from(target_pos_m[0] - a.pos_m[0]);
        let dy = f64::from(target_pos_m[1] - a.pos_m[1]);
        let dz = f64::from(target_pos_m[2] - a.pos_m[2]);
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
        let u = [dx / dist, dy / dist, dz / dist];
        let w = f64::from(o.local_sinr_db.max(1.0));

        for r_i in 0..3 {
            utwv[r_i] += w * u[r_i] * f64::from(o.radial_velocity_mps);
            for c_i in 0..3 {
                utwu[r_i][c_i] += w * u[r_i] * u[c_i];
            }
        }
    }

    for (d_i, row) in utwu.iter_mut().enumerate() {
        row[d_i] += 1e-2;
    }

    match solve_3x3(utwu, utwv) {
        Some(v) => [v[0] as f32, v[1] as f32, v[2] as f32],
        None => [0.0; 3],
    }
}

/// Analytical 3D Multi-Static Cramér-Rao Lower Bound (`CRLB`) position RMSE (`m`):
/// $$\text{CRLB}_{3\text{D}} = \sqrt{\text{Tr}\bigl(\mathbf{J}_{\text{FIM}}^{-1}\bigr)}, \quad
/// \mathbf{J}_{\text{FIM}} = \sum_{i=1}^{M} \frac{1}{\sigma_{R,i}^2} \mathbf{u}_i \mathbf{u}_i^T$$
/// where single-link range variance follows $\sigma_{R,i}^2 = \Delta R^2 / (12 \cdot \text{SINR}_{\text{lin},i})$.
pub fn compute_3d_crlb_rmse_bound_m(
    anchors: &[GnbAnchor3d],
    target_pos_m: [f32; 3],
    obs: &[CellRadarObservation],
    range_resolution_m: f32,
) -> f32 {
    let mut fim = [[0.0f64; 3]; 3];
    let dr_sq = f64::from(range_resolution_m) * f64::from(range_resolution_m);

    for o in obs {
        let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) else {
            continue;
        };
        let dx = f64::from(target_pos_m[0] - a.pos_m[0]);
        let dy = f64::from(target_pos_m[1] - a.pos_m[1]);
        let dz = f64::from(target_pos_m[2] - a.pos_m[2]);
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
        let u = [dx / dist, dy / dist, dz / dist];

        let sinr_lin =
            f64::from((o.local_sinr_db.clamp(0.0, 40.0) * 0.1 * core::f32::consts::LN_10).exp());
        let inv_sigma_sq = (12.0 * sinr_lin) / dr_sq.max(1e-9);

        for r_i in 0..3 {
            for c_i in 0..3 {
                fim[r_i][c_i] += inv_sigma_sq * u[r_i] * u[c_i];
            }
        }
    }

    for (d_i, row) in fim.iter_mut().enumerate() {
        row[d_i] += 1e-6;
    }

    // Trace of `FIM^{-1}` equals sum of diagonal columns solved against standard basis vectors `e_0, e_1, e_2`.
    let Some(c0) = solve_3x3(fim, [1.0, 0.0, 0.0]) else {
        return range_resolution_m;
    };
    let Some(c1) = solve_3x3(fim, [0.0, 1.0, 0.0]) else {
        return range_resolution_m;
    };
    let Some(c2) = solve_3x3(fim, [0.0, 0.0, 1.0]) else {
        return range_resolution_m;
    };
    ((c0[0] + c1[1] + c2[2]).max(0.0).sqrt()) as f32
}

#[derive(Debug, Clone, Copy)]
struct TrackSlot3d {
    active: bool,
    track_id: u32,
    target_class: TargetClass,
    confidence: f32,
    pos_m: [f32; 3],
    vel_mps: [f32; 3],
    crlb_m: f32,
    last_cpi_idx: u32,
}

impl Default for TrackSlot3d {
    fn default() -> Self {
        Self {
            active: false,
            track_id: 0,
            target_class: TargetClass::Clutter,
            confidence: 0.0,
            pos_m: [0.0; 3],
            vel_mps: [0.0; 3],
            crlb_m: 1.0,
            last_cpi_idx: 0,
        }
    }
}

/// Fixed-capacity 64-slot 3D Multi-Target Cross-Cell Associator & Alpha-Beta Kinematic Tracker (`0` allocs).
pub struct KovaraMultiTargetTracker {
    anchors: [GnbAnchor3d; MAX_COOP_CELLS],
    num_anchors: usize,
    tracks: [TrackSlot3d; MAX_SPATIAL_TRACKS],
    next_track_id: u32,
    range_resolution_m: f32,
    cpi_period_s: f32,
}

impl KovaraMultiTargetTracker {
    /// Creates a zero-allocation 3D multi-target tracker for `anchors` (`<= 16` cooperative gNBs).
    pub fn new(anchors_slice: &[GnbAnchor3d], range_resolution_m: f32, cpi_period_s: f32) -> Self {
        let mut anchors = [GnbAnchor3d {
            cell_id: 0,
            pos_m: [0.0; 3],
        }; MAX_COOP_CELLS];
        let n = anchors_slice.len().min(MAX_COOP_CELLS);
        anchors[..n].copy_from_slice(&anchors_slice[..n]);
        Self {
            anchors,
            num_anchors: n,
            tracks: [TrackSlot3d::default(); MAX_SPATIAL_TRACKS],
            next_track_id: 1,
            range_resolution_m,
            cpi_period_s: cpi_period_s.max(1e-4),
        }
    }

    /// Associates per-cell observations from a CPI epoch across cooperative gNBs, rejects ghost
    /// tuples (`residual_rmse_m > 1.25 m`), updates the 64-slot 3D kinematic track table, and emits
    /// all active fused targets (`0` heap allocations).
    pub fn fuse_and_track_epoch(
        &mut self,
        cpi_idx: u32,
        per_cell_obs: &[&[CellRadarObservation]],
    ) -> FusedEpochBatch {
        let mut out = FusedEpochBatch::default();
        if per_cell_obs.len() < 3 {
            return out;
        }

        // Track which observation `[cell_group][obs_idx]` has been consumed (`u8` bitmask for up to 8 peaks/cell).
        let mut used_masks = [0u8; MAX_COOP_CELLS];
        let groups = per_cell_obs.len().min(MAX_COOP_CELLS);

        // Exact 3-cell triple geometric multi-target association across cells (0, 1, 2) + refinement on 3..M.
        for (seed_idx, seed) in per_cell_obs[0].iter().enumerate() {
            if out.len >= MAX_TARGETS_PER_EPOCH || (used_masks[0] & (1 << seed_idx)) != 0 {
                continue;
            }

            let mut best_triple: Option<(usize, usize, [f32; 3], f32)> = None;
            for (k1, c1) in per_cell_obs[1].iter().enumerate() {
                if (used_masks[1] & (1 << k1)) != 0 {
                    continue;
                }
                for (k2, c2) in per_cell_obs[2].iter().enumerate() {
                    if (used_masks[2] & (1 << k2)) != 0 {
                        continue;
                    }
                    let tri = [*seed, *c1, *c2];
                    if let Some((pos3, res3)) =
                        Self::solve_dual_z(&self.anchors[..self.num_anchors], &tri)
                    {
                        let better = match best_triple {
                            None => true,
                            Some((_, _, _, best_r)) => res3 < best_r,
                        };
                        if better {
                            best_triple = Some((k1, k2, pos3, res3));
                        }
                    }
                }
            }

            let Some((k1, k2, pos3, _)) = best_triple else {
                continue;
            };

            let mut tuple = [*seed; MAX_COOP_CELLS];
            let mut chosen_idx = [usize::MAX; MAX_COOP_CELLS];
            tuple[0] = *seed;
            tuple[1] = per_cell_obs[1][k1];
            tuple[2] = per_cell_obs[2][k2];
            chosen_idx[0] = seed_idx;
            chosen_idx[1] = k1;
            chosen_idx[2] = k2;
            let mut tuple_len = 3usize;

            // Attach consistent observations from remaining cooperative cells (`3..groups`).
            for g in 3..groups {
                let mut best_kg = None;
                let mut best_err = 1.5f32;
                for (kg, cand) in per_cell_obs[g].iter().enumerate() {
                    if (used_masks[g] & (1 << kg)) != 0 {
                        continue;
                    }
                    if let Some(anc) = self.anchors[..self.num_anchors]
                        .iter()
                        .find(|a| a.cell_id == cand.cell_id)
                    {
                        let pred_r = ((pos3[0] - anc.pos_m[0]).powi(2)
                            + (pos3[1] - anc.pos_m[1]).powi(2)
                            + (pos3[2] - anc.pos_m[2]).powi(2))
                        .sqrt();
                        let err = (cand.slant_range_m - pred_r).abs();
                        if err < best_err {
                            best_err = err;
                            best_kg = Some(kg);
                        }
                    }
                }
                if let Some(kg) = best_kg {
                    tuple[tuple_len] = per_cell_obs[g][kg];
                    chosen_idx[g] = kg;
                    tuple_len += 1;
                }
            }

            let Some((raw_pos, residual_rmse_m)) =
                Self::solve_dual_z(&self.anchors[..self.num_anchors], &tuple[..tuple_len])
            else {
                continue;
            };

            // Ghost rejection gate: true physical scatterers satisfy slant-range geometry within ~1.25 m.
            if residual_rmse_m > 1.25 {
                continue;
            }

            for (g, &idx) in chosen_idx.iter().take(groups).enumerate() {
                if idx < 8 {
                    used_masks[g] |= 1u8 << idx;
                }
            }

            let raw_vel = solve_3d_doppler_velocity(
                &self.anchors[..self.num_anchors],
                raw_pos,
                &tuple[..tuple_len],
            );
            let crlb_m = compute_3d_crlb_rmse_bound_m(
                &self.anchors[..self.num_anchors],
                raw_pos,
                &tuple[..tuple_len],
                self.range_resolution_m,
            );

            // Majority vote on `TargetClass` + average confidence across contributing cells.
            let mut class_votes = [0u8; 4];
            let mut conf_sum = 0.0f32;
            let mut cell_mask = 0u32;
            let mut min_ingress_ns = u64::MAX;
            for obs_item in &tuple[..tuple_len] {
                class_votes[obs_item.target_class as usize] += 1;
                conf_sum += obs_item.confidence;
                if obs_item.cell_id < 32 {
                    cell_mask |= 1u32 << obs_item.cell_id;
                }
                min_ingress_ns = min_ingress_ns.min(obs_item.t_ingress_ns);
            }
            let mut voted_class = seed.target_class;
            let mut best_v = 0u8;
            for (c_i, &v_cnt) in class_votes.iter().enumerate().skip(1) {
                if v_cnt > best_v {
                    best_v = v_cnt;
                    voted_class = TargetClass::from_u8(c_i as u8);
                }
            }

            let (track_id, filt_pos, filt_vel) = self.associate_and_filter_track(
                cpi_idx,
                voted_class,
                conf_sum / (tuple_len as f32),
                raw_pos,
                raw_vel,
                crlb_m,
            );

            out.targets[out.len] = FusedTarget3d {
                track_id,
                cpi_idx,
                contributing_cells_mask: cell_mask,
                target_class: voted_class,
                confidence: conf_sum / (tuple_len as f32),
                pos_m: filt_pos,
                vel_mps: filt_vel,
                crlb_3d_rmse_m: crlb_m,
                t_ingress_ns: min_ingress_ns,
            };
            out.len += 1;
        }

        // Expire stale tracks older than 64 CPIs.
        for tr in &mut self.tracks {
            if tr.active && cpi_idx.saturating_sub(tr.last_cpi_idx) > 64 {
                tr.active = false;
            }
        }

        out
    }

    fn associate_and_filter_track(
        &mut self,
        cpi_idx: u32,
        cls: TargetClass,
        conf: f32,
        meas_pos: [f32; 3],
        meas_vel: [f32; 3],
        crlb_m: f32,
    ) -> (u32, [f32; 3], [f32; 3]) {
        const ASSOC_GATE_M: f32 = 5.0;
        let mut best_slot = None;
        let mut best_dist = ASSOC_GATE_M;

        for (idx, tr) in self.tracks.iter().enumerate() {
            if !tr.active || tr.target_class != cls {
                continue;
            }
            let dt = (cpi_idx.saturating_sub(tr.last_cpi_idx) as f32) * self.cpi_period_s;
            let pred = [
                tr.pos_m[0] + tr.vel_mps[0] * dt,
                tr.pos_m[1] + tr.vel_mps[1] * dt,
                tr.pos_m[2] + tr.vel_mps[2] * dt,
            ];
            let dx = meas_pos[0] - pred[0];
            let dy = meas_pos[1] - pred[1];
            let dz = meas_pos[2] - pred[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < best_dist {
                best_dist = dist;
                best_slot = Some((idx, pred));
            }
        }

        if let Some((idx, pred)) = best_slot {
            let tr = &mut self.tracks[idx];
            // Alpha-Beta kinematic smoothing (`alpha = 0.72` position, `beta = 0.65` Doppler velocity).
            let alpha = 0.72f32;
            let beta = 0.65f32;
            for axis in 0..3 {
                tr.pos_m[axis] = pred[axis] + alpha * (meas_pos[axis] - pred[axis]);
                tr.vel_mps[axis] = tr.vel_mps[axis] + beta * (meas_vel[axis] - tr.vel_mps[axis]);
            }
            tr.confidence = conf;
            tr.crlb_m = crlb_m;
            tr.last_cpi_idx = cpi_idx;
            return (tr.track_id, tr.pos_m, tr.vel_mps);
        }

        // Allocate an empty (or oldest) track slot.
        let free_idx = self.tracks.iter().position(|t| !t.active).unwrap_or(0);
        let id = self.next_track_id;
        self.next_track_id = self.next_track_id.wrapping_add(1).max(1);
        self.tracks[free_idx] = TrackSlot3d {
            active: true,
            track_id: id,
            target_class: cls,
            confidence: conf,
            pos_m: meas_pos,
            vel_mps: meas_vel,
            crlb_m,
            last_cpi_idx: cpi_idx,
        };
        (id, meas_pos, meas_vel)
    }

    #[inline]
    fn solve_dual_z(
        anchors: &[GnbAnchor3d],
        obs: &[CellRadarObservation],
    ) -> Option<([f32; 3], f32)> {
        let low = solve_3d_multistatic_position(anchors, obs, 1.2);
        let high = solve_3d_multistatic_position(anchors, obs, 13.0);
        match (low, high) {
            (Some(a), Some(b)) => Some(if a.1 <= b.1 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    #[inline]
    pub fn anchors(&self) -> &[GnbAnchor3d] {
        &self.anchors[..self.num_anchors]
    }
}
