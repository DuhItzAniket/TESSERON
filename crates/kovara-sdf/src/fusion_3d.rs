//! 3D Multi-Static & **3GPP Rel-19 TR 38.843 Mixed Monostatic + Bistatic Ellipsoidal** Damped
//! Gauss-Newton Solver, 3D Doppler Velocity Least-Squares, Clock-Jitter-Aware $3 \times 3$ Fisher
//! Information Matrix (`FIM` / `CRLB`), and 64-Slot Kinematic Multi-Target Tracker (`0` heap allocs).
//!
//! Resolves `GlintSDF`'s 2D-only `(x, y)` projection bias under elevated urban gNBs (`4.5–15 m`)
//! and 3D UAV targets, while supporting both orthogonal multi-monostatic sensing and coordinated
//! 1-Tx monostatic + $(M-1)$-Rx bistatic prolate-spheroid sensing with O-RAN PTP sync jitter.

#![forbid(unsafe_code)]

use crate::cfar_classify::CellRadarObservation;
use crate::frames::{TargetClass, SPEED_OF_LIGHT_MPS};

/// Maximum gNB anchors fused simultaneously in a cooperative ISAC cluster.
pub const MAX_COOP_CELLS: usize = 16;
/// Fixed-capacity lock-free/single-writer 3D kinematic track table size.
pub const MAX_SPATIAL_TRACKS: usize = 64;
/// Maximum simultaneous fused 3D targets emitted per CPI epoch.
pub const MAX_TARGETS_PER_EPOCH: usize = 8;

/// Multi-gNB ISAC geometric measurement topology per **3GPP Rel-19 TR 38.843**.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IsacTopologyMode {
    /// Orthogonal FDM/CDM sensing pilots where every cooperative gNB $i$ measures its own monostatic
    /// half-round-trip slant range $R_i = \|\mathbf{p} - \mathbf{a}_i\|$ (`0` inter-gNB clock offset).
    AllMonostatic,
    /// **3GPP Rel-19 Coordinated ISAC**: illuminating gNB `tx_cell_id` measures monostatic range
    /// $R_{\text{tx}} = \|\mathbf{p} - \mathbf{a}_{\text{tx}}\|$, while all other cooperative gNBs $b \ne \text{tx}$
    /// receive **bistatic** echoes with half-path length
    /// $R_b = \frac{1}{2}\bigl(\|\mathbf{p} - \mathbf{a}_{\text{tx}}\| + \|\mathbf{p} - \mathbf{a}_b\| + c\,\delta t_b\bigr)$
    /// subject to O-RAN PTP / SyncE timing synchronization jitter `sync_jitter_ns` ($\sigma_{\delta t}$, typ. `1.5 ns`).
    CoordinatedMonostaticPlusBistatic {
        tx_cell_id: u16,
        sync_jitter_ns: f32,
    },
}

/// 3D Cartesian coordinate of a gNB antenna array phase center in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GnbAnchor3d {
    pub cell_id: u16,
    pub pos_m: [f32; 3],
}

/// Default 4-cell Munich street-canyon micro-gNB intersection layout with staggered facade/lamppost
/// heights (`4.5 m .. 15.0 m`), keeping the entire `20m x 20m x 15m` volume inside the 64-bin
/// unambiguous range window while providing a `10.5 m` vertical baseline (`low VDOP`) for 3D fusion.
///
/// Note: `cell_id = 0` (`z = 4.5 m` street-canyon lamppost micro-gNB) places the serving gNB->UE ray
/// at `z = 1.4 .. 4.5 m` so a `3.6 m`-tall delivery truck physically occludes the First Fresnel Zone!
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

/// Single fused 3D multi-static target solution + full $3 \times 3$ inverse-FIM covariance $\mathbf{\Sigma}_{\text{pos}}$.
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
    /// Analytical 3D Cramér-Rao Lower Bound RMSE $\sqrt{\text{Tr}(\mathbf{\Sigma}_{\text{pos}})}$ (`m`).
    pub crlb_3d_rmse_m: f32,
    /// Full $3 \times 3$ Cartesian position error covariance $\mathbf{\Sigma}_{\text{pos}} = \mathbf{J}_{\text{FIM}}^{-1}$ (`m^2`)
    /// used for directional Fresnel ray-normal uncertainty projection $\mathbf{n}_\perp^\top \mathbf{\Sigma}_{\text{pos}}\mathbf{n}_\perp$.
    pub pos_cov_m2: [[f32; 3]; 3],
    pub t_ingress_ns: u64,
}

impl Default for FusedTarget3d {
    fn default() -> Self {
        Self {
            track_id: 0,
            cpi_idx: 0,
            contributing_cells_mask: 0,
            target_class: TargetClass::Clutter,
            confidence: 0.0,
            pos_m: [0.0; 3],
            vel_mps: [0.0; 3],
            crlb_3d_rmse_m: 0.0,
            pos_cov_m2: [[0.0; 3]; 3],
            t_ingress_ns: 0,
        }
    }
}

impl FusedTarget3d {
    /// Builds an isotropic $3 \times 3$ diagonal covariance from scalar `crlb_3d_rmse_m` ($\sigma_{\text{axis}}^2 = \text{CRLB}^2 / 3$).
    #[inline]
    pub const fn isotropic_cov_from_crlb(crlb_3d_rmse_m: f32) -> [[f32; 3]; 3] {
        let v = (crlb_3d_rmse_m * crlb_3d_rmse_m) / 3.0;
        [[v, 0.0, 0.0], [0.0, v, 0.0], [0.0, 0.0, v]]
    }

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
                pos_cov_m2: [[0.0; 3]; 3],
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

/// Computes expected half-path range $R_b(\mathbf{p})$ and gradient $\mathbf{g}_b(\mathbf{p}) = \nabla_{\mathbf{p}} R_b$
/// under either `AllMonostatic` or `CoordinatedMonostaticPlusBistatic` prolate-spheroid geometry.
#[inline]
fn link_half_range_and_gradient(
    pos: [f64; 3],
    rx_anchor: &GnbAnchor3d,
    tx_anchor_opt: Option<&GnbAnchor3d>,
) -> (f64, [f64; 3]) {
    let dx_r = pos[0] - f64::from(rx_anchor.pos_m[0]);
    let dy_r = pos[1] - f64::from(rx_anchor.pos_m[1]);
    let dz_r = pos[2] - f64::from(rx_anchor.pos_m[2]);
    let dist_r = (dx_r * dx_r + dy_r * dy_r + dz_r * dz_r).sqrt().max(1e-4);
    let u_r = [dx_r / dist_r, dy_r / dist_r, dz_r / dist_r];

    if let Some(tx_a) = tx_anchor_opt {
        if tx_a.cell_id != rx_anchor.cell_id {
            let dx_t = pos[0] - f64::from(tx_a.pos_m[0]);
            let dy_t = pos[1] - f64::from(tx_a.pos_m[1]);
            let dz_t = pos[2] - f64::from(tx_a.pos_m[2]);
            let dist_t = (dx_t * dx_t + dy_t * dy_t + dz_t * dz_t).sqrt().max(1e-4);
            let u_t = [dx_t / dist_t, dy_t / dist_t, dz_t / dist_t];
            return (
                0.5 * (dist_t + dist_r),
                [
                    0.5 * (u_t[0] + u_r[0]),
                    0.5 * (u_t[1] + u_r[1]),
                    0.5 * (u_t[2] + u_r[2]),
                ],
            );
        }
    }
    (dist_r, u_r)
}

/// Solves 3D Multi-Static or **3GPP Rel-19 Mixed Monostatic + Bistatic Ellipsoidal** localization
/// via 14-iteration SNR & clock-jitter weighted damped Gauss-Newton (`0` heap allocations).
pub fn solve_3d_bistatic_ellipsoidal_position(
    anchors: &[GnbAnchor3d],
    obs: &[CellRadarObservation],
    topology: IsacTopologyMode,
    initial_z_hint_m: f32,
) -> Option<([f32; 3], f32)> {
    if obs.len() < 3 {
        return None;
    }
    let tx_anchor_opt = match topology {
        IsacTopologyMode::AllMonostatic => None,
        IsacTopologyMode::CoordinatedMonostaticPlusBistatic { tx_cell_id, .. } => {
            anchors.iter().find(|a| a.cell_id == tx_cell_id)
        }
    };
    let sync_var_m2 = match topology {
        IsacTopologyMode::AllMonostatic => 0.0f64,
        IsacTopologyMode::CoordinatedMonostaticPlusBistatic { sync_jitter_ns, .. } => {
            let half_c_dt =
                0.5 * f64::from(SPEED_OF_LIGHT_MPS) * (f64::from(sync_jitter_ns) * 1e-9);
            half_c_dt * half_c_dt
        }
    };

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

    for _iter in 0..14 {
        let mut jtwj = [[0.0f64; 3]; 3];
        let mut jtwr = [0.0f64; 3];

        for o in obs {
            let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) else {
                continue;
            };
            let (pred_r, g) = link_half_range_and_gradient(pos, a, tx_anchor_opt);
            let residual = f64::from(o.slant_range_m) - pred_r;

            let sinr_lin = f64::from(
                (o.local_sinr_db.clamp(0.0, 35.0) * 0.1 * core::f32::consts::LN_10).exp(),
            );
            let is_bistatic = tx_anchor_opt.is_some_and(|tx| tx.cell_id != a.cell_id);
            let var_eff = (0.14 / sinr_lin.max(1.0)) + if is_bistatic { sync_var_m2 } else { 0.0 };
            let w = (1.0 / var_eff.max(1e-5)).min(1e5);

            for r_i in 0..3 {
                jtwr[r_i] += w * g[r_i] * residual;
                for c_i in 0..3 {
                    jtwj[r_i][c_i] += w * g[r_i] * g[c_i];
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

    let mut err_sq = 0.0f64;
    let mut used = 0.0f64;
    for o in obs {
        if let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) {
            let (pred_r, _) = link_half_range_and_gradient(pos, a, tx_anchor_opt);
            let diff = f64::from(o.slant_range_m) - pred_r;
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

/// Solves 3D Multi-Static Slant-Range Trilateration (`AllMonostatic` convenience wrapper).
#[inline]
pub fn solve_3d_multistatic_position(
    anchors: &[GnbAnchor3d],
    obs: &[CellRadarObservation],
    initial_z_hint_m: f32,
) -> Option<([f32; 3], f32)> {
    solve_3d_bistatic_ellipsoidal_position(
        anchors,
        obs,
        IsacTopologyMode::AllMonostatic,
        initial_z_hint_m,
    )
}

/// Reconstructs 3D Cartesian velocity `[vx, vy, vz]` (`m/s`) from monostatic or bistatic Doppler
/// half-range rate projections $v_{\text{eff},b} = \mathbf{g}_b \cdot \mathbf{v}$, where
/// $\mathbf{g}_b = \frac{1}{2}(\mathbf{u}_{\text{tx}} + \mathbf{u}_b)$ for bistatic links.
pub fn solve_3d_bistatic_doppler_velocity(
    anchors: &[GnbAnchor3d],
    target_pos_m: [f32; 3],
    obs: &[CellRadarObservation],
    topology: IsacTopologyMode,
) -> [f32; 3] {
    let tx_anchor_opt = match topology {
        IsacTopologyMode::AllMonostatic => None,
        IsacTopologyMode::CoordinatedMonostaticPlusBistatic { tx_cell_id, .. } => {
            anchors.iter().find(|a| a.cell_id == tx_cell_id)
        }
    };
    let pos64 = [
        f64::from(target_pos_m[0]),
        f64::from(target_pos_m[1]),
        f64::from(target_pos_m[2]),
    ];

    let mut gtwg = [[0.0f64; 3]; 3];
    let mut gtwv = [0.0f64; 3];

    for o in obs {
        let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) else {
            continue;
        };
        let (_, g) = link_half_range_and_gradient(pos64, a, tx_anchor_opt);
        let w = f64::from(o.local_sinr_db.max(1.0));

        for r_i in 0..3 {
            gtwv[r_i] += w * g[r_i] * f64::from(o.radial_velocity_mps);
            for c_i in 0..3 {
                gtwg[r_i][c_i] += w * g[r_i] * g[c_i];
            }
        }
    }

    for (d_i, row) in gtwg.iter_mut().enumerate() {
        row[d_i] += 1e-2;
    }

    match solve_3x3(gtwg, gtwv) {
        Some(v) => [v[0] as f32, v[1] as f32, v[2] as f32],
        None => [0.0; 3],
    }
}

/// Reconstructs 3D Cartesian velocity `[vx, vy, vz]` (`AllMonostatic` convenience wrapper).
#[inline]
pub fn solve_3d_doppler_velocity(
    anchors: &[GnbAnchor3d],
    target_pos_m: [f32; 3],
    obs: &[CellRadarObservation],
) -> [f32; 3] {
    solve_3d_bistatic_doppler_velocity(anchors, target_pos_m, obs, IsacTopologyMode::AllMonostatic)
}

/// Computes the exact $3 \times 3$ inverse Fisher Information Matrix $\mathbf{\Sigma}_{\text{pos}} = \mathbf{J}_{\text{FIM}}^{-1}$
/// (`m^2`) and scalar 3D CRLB RMSE $\sqrt{\text{Tr}(\mathbf{\Sigma}_{\text{pos}})}$ (`m`), accounting for
/// both ellipsoidal bistatic geometry $\mathbf{g}_b = \frac{1}{2}(\mathbf{u}_{\text{tx}} + \mathbf{u}_b)$
/// and O-RAN PTP inter-site synchronization jitter variance $\sigma_{\text{sync},b}^2 = (\frac{1}{2} c\,\sigma_{\delta t})^2$.
pub fn compute_3d_fim_covariance_and_crlb(
    anchors: &[GnbAnchor3d],
    target_pos_m: [f32; 3],
    obs: &[CellRadarObservation],
    range_resolution_m: f32,
    topology: IsacTopologyMode,
) -> ([[f32; 3]; 3], f32) {
    let tx_anchor_opt = match topology {
        IsacTopologyMode::AllMonostatic => None,
        IsacTopologyMode::CoordinatedMonostaticPlusBistatic { tx_cell_id, .. } => {
            anchors.iter().find(|a| a.cell_id == tx_cell_id)
        }
    };
    let sync_var_m2 = match topology {
        IsacTopologyMode::AllMonostatic => 0.0f64,
        IsacTopologyMode::CoordinatedMonostaticPlusBistatic { sync_jitter_ns, .. } => {
            let half_c_dt =
                0.5 * f64::from(SPEED_OF_LIGHT_MPS) * (f64::from(sync_jitter_ns) * 1e-9);
            half_c_dt * half_c_dt
        }
    };
    let pos64 = [
        f64::from(target_pos_m[0]),
        f64::from(target_pos_m[1]),
        f64::from(target_pos_m[2]),
    ];

    let mut fim = [[0.0f64; 3]; 3];
    let dr_sq = f64::from(range_resolution_m) * f64::from(range_resolution_m);

    for o in obs {
        let Some(a) = anchors.iter().find(|a| a.cell_id == o.cell_id) else {
            continue;
        };
        let (_, g) = link_half_range_and_gradient(pos64, a, tx_anchor_opt);
        let sinr_lin =
            f64::from((o.local_sinr_db.clamp(0.0, 40.0) * 0.1 * core::f32::consts::LN_10).exp());
        let thermal_var = dr_sq.max(1e-9) / (12.0 * sinr_lin);
        let is_bistatic = tx_anchor_opt.is_some_and(|tx| tx.cell_id != a.cell_id);
        let total_var = thermal_var + if is_bistatic { sync_var_m2 } else { 0.0 };
        let inv_sigma_sq = 1.0 / total_var.max(1e-9);

        for r_i in 0..3 {
            for c_i in 0..3 {
                fim[r_i][c_i] += inv_sigma_sq * g[r_i] * g[c_i];
            }
        }
    }

    for (d_i, row) in fim.iter_mut().enumerate() {
        row[d_i] += 1e-6;
    }

    let fallback_cov = FusedTarget3d::isotropic_cov_from_crlb(range_resolution_m);
    let Some(c0) = solve_3x3(fim, [1.0, 0.0, 0.0]) else {
        return (fallback_cov, range_resolution_m);
    };
    let Some(c1) = solve_3x3(fim, [0.0, 1.0, 0.0]) else {
        return (fallback_cov, range_resolution_m);
    };
    let Some(c2) = solve_3x3(fim, [0.0, 0.0, 1.0]) else {
        return (fallback_cov, range_resolution_m);
    };

    let cov = [
        [c0[0] as f32, c1[0] as f32, c2[0] as f32],
        [c0[1] as f32, c1[1] as f32, c2[1] as f32],
        [c0[2] as f32, c1[2] as f32, c2[2] as f32],
    ];
    let crlb_rmse = ((c0[0] + c1[1] + c2[2]).max(0.0).sqrt()) as f32;
    (cov, crlb_rmse)
}

/// Analytical 3D Multi-Static Cramér-Rao Lower Bound (`CRLB`) position RMSE (`AllMonostatic` wrapper).
#[inline]
pub fn compute_3d_crlb_rmse_bound_m(
    anchors: &[GnbAnchor3d],
    target_pos_m: [f32; 3],
    obs: &[CellRadarObservation],
    range_resolution_m: f32,
) -> f32 {
    compute_3d_fim_covariance_and_crlb(
        anchors,
        target_pos_m,
        obs,
        range_resolution_m,
        IsacTopologyMode::AllMonostatic,
    )
    .1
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
    pos_cov_m2: [[f32; 3]; 3],
    contributing_cells_mask: u32,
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
            pos_cov_m2: [[0.33; 3]; 3],
            contributing_cells_mask: 0,
            last_cpi_idx: 0,
        }
    }
}

/// Fixed-capacity 64-slot 3D Multi-Target Cross-Cell Associator & Alpha-Beta Kinematic Tracker (`0` allocs).
pub struct KovaraMultiTargetTracker {
    anchors: [GnbAnchor3d; MAX_COOP_CELLS],
    num_anchors: usize,
    topology: IsacTopologyMode,
    tracks: [TrackSlot3d; MAX_SPATIAL_TRACKS],
    next_track_id: u32,
    range_resolution_m: f32,
    cpi_period_s: f32,
}

impl KovaraMultiTargetTracker {
    /// Creates a zero-allocation 3D multi-target tracker (`AllMonostatic` default).
    pub fn new(anchors_slice: &[GnbAnchor3d], range_resolution_m: f32, cpi_period_s: f32) -> Self {
        Self::new_with_topology(
            anchors_slice,
            range_resolution_m,
            cpi_period_s,
            IsacTopologyMode::AllMonostatic,
        )
    }

    /// Creates a zero-allocation 3D multi-target tracker configured for `topology`
    /// (`AllMonostatic` or `CoordinatedMonostaticPlusBistatic`).
    pub fn new_with_topology(
        anchors_slice: &[GnbAnchor3d],
        range_resolution_m: f32,
        cpi_period_s: f32,
        topology: IsacTopologyMode,
    ) -> Self {
        let mut anchors = [GnbAnchor3d {
            cell_id: 0,
            pos_m: [0.0; 3],
        }; MAX_COOP_CELLS];
        let n = anchors_slice.len().min(MAX_COOP_CELLS);
        anchors[..n].copy_from_slice(&anchors_slice[..n]);
        Self {
            anchors,
            num_anchors: n,
            topology,
            tracks: [TrackSlot3d::default(); MAX_SPATIAL_TRACKS],
            next_track_id: 1,
            range_resolution_m,
            cpi_period_s: cpi_period_s.max(1e-4),
        }
    }

    /// Propagates all currently active 3D kinematic tracks forward by `dt_since_last_cpi_s` seconds (`0` allocs).
    pub fn predict_active_tracks(&self, dt_since_last_cpi_s: f32) -> FusedEpochBatch {
        let mut out = FusedEpochBatch::default();
        let dt = dt_since_last_cpi_s.max(0.0);
        let q_grow = (0.35 * dt) * (0.35 * dt);

        for tr in &self.tracks {
            if !tr.active || out.len >= MAX_TARGETS_PER_EPOCH {
                continue;
            }
            let mut cov = tr.pos_cov_m2;
            cov[0][0] += q_grow;
            cov[1][1] += q_grow;
            cov[2][2] += q_grow;
            let crlb = (cov[0][0] + cov[1][1] + cov[2][2]).max(0.0).sqrt();

            out.targets[out.len] = FusedTarget3d {
                track_id: tr.track_id,
                cpi_idx: tr.last_cpi_idx,
                contributing_cells_mask: tr.contributing_cells_mask,
                target_class: tr.target_class,
                confidence: tr.confidence,
                pos_m: [
                    tr.pos_m[0] + tr.vel_mps[0] * dt,
                    tr.pos_m[1] + tr.vel_mps[1] * dt,
                    tr.pos_m[2] + tr.vel_mps[2] * dt,
                ],
                vel_mps: tr.vel_mps,
                crlb_3d_rmse_m: crlb,
                pos_cov_m2: cov,
                t_ingress_ns: 0,
            };
            out.len += 1;
        }
        out
    }

    /// Coast-propagates active 3D tracks at `(current_cpi_idx, slot_offset_s)`, scaling the coast
    /// horizon $\Delta t_{\text{coast}} = \text{clamp}(4.5 / \|\mathbf{v}\|, 0.064\text{ s}, 0.420\text{ s})$
    /// to bridge tangential zero-Doppler MTI notch crossings across both slow (`5 m/s`) and fast (`25 m/s`) vehicles.
    pub fn predict_active_tracks_at(
        &self,
        current_cpi_idx: u32,
        slot_offset_s: f32,
    ) -> FusedEpochBatch {
        let mut out = FusedEpochBatch::default();
        for tr in &self.tracks {
            if !tr.active || out.len >= MAX_TARGETS_PER_EPOCH {
                continue;
            }
            let speed = (tr.vel_mps[0] * tr.vel_mps[0]
                + tr.vel_mps[1] * tr.vel_mps[1]
                + tr.vel_mps[2] * tr.vel_mps[2])
                .sqrt()
                .max(1.0);
            let max_coast_s = (4.5 / speed).clamp(0.064, 0.420);
            let max_cpi_gap = ((max_coast_s / self.cpi_period_s.max(1e-4)).ceil() as u32).max(12);
            let cpi_gap = current_cpi_idx.saturating_sub(tr.last_cpi_idx);
            if cpi_gap > max_cpi_gap {
                continue;
            }
            let dt = (cpi_gap as f32) * self.cpi_period_s + slot_offset_s.max(0.0);
            let q_grow = (0.35 * dt) * (0.35 * dt);
            let mut cov = tr.pos_cov_m2;
            cov[0][0] += q_grow;
            cov[1][1] += q_grow;
            cov[2][2] += q_grow;
            let crlb = (cov[0][0] + cov[1][1] + cov[2][2]).max(0.0).sqrt();

            out.targets[out.len] = FusedTarget3d {
                track_id: tr.track_id,
                cpi_idx: current_cpi_idx,
                contributing_cells_mask: tr.contributing_cells_mask,
                target_class: tr.target_class,
                confidence: tr.confidence,
                pos_m: [
                    tr.pos_m[0] + tr.vel_mps[0] * dt,
                    tr.pos_m[1] + tr.vel_mps[1] * dt,
                    tr.pos_m[2] + tr.vel_mps[2] * dt,
                ],
                vel_mps: tr.vel_mps,
                crlb_3d_rmse_m: crlb,
                pos_cov_m2: cov,
                t_ingress_ns: 0,
            };
            out.len += 1;
        }
        out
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

        let tx_anchor_opt = match self.topology {
            IsacTopologyMode::AllMonostatic => None,
            IsacTopologyMode::CoordinatedMonostaticPlusBistatic { tx_cell_id, .. } => self.anchors
                [..self.num_anchors]
                .iter()
                .find(|a| a.cell_id == tx_cell_id)
                .copied(),
        };

        let mut used_masks = [0u8; MAX_COOP_CELLS];
        let groups = per_cell_obs.len().min(MAX_COOP_CELLS);

        for (seed_idx, seed) in per_cell_obs[0].iter().enumerate() {
            if out.len >= MAX_TARGETS_PER_EPOCH || (used_masks[0] & (1 << seed_idx)) != 0 {
                continue;
            }

            type TupleMatchCandidate = (
                usize,
                [CellRadarObservation; MAX_COOP_CELLS],
                [usize; MAX_COOP_CELLS],
                [f32; 3],
                f32,
            );
            let mut best_tuple_match: Option<TupleMatchCandidate> = None;

            for (k1, c1) in per_cell_obs[1].iter().enumerate() {
                if (used_masks[1] & (1 << k1)) != 0 {
                    continue;
                }
                for (k2, c2) in per_cell_obs[2].iter().enumerate() {
                    if (used_masks[2] & (1 << k2)) != 0 {
                        continue;
                    }
                    let tri = [*seed, *c1, *c2];
                    let roots = [
                        solve_3d_bistatic_ellipsoidal_position(
                            &self.anchors[..self.num_anchors],
                            &tri,
                            self.topology,
                            1.2,
                        ),
                        solve_3d_bistatic_ellipsoidal_position(
                            &self.anchors[..self.num_anchors],
                            &tri,
                            self.topology,
                            13.0,
                        ),
                    ];

                    for pos3_opt in roots.into_iter().flatten() {
                        let (pos3, res3) = pos3_opt;
                        if res3 > 1.35 {
                            continue;
                        }
                        let mut tuple = [*seed; MAX_COOP_CELLS];
                        let mut chosen_idx = [usize::MAX; MAX_COOP_CELLS];
                        tuple[0] = *seed;
                        tuple[1] = *c1;
                        tuple[2] = *c2;
                        chosen_idx[0] = seed_idx;
                        chosen_idx[1] = k1;
                        chosen_idx[2] = k2;
                        let mut tuple_len = 3usize;

                        let pos3_64 = [f64::from(pos3[0]), f64::from(pos3[1]), f64::from(pos3[2])];
                        for g in 3..groups {
                            let mut best_kg = None;
                            let mut best_err = 1.6f32;
                            for (kg, cand) in per_cell_obs[g].iter().enumerate() {
                                if (used_masks[g] & (1 << kg)) != 0 {
                                    continue;
                                }
                                if let Some(anc) = self.anchors[..self.num_anchors]
                                    .iter()
                                    .find(|a| a.cell_id == cand.cell_id)
                                {
                                    let (pred_r, _) = link_half_range_and_gradient(
                                        pos3_64,
                                        anc,
                                        tx_anchor_opt.as_ref(),
                                    );
                                    let err = (cand.slant_range_m - (pred_r as f32)).abs();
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

                        let Some((refined_pos, refined_rmse)) = Self::solve_dual_z(
                            &self.anchors[..self.num_anchors],
                            &tuple[..tuple_len],
                            self.topology,
                        ) else {
                            continue;
                        };
                        if refined_rmse > 1.35 {
                            continue;
                        }

                        // Prefer tuples corroborated by more cooperative gNBs (`4 > 3`), breaking ties by RMSE!
                        let better = match best_tuple_match {
                            None => true,
                            Some((best_len, _, _, _, best_rmse)) => {
                                tuple_len > best_len
                                    || (tuple_len == best_len && refined_rmse < best_rmse)
                            }
                        };
                        if better {
                            best_tuple_match =
                                Some((tuple_len, tuple, chosen_idx, refined_pos, refined_rmse));
                        }
                    }
                }
            }

            let Some((tuple_len, tuple, chosen_idx, raw_pos, _residual_rmse_m)) = best_tuple_match
            else {
                continue;
            };

            for (g, &idx) in chosen_idx.iter().take(groups).enumerate() {
                if idx < 8 {
                    used_masks[g] |= 1u8 << idx;
                }
            }

            let raw_vel = solve_3d_bistatic_doppler_velocity(
                &self.anchors[..self.num_anchors],
                raw_pos,
                &tuple[..tuple_len],
                self.topology,
            );
            let (pos_cov, crlb_m) = compute_3d_fim_covariance_and_crlb(
                &self.anchors[..self.num_anchors],
                raw_pos,
                &tuple[..tuple_len],
                self.range_resolution_m,
                self.topology,
            );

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

            let v_horiz_3d = (raw_vel[0] * raw_vel[0] + raw_vel[1] * raw_vel[1]).sqrt();
            if voted_class != TargetClass::Clutter {
                if raw_pos[2] >= 6.0 {
                    voted_class = TargetClass::Uav;
                } else if v_horiz_3d >= 3.8 {
                    voted_class = TargetClass::Vehicle;
                }
            }

            let (track_id, stable_cls, filt_pos, filt_vel) = self.associate_and_filter_track(
                cpi_idx,
                voted_class,
                conf_sum / (tuple_len as f32),
                raw_pos,
                raw_vel,
                crlb_m,
                pos_cov,
                cell_mask,
            );

            out.targets[out.len] = FusedTarget3d {
                track_id,
                cpi_idx,
                contributing_cells_mask: cell_mask,
                target_class: stable_cls,
                confidence: conf_sum / (tuple_len as f32),
                pos_m: filt_pos,
                vel_mps: filt_vel,
                crlb_3d_rmse_m: crlb_m,
                pos_cov_m2: pos_cov,
                t_ingress_ns: min_ingress_ns,
            };
            out.len += 1;
        }

        for tr in &mut self.tracks {
            if tr.active {
                let speed = (tr.vel_mps[0] * tr.vel_mps[0]
                    + tr.vel_mps[1] * tr.vel_mps[1]
                    + tr.vel_mps[2] * tr.vel_mps[2])
                    .sqrt()
                    .max(1.0);
                let max_coast_s = (4.5 / speed).clamp(0.064, 0.420);
                let max_cpi_gap =
                    ((max_coast_s / self.cpi_period_s.max(1e-4)).ceil() as u32).max(16);
                if cpi_idx.saturating_sub(tr.last_cpi_idx) > max_cpi_gap {
                    tr.active = false;
                }
            }
        }

        out
    }

    #[allow(clippy::too_many_arguments)]
    fn associate_and_filter_track(
        &mut self,
        cpi_idx: u32,
        cls: TargetClass,
        conf: f32,
        meas_pos: [f32; 3],
        meas_vel: [f32; 3],
        crlb_m: f32,
        pos_cov_m2: [[f32; 3]; 3],
        cell_mask: u32,
    ) -> (u32, TargetClass, [f32; 3], [f32; 3]) {
        const ASSOC_GATE_M: f32 = 5.0;
        let mut best_slot = None;
        let mut best_dist = ASSOC_GATE_M;

        for (idx, tr) in self.tracks.iter().enumerate() {
            if !tr.active {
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
            let class_compatible = tr.target_class == cls || dist < 2.2;
            if class_compatible && dist < best_dist {
                best_dist = dist;
                best_slot = Some((idx, pred));
            }
        }

        if let Some((idx, pred)) = best_slot {
            let tr = &mut self.tracks[idx];
            let alpha = 0.72f32;
            let beta = 0.65f32;
            for axis in 0..3 {
                tr.pos_m[axis] = pred[axis] + alpha * (meas_pos[axis] - pred[axis]);
                tr.vel_mps[axis] = tr.vel_mps[axis] + beta * (meas_vel[axis] - tr.vel_mps[axis]);
            }
            if cls == TargetClass::Vehicle || cls == TargetClass::Uav {
                tr.target_class = cls;
            }
            tr.confidence = conf;
            tr.crlb_m = crlb_m;
            tr.pos_cov_m2 = pos_cov_m2;
            tr.contributing_cells_mask = cell_mask;
            tr.last_cpi_idx = cpi_idx;
            return (tr.track_id, tr.target_class, tr.pos_m, tr.vel_mps);
        }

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
            pos_cov_m2,
            contributing_cells_mask: cell_mask,
            last_cpi_idx: cpi_idx,
        };
        (id, cls, meas_pos, meas_vel)
    }

    #[inline]
    fn solve_dual_z(
        anchors: &[GnbAnchor3d],
        obs: &[CellRadarObservation],
        topology: IsacTopologyMode,
    ) -> Option<([f32; 3], f32)> {
        let low = solve_3d_bistatic_ellipsoidal_position(anchors, obs, topology, 1.2);
        let high = solve_3d_bistatic_ellipsoidal_position(anchors, obs, topology, 13.0);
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

    #[inline]
    pub const fn topology(&self) -> IsacTopologyMode {
        self.topology
    }
}
