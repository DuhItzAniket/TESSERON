//! Proactive 3D First-Fresnel-Zone Time-to-Blockage ($\tau_{\text{TTA}}$) & NLoS Occlusion
//! Probability ($P_{\text{NLoS}}$) Predictor + Zero-Allocation `ZevrikStateTable` Bridge.
//!
//! This module provides the predictive spatial foresight that distinguishes **TESSERON** from
//! reactive CSI-only 5G/6G stacks: before a moving vehicle or UAV crosses a UE's 28 GHz Fresnel
//! zone, `Kovara` writes `(tta_blockage_ms, p_nlos_q15, pos_xyz_dm)` into `ZevrikStateTable`
//! so `Apsidal` pre-switches `Kymara` to `NLoS-DeepRx` and `Oktara` ramps TBS-atomic pruning
//! *before* codeblocks fail.

#![forbid(unsafe_code)]

use zevrik_fabric::{
    tai_now_ns, SeqlockError, ZevrikLinkState, ZevrikStateTable, LINK_FLAG_NLOS_WARNING,
    TTA_CLEAR_LOS_MS,
};

use crate::frames::{IsacRadioProfile, TargetClass};
use crate::fusion_3d::FusedTarget3d;

/// Forecast emitted by [`predict_3d_fresnel_blockage`] for a specific `(gNB -> UE)` 3D link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FresnelBlockageForecast {
    /// Predicted milliseconds until First-Fresnel-Zone intrusion (`TTA_CLEAR_LOS_MS = 0xFFFF` if clear).
    pub tta_blockage_ms: u16,
    /// Peak NLoS occlusion probability within lookahead horizon in Q15 (`0..=32767` -> `0.0..=1.0`).
    pub p_nlos_q15: u16,
    /// Minimum predicted 3D radial clearance (`m`) between obstacle center and LoS ray segment.
    pub min_ray_clearance_m: f32,
    /// Required First-Fresnel + obstacle radius threshold (`m`) at the point of closest approach.
    pub fresnel_threshold_m: f32,
    /// Class of the most threatening dynamic occluder (`Clutter` if clear).
    pub occluder_class: TargetClass,
    /// Track ID of the most threatening occluder (`0` if clear).
    pub occluder_track_id: u32,
}

impl Default for FresnelBlockageForecast {
    fn default() -> Self {
        Self {
            tta_blockage_ms: TTA_CLEAR_LOS_MS,
            p_nlos_q15: 0,
            min_ray_clearance_m: f32::INFINITY,
            fresnel_threshold_m: 0.0,
            occluder_class: TargetClass::Clutter,
            occluder_track_id: 0,
        }
    }
}

/// Evaluates continuous-time 3D kinematic trajectories $\hat{\mathbf{p}}_k(t) = \hat{\mathbf{p}}_k + t \hat{\mathbf{v}}_k$
/// over $t \in [0, \text{horizon\_s}]$ against the 3D LoS ray segment $\overline{\mathbf{g}\mathbf{u}}$ (`0` allocs).
///
/// If a tracked target corresponds to the UE itself (`Some(ue_self_track_id)`), that track is excluded
/// from self-occlusion.
pub fn predict_3d_fresnel_blockage(
    gnb_pos_m: [f32; 3],
    ue_pos_m: [f32; 3],
    ue_self_track_id: Option<u32>,
    obstacles: &[FusedTarget3d],
    radio: &IsacRadioProfile,
    horizon_s: f32,
) -> FresnelBlockageForecast {
    let seg = [
        ue_pos_m[0] - gnb_pos_m[0],
        ue_pos_m[1] - gnb_pos_m[1],
        ue_pos_m[2] - gnb_pos_m[2],
    ];
    let link_len_sq = seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2];
    if link_len_sq < 1e-3 {
        return FresnelBlockageForecast::default();
    }
    let link_len = link_len_sq.sqrt();
    let d_hat = [seg[0] / link_len, seg[1] / link_len, seg[2] / link_len];
    let wavelength_m = radio.wavelength_m();
    let tmax = horizon_s.max(0.005);

    let mut best = FresnelBlockageForecast::default();

    for obs in obstacles {
        if Some(obs.track_id) == ue_self_track_id || obs.target_class == TargetClass::Clutter {
            continue;
        }

        // Vector from gNB to obstacle at `t = 0`: `r0 = p_obs - g`.
        let r0 = [
            obs.pos_m[0] - gnb_pos_m[0],
            obs.pos_m[1] - gnb_pos_m[1],
            obs.pos_m[2] - gnb_pos_m[2],
        ];
        // Perpendicular component of `r0` and `v` relative to unit link axis `d_hat`:
        // `r_perp(t) = r0_perp + t * v_perp`.
        let r0_proj = r0[0] * d_hat[0] + r0[1] * d_hat[1] + r0[2] * d_hat[2];
        let v_proj =
            obs.vel_mps[0] * d_hat[0] + obs.vel_mps[1] * d_hat[1] + obs.vel_mps[2] * d_hat[2];

        let r0_perp = [
            r0[0] - r0_proj * d_hat[0],
            r0[1] - r0_proj * d_hat[1],
            r0[2] - r0_proj * d_hat[2],
        ];
        let v_perp = [
            obs.vel_mps[0] - v_proj * d_hat[0],
            obs.vel_mps[1] - v_proj * d_hat[1],
            obs.vel_mps[2] - v_proj * d_hat[2],
        ];

        let v_perp_sq = v_perp[0] * v_perp[0] + v_perp[1] * v_perp[1] + v_perp[2] * v_perp[2];

        // Time `t_star in [0, tmax]` minimizing `||r_perp(t)||^2`:
        let t_star = if v_perp_sq < 1e-6 {
            0.0
        } else {
            let dot = r0_perp[0] * v_perp[0] + r0_perp[1] * v_perp[1] + r0_perp[2] * v_perp[2];
            (-dot / v_perp_sq).clamp(0.0, tmax)
        };

        // Check longitudinal projection `s(t_star)` along segment `(0, link_len)`.
        let s_along = r0_proj + t_star * v_proj;
        if s_along <= 0.2 || s_along >= (link_len - 0.2) {
            continue;
        }

        let rx = r0_perp[0] + t_star * v_perp[0];
        let ry = r0_perp[1] + t_star * v_perp[1];
        let rz = r0_perp[2] + t_star * v_perp[2];
        let clearance_m = (rx * rx + ry * ry + rz * rz).sqrt();

        // First Fresnel Zone radius at distance `s_along`: `sqrt(lambda * s * (D - s) / D)`.
        let fresnel_r1 = ((wavelength_m * s_along * (link_len - s_along)) / link_len)
            .max(0.0)
            .sqrt();
        let threshold_m = fresnel_r1 + obs.target_class.effective_blockage_radius_m();

        // Smooth probabilistic NLoS score combining CRLB tracking uncertainty `sigma_pos`.
        let sigma = obs.crlb_3d_rmse_m.clamp(0.15, 2.0);
        let z_margin = (threshold_m - clearance_m) / sigma;
        let prob = (1.0 / (1.0 + (-1.8 * z_margin).exp())) * obs.confidence.clamp(0.5, 1.0);
        let p_q15 = (prob * 32_767.0).round().clamp(0.0, 32_767.0) as u16;

        // Compute entry time into Fresnel zone (`||r_perp(t_enter)|| == threshold_m`), if approaching.
        let t_enter_s = if clearance_m <= threshold_m {
            let r0_dist =
                (r0_perp[0] * r0_perp[0] + r0_perp[1] * r0_perp[1] + r0_perp[2] * r0_perp[2])
                    .sqrt();
            if r0_dist <= threshold_m || v_perp_sq < 1e-6 {
                0.0
            } else {
                // Quadratic root `||r0_perp + t * v_perp||^2 = threshold_m^2` prior to `t_star`
                let b_half =
                    r0_perp[0] * v_perp[0] + r0_perp[1] * v_perp[1] + r0_perp[2] * v_perp[2];
                let c = (r0_dist * r0_dist) - (threshold_m * threshold_m);
                let disc = (b_half * b_half - v_perp_sq * c).max(0.0);
                ((-b_half - disc.sqrt()) / v_perp_sq).clamp(0.0, t_star)
            }
        } else {
            t_star
        };

        let tta_ms = if p_q15 >= 4_096 {
            (t_enter_s * 1_000.0).round().clamp(0.0, 65_534.0) as u16
        } else {
            TTA_CLEAR_LOS_MS
        };

        if p_q15 > best.p_nlos_q15 {
            best = FresnelBlockageForecast {
                tta_blockage_ms: tta_ms,
                p_nlos_q15: p_q15,
                min_ray_clearance_m: clearance_m,
                fresnel_threshold_m: threshold_m,
                occluder_class: obs.target_class,
                occluder_track_id: obs.track_id,
            };
        }
    }

    best
}

/// Atomically publishes `Kovara`'s 3D UE/target kinematics and Fresnel blockage forecast into
/// [`ZevrikStateTable`] via `upsert_with` (`0` heap allocations, never clobbers `Kymara` RBIR SINR!).
#[inline]
pub fn publish_kovara_spatial_to_zevrik(
    session_id: u64,
    ue_pos_m: [f32; 3],
    ue_speed_mps: f32,
    radio: &IsacRadioProfile,
    forecast: &FresnelBlockageForecast,
    table: &ZevrikStateTable,
) -> Result<u64, SeqlockError> {
    let doppler_hz = ((2.0 * ue_speed_mps.abs()) / radio.wavelength_m())
        .round()
        .clamp(0.0, 65_535.0) as u16;
    let pos_dm = [
        (ue_pos_m[0] * 10.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
        (ue_pos_m[1] * 10.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
        (ue_pos_m[2] * 10.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16,
    ];
    let now_ns = tai_now_ns();

    let (_, gen) = table.upsert_with(session_id, |prev| {
        let mut st = prev.unwrap_or(ZevrikLinkState {
            session_id,
            next_tbs_bytes: 16_384,
            ..ZevrikLinkState::default()
        });
        st.pos_xyz_dm = pos_dm;
        st.doppler_hz_u16 = doppler_hz;
        st.tta_blockage_ms = forecast.tta_blockage_ms;
        st.p_nlos_q15 = forecast.p_nlos_q15;
        st.target_class = forecast.occluder_class as u8;
        if forecast.p_nlos_q15 >= 16_384 {
            st.flags |= LINK_FLAG_NLOS_WARNING;
        } else {
            st.flags &= !LINK_FLAG_NLOS_WARNING;
        }
        st.tai_timestamp_ns = now_ns;
        st
    })?;

    Ok(gen)
}
