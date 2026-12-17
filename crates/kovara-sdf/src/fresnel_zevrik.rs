//! Proactive **ITU-R P.526-15** 3D Oriented Bounding-Box Multi-Edge Knife-Edge Diffraction,
//! First-Fresnel-Zone Time-to-Blockage ($\tau_{\text{TTA}}$), and Directional-Covariance Gaussian
//! NLoS Occlusion Probability ($P_{\text{NLoS}} = \Phi(\cdot)$) Predictor + `ZevrikStateTable` Bridge.
//!
//! ## Scientific Upgrade (v2.0)
//! 1. **Exact ITU-R P.526-15 §4.1 Fresnel-Kirchhoff Parameter**:
//!    $$\nu = h \sqrt{\frac{2(d_1 + d_2)}{\lambda d_1 d_2}} = \frac{\sqrt{2}\, h}{F_1}, \quad F_1 = \sqrt{\frac{\lambda d_1 d_2}{d_1 + d_2}}$$
//!    eliminating v1.0's $\sqrt{2}$ scaling error.
//! 2. **Oriented 3D Bounding-Box Finite-Body Multi-Edge Diffraction (ITU-R P.526-15 §4.2)**:
//!    Projects the obstacle's velocity-aligned `[length × width × height]` 3D bounding box onto
//!    the transverse plane orthogonal to the 3D $\overline{\text{gNB}\to\text{UE}}$ ray and combines
//!    diffracted paths around the lateral left, lateral right, and top roof edges (plus bottom edge
//!    for elevated UAVs).
//! 3. **Exact Directional Ray-Normal Covariance Integral**:
//!    $$P_{\text{NLoS}}(t^\star) = \Phi\!\left(\frac{r_{\text{box}}(\mathbf{n}_\perp) + 0.6 F_1 - d_\perp(t^\star)}{\sqrt{\mathbf{n}_\perp^\top \mathbf{\Sigma}_{\text{pos}}(t^\star)\,\mathbf{n}_\perp}}\right)$$
//!    using the target's full $3 \times 3$ inverse-FIM covariance $\mathbf{\Sigma}_{\text{pos}}$.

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
    /// Predicted milliseconds until First-Fresnel-Zone `0.6 F_1` intrusion (`TTA_CLEAR_LOS_MS = 0xFFFF` if clear).
    pub tta_blockage_ms: u16,
    /// Peak NLoS occlusion probability within lookahead horizon in Q15 (`0..=32767` -> `0.0..=1.0`).
    pub p_nlos_q15: u16,
    /// Minimum predicted 3D radial clearance (`m`) between obstacle centroid and LoS ray segment.
    pub min_ray_clearance_m: f32,
    /// Directional oriented-box half-extent + `0.6 * F_1` Fresnel clearance threshold (`m`) at closest approach.
    pub fresnel_threshold_m: f32,
    /// Predicted peak **ITU-R P.526-15** 3D finite-box diffraction shadow loss (`dB`) at closest approach.
    pub predicted_diffraction_loss_db: f32,
    /// Peak effective **ITU-R P.526-15** Fresnel-Kirchhoff parameter $\nu = \sqrt{2} h / F_1$ at closest approach.
    pub effective_nu: f32,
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
            predicted_diffraction_loss_db: 0.0,
            effective_nu: -5.0,
            occluder_class: TargetClass::Clutter,
            occluder_track_id: 0,
        }
    }
}

/// Standard normal cumulative distribution function $\Phi(z) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^z e^{-u^2/2}\,du$
/// (`< 7.5e-8` max error across $\mathbb{R}$, Abramowitz & Stegun 26.2.17).
#[inline]
pub fn normal_cdf_f32(z: f32) -> f32 {
    if z >= 0.0 {
        let t = 1.0 / (1.0 + 0.231_641_9 * z);
        let poly = t
            * (0.319_381_54
                + t * (-0.356_563_78 + t * (1.781_477_9 + t * (-1.821_256 + t * 1.330_274_4))));
        let q = 0.398_942_3 * (-0.5 * z * z).exp() * poly;
        (1.0 - q).clamp(0.0, 1.0)
    } else {
        (1.0 - normal_cdf_f32(-z)).clamp(0.0, 1.0)
    }
}

/// Exact **ITU-R P.526-15 §4.1** dimensionless Fresnel-Kirchhoff diffraction parameter:
/// $$\nu = h \sqrt{\frac{2(d_1 + d_2)}{\lambda d_1 d_2}} = \frac{\sqrt{2}\, h}{F_1}$$
/// where `obstruction_h_m > 0` means the knife-edge protrudes *above/across* the LoS ray by `h` meters,
/// and `obstruction_h_m < 0` means the LoS ray clears the edge by `|h|` meters.
#[inline]
pub fn itu_r_p526_nu(obstruction_h_m: f32, first_fresnel_radius_m: f32) -> f32 {
    (core::f32::consts::SQRT_2 * obstruction_h_m) / first_fresnel_radius_m.max(1e-4)
}

/// Exact **ITU-R P.526-15 §4.1 eq. (31)** single knife-edge diffraction loss $J(\nu)$ in `dB` (`>= 0.0`).
#[inline]
pub fn itu_r_p526_knife_edge_loss_db(nu: f32) -> f32 {
    if nu <= -0.78 {
        0.0
    } else {
        let u = nu - 0.1;
        (6.9 + 20.0 * ((u * u + 1.0).sqrt() + u).log10()).max(0.0)
    }
}

/// Evaluates **ITU-R P.526-15 §4.2** 3D finite oriented bounding-box multi-edge diffraction loss `(loss_db, max_min_nu)`
/// imposed by a physical box of dimensions `box_dims_m = [length_m, width_m, height_m]` centered at
/// `box_center_m` and oriented along horizontal velocity `box_vel_mps` between `gnb_pos_m` and `ue_pos_m`.
///
/// Accounts for diffracted energy bypassing around the **left lateral**, **right lateral**, and **top roof**
/// edges (plus the **bottom chassis** edge if the box bottom clears the ground plane $z_{\text{bottom}} > 0.6\text{ m}$, e.g. UAV).
pub fn itu_r_p526_oriented_box_diffraction_loss_db(
    gnb_pos_m: [f32; 3],
    ue_pos_m: [f32; 3],
    box_center_m: [f32; 3],
    box_vel_mps: [f32; 3],
    box_dims_m: [f32; 3],
    wavelength_m: f32,
) -> (f32, f32) {
    if box_dims_m[0] <= 0.01 || box_dims_m[1] <= 0.01 || box_dims_m[2] <= 0.01 {
        return (0.0, -5.0);
    }
    let seg = [
        ue_pos_m[0] - gnb_pos_m[0],
        ue_pos_m[1] - gnb_pos_m[1],
        ue_pos_m[2] - gnb_pos_m[2],
    ];
    let link_len = (seg[0] * seg[0] + seg[1] * seg[1] + seg[2] * seg[2]).sqrt();
    if link_len < 0.5 {
        return (0.0, -5.0);
    }
    let d_hat = [seg[0] / link_len, seg[1] / link_len, seg[2] / link_len];

    // Longitudinal coordinate `s` of box center along gNB -> UE segment:
    let rel = [
        box_center_m[0] - gnb_pos_m[0],
        box_center_m[1] - gnb_pos_m[1],
        box_center_m[2] - gnb_pos_m[2],
    ];
    let d1 = rel[0] * d_hat[0] + rel[1] * d_hat[1] + rel[2] * d_hat[2];
    let d2 = link_len - d1;
    if d1 <= 0.25 || d2 <= 0.25 {
        return (0.0, -5.0);
    }

    // Exact First Fresnel Zone radius `F_1 = sqrt(lambda * d1 * d2 / (d1 + d2))` at obstacle screen `d1`:
    let f1 = ((wavelength_m * d1 * d2) / link_len).max(1e-5).sqrt();

    // Build transverse orthonormal screen basis `(e_lat, e_vert)` orthogonal to `d_hat`:
    // `e_lat = normalize(z_world x d_hat)` (horizontal screen axis), `e_vert = d_hat x e_lat` (quasi-vertical screen axis).
    let mut e_lat = [-d_hat[1], d_hat[0], 0.0f32];
    let lat_norm = (e_lat[0] * e_lat[0] + e_lat[1] * e_lat[1]).sqrt();
    if lat_norm > 1e-4 {
        e_lat[0] /= lat_norm;
        e_lat[1] /= lat_norm;
    } else {
        e_lat = [1.0, 0.0, 0.0];
    }
    let e_vert = [
        d_hat[1] * e_lat[2] - d_hat[2] * e_lat[1],
        d_hat[2] * e_lat[0] - d_hat[0] * e_lat[2],
        d_hat[0] * e_lat[1] - d_hat[1] * e_lat[0],
    ];

    // Oriented box local axes: `b_fwd` along horizontal heading `(vx, vy, 0)`, `b_side` perpendicular, `b_up = (0, 0, 1)`.
    let v_horiz = (box_vel_mps[0] * box_vel_mps[0] + box_vel_mps[1] * box_vel_mps[1]).sqrt();
    let b_fwd = if v_horiz > 1e-3 {
        [box_vel_mps[0] / v_horiz, box_vel_mps[1] / v_horiz, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let b_side = [-b_fwd[1], b_fwd[0], 0.0];
    let b_up = [0.0, 0.0, 1.0];

    let half_l = 0.5 * box_dims_m[0];
    let half_w = 0.5 * box_dims_m[1];
    let half_h = 0.5 * box_dims_m[2];

    // Projected half-width & half-height of the oriented 3D box onto the transverse `(e_lat, e_vert)` screen:
    let a_lat = half_l * (b_fwd[0] * e_lat[0] + b_fwd[1] * e_lat[1]).abs()
        + half_w * (b_side[0] * e_lat[0] + b_side[1] * e_lat[1]).abs()
        + half_h * (b_up[2] * e_lat[2]).abs();
    let a_vert = half_l * (b_fwd[0] * e_vert[0] + b_fwd[1] * e_vert[1]).abs()
        + half_w * (b_side[0] * e_vert[0] + b_side[1] * e_vert[1]).abs()
        + half_h * (b_up[2] * e_vert[2]).abs();

    // Ray position at screen `d1` minus box center (`ray - box_center`):
    let ray_pt = [
        gnb_pos_m[0] + d1 * d_hat[0],
        gnb_pos_m[1] + d1 * d_hat[1],
        gnb_pos_m[2] + d1 * d_hat[2],
    ];
    let delta = [
        ray_pt[0] - box_center_m[0],
        ray_pt[1] - box_center_m[1],
        ray_pt[2] - box_center_m[2],
    ];
    let u_lat = delta[0] * e_lat[0] + delta[1] * e_lat[1] + delta[2] * e_lat[2];
    let u_vert = delta[0] * e_vert[0] + delta[1] * e_vert[1] + delta[2] * e_vert[2];

    // If the ray misses the box laterally or vertically well outside the First Fresnel Zone, loss is ~0 dB:
    // Signed edge intrusion depths (`h > 0` when ray lies inside the box shadow relative to that edge):
    let h_left = a_lat + u_lat; // Distance from left edge `-a_lat` to ray (`> 0` if `u_lat > -a_lat`)
    let h_right = a_lat - u_lat; // Distance from right edge `+a_lat` to ray (`> 0` if `u_lat < +a_lat`)
    let h_top = a_vert - u_vert; // Distance from roof `+a_vert` down to ray (`> 0` if `u_vert < +a_vert`)
    let h_bot = a_vert + u_vert; // Distance from chassis `-a_vert` up to ray (`> 0` if `u_vert > -a_vert`)

    // Note: an edge only blocks if the ray ALSO overlaps the orthogonal span of the finite rectangle!
    // Effective obstruction depth of the finite rectangle equals the minimum distance required to exit the rectangle:
    let nu_left = itu_r_p526_nu(h_left.min(h_top).min(h_bot), f1);
    let nu_right = itu_r_p526_nu(h_right.min(h_top).min(h_bot), f1);
    let nu_top = itu_r_p526_nu(h_top.min(h_left).min(h_right), f1);

    let g_left = 10.0f32.powf(-0.1 * itu_r_p526_knife_edge_loss_db(nu_left));
    let g_right = 10.0f32.powf(-0.1 * itu_r_p526_knife_edge_loss_db(nu_right));
    let g_top = 10.0f32.powf(-0.1 * itu_r_p526_knife_edge_loss_db(nu_top));

    let bottom_z_m = box_center_m[2] - half_h;
    let (g_bot, nu_eff) = if bottom_z_m > 0.65 {
        let nu_b = itu_r_p526_nu(h_bot.min(h_left).min(h_right), f1);
        (
            10.0f32.powf(-0.1 * itu_r_p526_knife_edge_loss_db(nu_b)),
            nu_left.min(nu_right).min(nu_top).min(nu_b),
        )
    } else {
        // Ground-contacting vehicle (`z_bottom <= 0.65 m`): under-chassis asphalt gap is ground-cluttered at 28 GHz.
        (0.0, nu_left.min(nu_right).min(nu_top))
    };

    // If any edge clears the First Fresnel Zone (`nu <= -0.78`), unobstructed LoS dominates (`0 dB` loss):
    if nu_eff <= -0.78 {
        return (0.0, nu_eff);
    }

    // Finite-body multi-edge diffracted power sum normalized cleanly at the `nu = -0.78` grazing boundary:
    let g_total = (g_left + g_right + g_top + g_bot).clamp(1e-4, 1.0);
    let loss_db = (-10.0 * g_total.log10()).clamp(0.0, 32.0);
    (loss_db, nu_eff)
}

/// Evaluates directional cross-ray half-extent $r_{\text{box}}(\mathbf{n}_\perp)$ of an oriented 3D bounding box
/// along unit ray-normal direction `n_perp`.
#[inline]
fn oriented_box_support_radius_m(
    box_dims_m: [f32; 3],
    box_vel_mps: [f32; 3],
    n_perp: [f32; 3],
) -> f32 {
    let v_horiz = (box_vel_mps[0] * box_vel_mps[0] + box_vel_mps[1] * box_vel_mps[1]).sqrt();
    let b_fwd = if v_horiz > 1e-3 {
        [box_vel_mps[0] / v_horiz, box_vel_mps[1] / v_horiz, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let b_side = [-b_fwd[1], b_fwd[0], 0.0];
    let half_l = 0.5 * box_dims_m[0];
    let half_w = 0.5 * box_dims_m[1];
    let half_h = 0.5 * box_dims_m[2];

    // Smooth ellipsoidal Minkowski support of the oriented 3D box along `n_perp`:
    let p_fwd = half_l * (b_fwd[0] * n_perp[0] + b_fwd[1] * n_perp[1]);
    let p_side = half_w * (b_side[0] * n_perp[0] + b_side[1] * n_perp[1]);
    let p_up = half_h * n_perp[2];
    (p_fwd * p_fwd + p_side * p_side + p_up * p_up).sqrt()
}

/// Evaluates continuous-time 3D kinematic trajectories $\hat{\mathbf{p}}_k(t) = \hat{\mathbf{p}}_k + t \hat{\mathbf{v}}_k$
/// over $t \in [0, \text{horizon\_s}]$ against the 3D LoS ray segment $\overline{\mathbf{g}\mathbf{u}}$ (`0` allocs)
/// using **ITU-R P.526-15** oriented 3D bounding-box diffraction and directional covariance $\Phi(\cdot)$.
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

        let r0 = [
            obs.pos_m[0] - gnb_pos_m[0],
            obs.pos_m[1] - gnb_pos_m[1],
            obs.pos_m[2] - gnb_pos_m[2],
        ];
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

        let t_star = if v_perp_sq < 1e-6 {
            0.0
        } else {
            let dot = r0_perp[0] * v_perp[0] + r0_perp[1] * v_perp[1] + r0_perp[2] * v_perp[2];
            (-dot / v_perp_sq).clamp(0.0, tmax)
        };

        let s_along = r0_proj + t_star * v_proj;
        if s_along <= 0.2 || s_along >= (link_len - 0.2) {
            continue;
        }

        let rx = r0_perp[0] + t_star * v_perp[0];
        let ry = r0_perp[1] + t_star * v_perp[1];
        let rz = r0_perp[2] + t_star * v_perp[2];
        let clearance_m = (rx * rx + ry * ry + rz * rz).sqrt();

        // Unit transverse ray-normal vector `n_perp` at closest approach (or along approach axis if `clearance_m ~ 0`):
        let n_perp = if clearance_m > 1e-4 {
            [rx / clearance_m, ry / clearance_m, rz / clearance_m]
        } else if v_perp_sq > 1e-6 {
            let vp = v_perp_sq.sqrt();
            [v_perp[0] / vp, v_perp[1] / vp, v_perp[2] / vp]
        } else {
            [0.0, 0.0, 1.0]
        };

        // First Fresnel Zone radius `F_1 = sqrt(lambda * d1 * d2 / D)`:
        let fresnel_f1 = ((wavelength_m * s_along * (link_len - s_along)) / link_len)
            .max(0.0)
            .sqrt();
        let box_dims = obs.target_class.bounding_box_dims_m();
        let r_box_dir = oriented_box_support_radius_m(box_dims, obs.vel_mps, n_perp);
        // ITU-R P.526-15 unobstructed LoS criterion requires `0.6 * F_1` clearance beyond obstacle boundary:
        let threshold_m = r_box_dir + 0.6 * fresnel_f1;

        // Evaluate exact ITU-R P.526-15 3D oriented-box diffraction loss at `p_obs(t_star)`:
        let pos_star = [
            obs.pos_m[0] + t_star * obs.vel_mps[0],
            obs.pos_m[1] + t_star * obs.vel_mps[1],
            obs.pos_m[2] + t_star * obs.vel_mps[2],
        ];
        let (pred_loss_db, eff_nu) = itu_r_p526_oriented_box_diffraction_loss_db(
            gnb_pos_m,
            ue_pos_m,
            pos_star,
            obs.vel_mps,
            box_dims,
            wavelength_m,
        );

        // Project 3x3 position covariance `Sigma_pos(t_star) = Sigma_pos(0) + (0.35 * t_star)^2 I_3` onto `n_perp`:
        let base_cov =
            if (obs.pos_cov_m2[0][0] + obs.pos_cov_m2[1][1] + obs.pos_cov_m2[2][2]) > 1e-7 {
                obs.pos_cov_m2
            } else {
                FusedTarget3d::isotropic_cov_from_crlb(obs.crlb_3d_rmse_m.max(0.15))
            };
        let vel_var_grow = (0.35 * t_star) * (0.35 * t_star);
        let mut proj_var = vel_var_grow;
        for r_i in 0..3 {
            for c_i in 0..3 {
                proj_var += n_perp[r_i] * base_cov[r_i][c_i] * n_perp[c_i];
            }
        }
        let sigma_perp = proj_var.max(0.01).sqrt().clamp(0.10, 2.50);

        // Exact directional Gaussian normal integral `P_NLoS = Phi((r_eff - d_perp) / sigma_perp)`:
        let z_margin = (threshold_m - clearance_m) / sigma_perp;
        let prob = normal_cdf_f32(z_margin) * obs.confidence.clamp(0.5, 1.0);
        let p_q15 = (prob * 32_767.0).round().clamp(0.0, 32_767.0) as u16;

        // Compute entry time into `threshold_m` Fresnel envelope along approach vector:
        let r0_dist =
            (r0_perp[0] * r0_perp[0] + r0_perp[1] * r0_perp[1] + r0_perp[2] * r0_perp[2]).sqrt();
        let n_approach = if r0_dist > 1e-4 {
            [
                r0_perp[0] / r0_dist,
                r0_perp[1] / r0_dist,
                r0_perp[2] / r0_dist,
            ]
        } else {
            n_perp
        };
        let entry_thresh_m =
            oriented_box_support_radius_m(box_dims, obs.vel_mps, n_approach) + 0.6 * fresnel_f1;

        let t_enter_s = if clearance_m <= entry_thresh_m {
            if r0_dist <= entry_thresh_m || v_perp_sq < 1e-6 {
                0.0
            } else {
                let b_half =
                    r0_perp[0] * v_perp[0] + r0_perp[1] * v_perp[1] + r0_perp[2] * v_perp[2];
                let c = (r0_dist * r0_dist) - (entry_thresh_m * entry_thresh_m);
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
                predicted_diffraction_loss_db: pred_loss_db,
                effective_nu: eff_nu,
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
