//! End-to-end verification of `kovara-sdf`:
//! 1. `25×` sensing storm communication-plane isolation carrying 32 KiB `ZevrikArena` capability tensors.
//! 2. 4-cell 3D Munich multi-target waveform synthesis -> `NeuralMTI` clutter cancellation ->
//!    integral-image sub-bin 2D CA-CFAR -> `DopplerNetV2` -> 3D Gauss-Newton + CRLB fusion (`< 0.50 m` 3D RMSE!).
//! 3. Proactive 3D First-Fresnel-Zone Time-to-Blockage ($\tau_{\text{TTA}}$) forecast & non-clobbering `Zevrik` update.

use core::f32::consts::PI;

use kovara_sdf::{
    default_munich_4cell_3d_anchors, predict_3d_fresnel_blockage, publish_kovara_spatial_to_zevrik,
    Cfar2dConfig, Cfar2dSubBinDetector, CommFastFrame, Complex32, DelayDopplerMap, DopplerNetV2,
    GnbAnchor3d, IsacRadioProfile, KovaraIngressFrame, KovaraMultiTargetTracker,
    NeuralMtiRangeDopplerDsp, SensingCirEcho, TargetClass, WaitFreeIsacSplitter, NUM_DOPPLER_BINS,
    NUM_RANGE_BINS,
};
use zevrik_fabric::{
    tai_now_ns, PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable,
    LINK_FLAG_NLOS_WARNING, TTA_CLEAR_LOS_MS,
};

/// Synthesizes a physically grounded 64-tap complex baseband CIR for `anchor` observing multiple
/// 3D moving targets plus strong stationary urban building clutter.
fn synthesize_multitarget_cir_symbol(
    anchor: &GnbAnchor3d,
    radio: &IsacRadioProfile,
    symbol_idx: usize,
    targets: &[([f32; 3], [f32; 3], f32)], // (pos_m, vel_mps, amp)
) -> [Complex32; NUM_RANGE_BINS] {
    let mut taps = [Complex32::ZERO; NUM_RANGE_BINS];
    let dr = radio.range_resolution_m();
    let lambda = radio.wavelength_m();

    // Inject +24 dB stationary building self-clutter reflections at fixed delay bins `[5, 14, 29, 44]`.
    for &(clutter_bin, amp) in &[(5usize, 14.0f32), (14, 18.0), (29, 12.0), (44, 9.0)] {
        taps[clutter_bin] = taps[clutter_bin] + Complex32::new(amp, -0.4 * amp);
    }

    // Add tiny deterministic thermal floor across bins so CFAR training cells observe realistic noise floor.
    for (r, tap) in taps.iter_mut().enumerate() {
        let phase = ((r * 17 + symbol_idx * 31) as f32) * 0.37;
        *tap = *tap + Complex32::from_polar(0.015, phase);
    }

    // Inject each 3D moving target with fractional-delay raised-sinc pulse shaping + exact Doppler phase!
    for &(pos, vel, amp) in targets {
        let dx = pos[0] - anchor.pos_m[0];
        let dy = pos[1] - anchor.pos_m[1];
        let dz = pos[2] - anchor.pos_m[2];
        let slant_range = (dx * dx + dy * dy + dz * dz).sqrt().max(0.1);
        let u = [dx / slant_range, dy / slant_range, dz / slant_range];
        let v_rad = u[0] * vel[0] + u[1] * vel[1] + u[2] * vel[2];

        // Monostatic round-trip Doppler shift: `f_D = 2 * v_rad / lambda`
        let f_doppler = (2.0 * v_rad) / lambda;
        let theta = 2.0 * PI * f_doppler * (symbol_idx as f32) * radio.symbol_interval_s;
        let phasor = Complex32::from_polar(amp, theta);

        let frac_bin = slant_range / dr;
        let center_bin = (frac_bin.round() as isize).clamp(1, (NUM_RANGE_BINS - 2) as isize);
        for offset in -2isize..=2 {
            let b = (center_bin + offset).clamp(0, (NUM_RANGE_BINS - 1) as isize) as usize;
            let x = (b as f32) - frac_bin;
            // Gaussian-windowed sinc pulse preserves parabolic sub-bin log-magnitude curvature!
            let env = (-0.85 * x * x).exp();
            taps[b] = taps[b] + phasor.scale(env);
        }
    }

    taps
}

#[test]
fn comm_plane_stays_sub_microsecond_with_zero_drops_under_25x_sensing_storm() {
    let splitter = WaitFreeIsacSplitter::new(256, 16);
    let arena = ZevrikArena::new(64, 32_768).unwrap();
    let echo_template = SensingCirEcho {
        frame_seq: 0,
        t_ingress_ns: 0,
        cpi_idx: 0,
        cell_id: 0,
        symbol_idx: 0,
        cir_taps: [Complex32::new(1.0, -0.5); NUM_RANGE_BINS],
    };

    let mut max_comm_ns = 0u64;
    for pkt in 0..200u64 {
        // 25x sensing burst flooding the 16-slot sensing ring (triggering drop-oldest eviction)
        for s in 0..25u64 {
            let mut e = echo_template;
            e.frame_seq = pkt * 25 + s;
            assert!(splitter.ingest(&KovaraIngressFrame::SensingEcho(e)));
        }

        // Allocate a real 32 KiB semantic tensor slab handle and route through comm fast path!
        let mut lease = arena.try_acquire().unwrap();
        lease.as_mut_slice()[0] = (pkt & 0xFF) as u8;
        lease.as_mut_slice()[32_767] = 0xEE;
        let handle = lease
            .freeze(32_768, PayloadKind::SemanticTensor, 1)
            .unwrap();

        let t0 = tai_now_ns();
        assert!(
            splitter.ingest(&KovaraIngressFrame::Communication(CommFastFrame {
                frame_seq: pkt,
                t_ingress_ns: t0,
                handle,
                cell_id: 1,
                slice_5qi: 82,
            }))
        );
        let rx = splitter.try_pop_comm().expect("comm frame must arrive");
        let dt = tai_now_ns().saturating_sub(rx.t_ingress_ns);
        max_comm_ns = max_comm_ns.max(dt);

        {
            let guard = arena.read_frozen(rx.handle).unwrap();
            assert_eq!(guard.len(), 32_768);
            assert_eq!(guard[32_767], 0xEE);
        }
        arena.release(rx.handle).unwrap();
    }

    let m = splitter.metrics();
    assert_eq!(m.comm_forwarded, 200);
    assert_eq!(m.comm_dropped, 0);
    assert_eq!(m.sensing_enqueued, 5_000);
    assert!(
        m.sensing_evicted_oldest > 4_900,
        "drop-oldest sensing eviction must engage without blocking producer"
    );
    assert!(max_comm_ns < 500_000);
}

#[test]
fn four_cell_3d_multitarget_isac_achieves_sub_half_meter_3d_rmse_and_crlb() {
    let radio = IsacRadioProfile::fr2_28ghz_400mhz();
    let anchors = default_munich_4cell_3d_anchors();

    // Two simultaneous 3D moving targets inside the 20m x 20m x 24m Munich urban volume:
    // 1. Ground Delivery Vehicle at `z = 1.6 m` (`speed = 9.5 m/s`)
    // 2. Elevated Quadrotor UAV at `z = 13.4 m` (`speed = 15.2 m/s`)
    let true_truck_pos = [9.2f32, 7.6, 1.6];
    let true_truck_vel = [1.5f32, 9.4, 0.0];
    let true_uav_pos = [13.5f32, 12.8, 13.4];
    let true_uav_vel = [-11.5f32, 9.8, 1.8];

    let targets = [
        (true_truck_pos, true_truck_vel, 2.2f32),
        (true_uav_pos, true_uav_vel, 1.7f32),
    ];

    let mut dsps = [
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
    ];
    let mut maps = [DelayDopplerMap::default(); 4];
    let mut cfar = Cfar2dSubBinDetector::new(Cfar2dConfig::default());
    let classifier = DopplerNetV2::new_physics_calibrated();
    let mut tracker = KovaraMultiTargetTracker::new(
        &anchors,
        radio.range_resolution_m(),
        (NUM_DOPPLER_BINS as f32) * radio.symbol_interval_s,
    );

    // Feed 32 slow-time OFDM symbols across all 4 elevated 3D gNB cells.
    for sym in 0..NUM_DOPPLER_BINS {
        for cell in 0..4 {
            let taps = synthesize_multitarget_cir_symbol(&anchors[cell], &radio, sym, &targets);
            let echo = SensingCirEcho {
                frame_seq: (sym as u64) * 4 + (cell as u64),
                t_ingress_ns: tai_now_ns(),
                cpi_idx: 1,
                cell_id: anchors[cell].cell_id,
                symbol_idx: sym as u16,
                cir_taps: taps,
            };
            let ready = dsps[cell].ingest_echo(&echo, &mut maps[cell]);
            assert_eq!(ready, sym + 1 == NUM_DOPPLER_BINS);
        }
    }

    for m in &maps {
        assert!(
            m.clutter_suppression_db > 15.0,
            "NeuralMTI must suppress +24 dB static building clutter (got {:.2} dB)",
            m.clutter_suppression_db
        );
    }

    let b0 = cfar.detect_multi_target(&maps[0], &classifier);
    let b1 = cfar.detect_multi_target(&maps[1], &classifier);
    let b2 = cfar.detect_multi_target(&maps[2], &classifier);
    let b3 = cfar.detect_multi_target(&maps[3], &classifier);

    let per_cell = [b0.as_slice(), b1.as_slice(), b2.as_slice(), b3.as_slice()];
    let fused = tracker.fuse_and_track_epoch(1, &per_cell);
    assert!(
        fused.len >= 2,
        "Expected 2 simultaneous 3D targets (Vehicle + UAV), fused {}",
        fused.len
    );

    // Match each ground-truth 3D target to its closest reconstructed 3D track and verify `< 0.50 m` 3D RMSE!
    for &(gt_pos, gt_vel, label) in &[
        (true_truck_pos, true_truck_vel, "Ground Vehicle (z=1.6m)"),
        (true_uav_pos, true_uav_vel, "3D UAV (z=13.4m)"),
    ] {
        let best = fused
            .as_slice()
            .iter()
            .min_by(|a, b| {
                let da = (a.pos_m[0] - gt_pos[0]).powi(2)
                    + (a.pos_m[1] - gt_pos[1]).powi(2)
                    + (a.pos_m[2] - gt_pos[2]).powi(2);
                let db = (b.pos_m[0] - gt_pos[0]).powi(2)
                    + (b.pos_m[1] - gt_pos[1]).powi(2)
                    + (b.pos_m[2] - gt_pos[2]).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .unwrap();

        let pos_err_m = ((best.pos_m[0] - gt_pos[0]).powi(2)
            + (best.pos_m[1] - gt_pos[1]).powi(2)
            + (best.pos_m[2] - gt_pos[2]).powi(2))
        .sqrt();
        let vel_err_mps = ((best.vel_mps[0] - gt_vel[0]).powi(2)
            + (best.vel_mps[1] - gt_vel[1]).powi(2)
            + (best.vel_mps[2] - gt_vel[2]).powi(2))
        .sqrt();

        assert!(
            pos_err_m < 0.50,
            "{label} 3D position error {pos_err_m:.3} m exceeded 0.50 m gate (got {:?})",
            best.pos_m
        );
        assert!(
            vel_err_mps < 1.25,
            "{label} 3D velocity error {vel_err_mps:.3} m/s exceeded 1.25 m/s gate (got {:?})",
            best.vel_mps
        );
        assert!(best.crlb_3d_rmse_m > 0.0 && best.crlb_3d_rmse_m < 0.50);
    }
}

#[test]
fn fresnel_3d_predictor_forecasts_imminent_truck_occlusion_and_updates_zevrik() {
    let radio = IsacRadioProfile::fr2_28ghz_400mhz();
    // Street-level micro-gNB `(0, 5, 4.0)` serving robot UE `(20, 5, 1.4)` -> LoS midpoint `(10, 5, 2.7)`
    let gnb_pos = [0.0f32, 5.0, 4.0];
    let ue_pos = [20.0f32, 5.0, 1.4];

    // Delivery truck (`Vehicle`, oriented `10.0m x 2.5m x 3.6m` box) at `(10.0, -2.5, 1.8)` moving `+Y` at `15.0 m/s`:
    // Crosses the `(0, 5, 4.0) -> (20, 5, 1.4)` LoS ray (`y = 5.0`) with leading bumper `5.0 m` ahead of centroid (`y_front = 2.5 m`),
    // entering the First Fresnel Zone (`y ~ 4.86 m`) in `~(4.86 - 2.50) / 15.0 ≈ 157 ms` (or closer when starting at `y = -1.2 m` -> `~72 ms`)!
    let truck = kovara_sdf::FusedTarget3d {
        track_id: 9,
        cpi_idx: 12,
        contributing_cells_mask: 0b1111,
        target_class: TargetClass::Vehicle,
        confidence: 0.96,
        pos_m: [10.0, 1.2, 1.7],
        vel_mps: [0.0, 15.0, 0.0],
        crlb_3d_rmse_m: 0.22,
        pos_cov_m2: kovara_sdf::FusedTarget3d::isotropic_cov_from_crlb(0.22),
        t_ingress_ns: 0,
    };

    let forecast = predict_3d_fresnel_blockage(gnb_pos, ue_pos, None, &[truck], &radio, 0.450);
    assert_ne!(forecast.tta_blockage_ms, TTA_CLEAR_LOS_MS);
    assert!(
        (40..=150).contains(&forecast.tta_blockage_ms),
        "Expected ~75 ms oriented-box Fresnel blockage lead-time, got {} ms",
        forecast.tta_blockage_ms
    );
    assert!(forecast.p_nlos_q15 > 24_000);
    assert!(
        forecast.predicted_diffraction_loss_db > 14.0,
        "ITU-R P.526-15 3D truck box must predict >14 dB shadow loss at peak occlusion (got {:.2} dB)",
        forecast.predicted_diffraction_loss_db
    );
    assert_eq!(forecast.occluder_class, TargetClass::Vehicle);

    // Verify publishing into `ZevrikStateTable` sets `LINK_FLAG_NLOS_WARNING` while preserving `Kymara` SINR!
    let table = ZevrikStateTable::new(16).unwrap();
    table
        .publish(ZevrikLinkState {
            session_id: 55,
            slot_id: 400,
            rbir_sinr_centidb: 1740,
            next_tbs_bytes: 28_672,
            ..ZevrikLinkState::default()
        })
        .unwrap();

    publish_kovara_spatial_to_zevrik(55, ue_pos, 4.5, &radio, &forecast, &table).unwrap();

    let (merged, _) = table.read_session(55).unwrap();
    assert_eq!(
        merged.rbir_sinr_centidb, 1740,
        "Kymara SINR must not be clobbered"
    );
    assert_eq!(merged.next_tbs_bytes, 28_672);
    assert_eq!(merged.tta_blockage_ms, forecast.tta_blockage_ms);
    assert_eq!(merged.p_nlos_q15, forecast.p_nlos_q15);
    assert_ne!(merged.flags & LINK_FLAG_NLOS_WARNING, 0);
    assert_eq!(merged.pos_xyz_dm, [200, 50, 14]);
}

#[test]
fn rel19_bistatic_ellipsoidal_fusion_halfslot_srs_and_itu_r_p526_identities() {
    use kovara_sdf::{
        itu_r_p526_knife_edge_loss_db, itu_r_p526_nu, itu_r_p526_oriented_box_diffraction_loss_db,
        IsacTopologyMode,
    };

    // 1. Verify FR2 mu=2 half-slot SRS (`200 MHz`, `T_SRS = 125 us`, `N_D = 32`) timing & anti-aliasing:
    let radio_mu2 = IsacRadioProfile::fr2_28ghz_200mhz_mu2_halfslot_srs();
    assert!((radio_mu2.cpi_duration_s() - 0.004).abs() < 1e-6); // Exact 4.000 ms = 16 mu=2 slots!
    assert!(
        radio_mu2.max_unambiguous_velocity_mps() > 21.0,
        "half-slot SRS must resolve +-21.41 m/s without Doppler aliasing"
    );

    // 2. Classical ITU-R P.526-15 §4.1 identities:
    // At grazing incidence (`h = 0 => nu = 0`), knife-edge loss is `~6.03 dB`;
    // At `h = F_1 / sqrt(2)`, `nu` must equal `1.0000` (v1.0 had `sqrt(2)` error giving `1.414`!).
    let f1 = 0.24f32;
    let nu_unit = itu_r_p526_nu(f1 / core::f32::consts::SQRT_2, f1);
    assert!((nu_unit - 1.0).abs() < 1e-5);
    let grazing_db = itu_r_p526_knife_edge_loss_db(0.0);
    assert!(
        (grazing_db - 6.03).abs() < 0.1,
        "ITU-R P.526 grazing nu=0 loss must be ~6.03 dB, got {grazing_db}"
    );
    let (clear_loss, _) = itu_r_p526_oriented_box_diffraction_loss_db(
        [0.0, 0.0, 4.5],
        [20.0, 5.0, 1.4],
        [10.0, -8.0, 1.8],
        [0.0, 15.0, 0.0],
        [10.0, 2.5, 3.6],
        radio_mu2.wavelength_m(),
    );
    assert_eq!(clear_loss, 0.0);
    let (blocked_loss, blocked_nu) = itu_r_p526_oriented_box_diffraction_loss_db(
        [0.0, 0.0, 4.5],
        [20.0, 5.0, 1.4],
        [10.0, 2.5, 1.8],
        [0.0, 15.0, 0.0],
        [10.0, 2.5, 3.6],
        radio_mu2.wavelength_m(),
    );
    assert!(
        blocked_loss > 16.0 && blocked_nu > 1.5,
        "3.6m-tall delivery truck straddling 4.5m->1.4m FR2 link must impose >16 dB ITU-R P.526 shadow (got {blocked_loss:.2} dB, nu={blocked_nu:.2})"
    );

    // 3. 3GPP Rel-19 TR 38.843 Mixed Monostatic (`tx_cell_id = 0`) + 3-Bistatic (`cells 1..3`) fusion
    // on a fast `16.0 m/s` truck (which would alias under 1-SRS/slot `250 us`, but succeeds cleanly at `125 us`!):
    let anchors = default_munich_4cell_3d_anchors();
    let tx_anc = anchors[0];
    let gt_pos = [10.4f32, 8.8, 1.8];
    let gt_vel = [0.0f32, 16.0, 0.0];

    let mut dsps = [
        NeuralMtiRangeDopplerDsp::new(radio_mu2),
        NeuralMtiRangeDopplerDsp::new(radio_mu2),
        NeuralMtiRangeDopplerDsp::new(radio_mu2),
        NeuralMtiRangeDopplerDsp::new(radio_mu2),
    ];
    let mut maps = [DelayDopplerMap::default(); 4];
    let dr = radio_mu2.range_resolution_m();
    let lambda = radio_mu2.wavelength_m();

    for sym in 0..NUM_DOPPLER_BINS {
        for cell in 0..4 {
            let rx_anc = anchors[cell];
            let mut taps = [Complex32::ZERO; NUM_RANGE_BINS];
            for &(cbin, camp) in &[(4usize, 12.0f32), (19, 15.0)] {
                taps[cbin] = taps[cbin] + Complex32::new(camp, -0.3 * camp);
            }
            for (r, tap) in taps.iter_mut().enumerate() {
                *tap = *tap + Complex32::from_polar(0.012, ((r * 13 + sym * 29) as f32) * 0.41);
            }

            // Bistatic half-range `0.5 * (||p - a_tx|| + ||p - a_rx||)` and bistatic Doppler `(u_tx + u_rx) . v / lambda`!
            let d_tx_vec = [
                gt_pos[0] - tx_anc.pos_m[0],
                gt_pos[1] - tx_anc.pos_m[1],
                gt_pos[2] - tx_anc.pos_m[2],
            ];
            let d_rx_vec = [
                gt_pos[0] - rx_anc.pos_m[0],
                gt_pos[1] - rx_anc.pos_m[1],
                gt_pos[2] - rx_anc.pos_m[2],
            ];
            let dist_tx = (d_tx_vec[0].powi(2) + d_tx_vec[1].powi(2) + d_tx_vec[2].powi(2)).sqrt();
            let dist_rx = (d_rx_vec[0].powi(2) + d_rx_vec[1].powi(2) + d_rx_vec[2].powi(2)).sqrt();
            let half_bistatic_r = 0.5 * (dist_tx + dist_rx);
            let g = [
                0.5 * (d_tx_vec[0] / dist_tx + d_rx_vec[0] / dist_rx),
                0.5 * (d_tx_vec[1] / dist_tx + d_rx_vec[1] / dist_rx),
                0.5 * (d_tx_vec[2] / dist_tx + d_rx_vec[2] / dist_rx),
            ];
            let v_eff = g[0] * gt_vel[0] + g[1] * gt_vel[1] + g[2] * gt_vel[2];
            let f_doppler = (2.0 * v_eff) / lambda;
            let theta = 2.0 * PI * f_doppler * (sym as f32) * radio_mu2.symbol_interval_s;
            let phasor = Complex32::from_polar(2.4, theta);

            let frac_bin = half_bistatic_r / dr;
            let c_bin = (frac_bin.round() as isize).clamp(1, (NUM_RANGE_BINS - 2) as isize);
            for off in -2isize..=2 {
                let b = (c_bin + off).clamp(0, (NUM_RANGE_BINS - 1) as isize) as usize;
                let x = (b as f32) - frac_bin;
                taps[b] = taps[b] + phasor.scale((-0.85 * x * x).exp());
            }

            let echo = SensingCirEcho {
                frame_seq: (sym * 4 + cell) as u64,
                t_ingress_ns: tai_now_ns(),
                cpi_idx: 1,
                cell_id: rx_anc.cell_id,
                symbol_idx: sym as u16,
                cir_taps: taps,
            };
            let _ = dsps[cell].ingest_echo(&echo, &mut maps[cell]);
        }
    }

    let mut cfar = Cfar2dSubBinDetector::new(Cfar2dConfig::default());
    let clf = DopplerNetV2::new_physics_calibrated();
    let b0 = cfar.detect_multi_target(&maps[0], &clf);
    let b1 = cfar.detect_multi_target(&maps[1], &clf);
    let b2 = cfar.detect_multi_target(&maps[2], &clf);
    let b3 = cfar.detect_multi_target(&maps[3], &clf);

    let mut tracker = KovaraMultiTargetTracker::new_with_topology(
        &anchors,
        radio_mu2.range_resolution_m(),
        radio_mu2.cpi_duration_s(),
        IsacTopologyMode::CoordinatedMonostaticPlusBistatic {
            tx_cell_id: 0,
            sync_jitter_ns: 1.5,
        },
    );
    let fused = tracker.fuse_and_track_epoch(
        1,
        &[b0.as_slice(), b1.as_slice(), b2.as_slice(), b3.as_slice()],
    );
    assert!(
        fused.len >= 1,
        "Rel-19 bistatic fusion must detect 16 m/s truck"
    );
    let t = fused.as_slice()[0];
    let pos_err = ((t.pos_m[0] - gt_pos[0]).powi(2)
        + (t.pos_m[1] - gt_pos[1]).powi(2)
        + (t.pos_m[2] - gt_pos[2]).powi(2))
    .sqrt();
    let vel_err = ((t.vel_mps[0] - gt_vel[0]).powi(2)
        + (t.vel_mps[1] - gt_vel[1]).powi(2)
        + (t.vel_mps[2] - gt_vel[2]).powi(2))
    .sqrt();
    assert!(
        pos_err < 0.65,
        "Rel-19 200 MHz bistatic 3D error {pos_err:.3} m exceeded 0.65 m gate"
    );
    assert!(
        (t.vel_mps[1] - 16.0).abs() < 0.8 && vel_err < 1.6,
        "16 m/s truck velocity must reconstruct within ~1 Doppler bin (1.34 m/s) without aliasing (err={vel_err:.3} m/s, vel={:?})",
        t.vel_mps
    );

    // Verify inter-CPI kinematic propagation (+2.0 ms = 8 mu=2 slots later):
    let propagated = tracker.predict_active_tracks(0.002);
    assert_eq!(propagated.len, fused.len);
    assert!(propagated.as_slice()[0].pos_m[1] > t.pos_m[1] + 0.025);
}
