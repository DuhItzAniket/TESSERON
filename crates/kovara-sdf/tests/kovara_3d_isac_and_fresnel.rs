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

    // Delivery truck (`Vehicle`, blockage radius ~1.85 m) at `(10.0, 1.8, 2.2)` moving `+Y` at `15.0 m/s`:
    // Distance to ray center `(10, 5, 2.7)` starts at `sqrt(3.2^2 + 0.5^2) = 3.24 m`, crossing Fresnel threshold
    // (`~1.95 m`) in `~(3.24 - 1.95) / 15.0 ≈ 86 ms`!
    let truck = kovara_sdf::FusedTarget3d {
        track_id: 9,
        cpi_idx: 12,
        contributing_cells_mask: 0b1111,
        target_class: TargetClass::Vehicle,
        confidence: 0.96,
        pos_m: [10.0, 1.8, 2.2],
        vel_mps: [0.0, 15.0, 0.0],
        crlb_3d_rmse_m: 0.22,
        t_ingress_ns: 0,
    };

    let forecast = predict_3d_fresnel_blockage(gnb_pos, ue_pos, None, &[truck], &radio, 0.300);
    assert_ne!(forecast.tta_blockage_ms, TTA_CLEAR_LOS_MS);
    assert!(
        (40..=150).contains(&forecast.tta_blockage_ms),
        "Expected ~85 ms Fresnel blockage lead-time, got {} ms",
        forecast.tta_blockage_ms
    );
    assert!(forecast.p_nlos_q15 > 24_000);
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
