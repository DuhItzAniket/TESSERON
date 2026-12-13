use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use apsidal_du::{ApsidalEngine, ApsidalSandboxConfig, EMBEDDED_REFLEX_DAPP_WASM};
use collima_twin::{
    fresnel_te_reflection_28ghz, CollimaDtilCalibrator, CollimaHotSwapManager,
    CollimaResidualCollector, CollimaTwinBundle, EmMaterialParams, HarqResidualSample,
    SpatialPathResidualSample, TwinMaterialId,
};
use kymara_phy::{
    CudaStream, EngineSchema, HarqProcessBank, KymaraEngineBank, KymaraProfileId, KymaraSlotPool,
    OfdmGridShape, SampleDtype, F16,
};
use zevrik_fabric::{tai_now_ns, ZevrikStateTable, LINK_FLAG_TWIN_CALIBRATED};

fn build_initial_bundle(engine: &ApsidalEngine, shape: OfdmGridShape) -> CollimaTwinBundle {
    let kymara_bank =
        KymaraEngineBank::build_mock_bank(shape, SampleDtype::F16).expect("mock Kymara bank");
    let cwasm = engine
        .precompile_embedded_reflex_cwasm()
        .expect("precompile Apsidal .cwasm");
    let apsidal_module = engine
        .compile_wasm(EMBEDDED_REFLEX_DAPP_WASM)
        .expect("compile Apsidal module");

    CollimaTwinBundle {
        generation_id: 1,
        calibrated_at_tai_ns: tai_now_ns(),
        kymara_bank,
        apsidal_module,
        cwasm_bytes: cwasm.into_boxed_slice(),
        calibrated_nlos_beam_offset: 8,
        calibrated_nlos_gain_centidb: 0,
        em_materials: EmMaterialParams::uncalibrated_nominal_munich(),
    }
}

#[test]
fn concurrent_rcu_hot_swaps_drop_zero_out_of_100_000_open_loop_slots() {
    const OPEN_LOOP_SLOTS: usize = 100_000;
    const TARGET_SWAPS: usize = 8;

    let shape = OfdmGridShape::nr_pusch_compact();
    let apsidal_cfg = ApsidalSandboxConfig {
        active_slots: 4,
        spare_slots: 8,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let apsidal_engine = Arc::new(ApsidalEngine::new(apsidal_cfg).unwrap());
    let manager = Arc::new(CollimaHotSwapManager::new(build_initial_bundle(
        &apsidal_engine,
        shape,
    )));

    let rt_started = Arc::new(AtomicBool::new(false));
    let swaps_done = Arc::new(AtomicBool::new(false));

    // Spawn asynchronous background `Collima` DTIL model forge thread performing live `.engine` + `.cwasm` RCU swaps!
    let bg_mgr = Arc::clone(&manager);
    let bg_eng = Arc::clone(&apsidal_engine);
    let bg_started = Arc::clone(&rt_started);
    let bg_done = Arc::clone(&swaps_done);
    let bg_handle = thread::spawn(move || {
        while !bg_started.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let cal = CollimaDtilCalibrator::new();
        let schema = EngineSchema::for_pusch(shape, SampleDtype::F16);
        let mut completed_swaps = 0usize;

        for step in 0..TARGET_SWAPS {
            let (los, nlos, dop) = cal.compile_calibrated_kymara_plans(shape, SampleDtype::F16);
            let res = bg_mgr.stage_and_hot_swap(
                schema.clone(),
                &los,
                &nlos,
                &dop,
                &bg_eng,
                EMBEDDED_REFLEX_DAPP_WASM,
                (8 + step as u8) & 0x3F,
                (step as i16 + 1) * 45,
                cal.materials(),
            );
            assert!(
                res.is_ok(),
                "background RCU hot-swap #{step} failed: {res:?}"
            );
            completed_swaps += 1;
            thread::yield_now();
        }
        bg_done.store(true, Ordering::Release);
        completed_swaps
    });

    // Real-time open-loop slot worker executing >= 100,000 consecutive slots overlapping ALL 8 live RCU hot-swaps!
    let slot_pool = KymaraSlotPool::new_with_dtype(shape, SampleDtype::F16, 4).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut processed_slots = 0usize;
    let mut dropped_slots = 0usize;
    let mut highest_gen = 1u64;
    let mut observed_generation_transitions = 0usize;

    rt_started.store(true, Ordering::Release);

    while processed_slots < OPEN_LOOP_SLOTS || !swaps_done.load(Ordering::Acquire) {
        let (gen, bundle) = manager.acquire_active_bundle();
        if gen < highest_gen || bundle.generation_id != gen {
            dropped_slots += 1;
        } else {
            if gen > highest_gen {
                observed_generation_transitions += 1;
                highest_gen = gen;
            }
            processed_slots += 1;
        }

        // Every 500th slot, execute a full typestate DMA + TensorRT context enqueue on the RCU-loaded KymaraEngineBank
        // while the background thread is actively swapping generations!
        if processed_slots % 500 == 0 {
            let engine = bundle.kymara_bank.engine(KymaraProfileId::NlosDeepRx);
            let mut ctx = engine.create_context().unwrap();
            let mut pinned = slot_pool.try_acquire().unwrap();
            pinned.as_iq_f16_mut_slice().fill(F16::from_f32(0.5));
            let mut in_flight = pinned.submit_h2d(&stream).unwrap();
            ctx.enqueue_slot(&mut in_flight, &stream).unwrap();
            in_flight.enqueue_d2h(&stream).unwrap();
            let completed = in_flight.synchronize().unwrap();
            assert!(!completed.as_llr_f16_slice().is_empty());
        }

        if !swaps_done.load(Ordering::Relaxed) && processed_slots % 128 == 0 {
            thread::yield_now();
        }
    }

    let bg_swaps = bg_handle.join().expect("join Collima background thread");
    let (final_gen, final_bundle) = manager.acquire_active_bundle();

    println!(
        "[Collima RCU 100k+ Open-Loop Gate] processed={processed_slots} (>= {OPEN_LOOP_SLOTS}) dropped={dropped_slots} | rcu_swaps={bg_swaps} live_transitions={observed_generation_transitions} final_gen={final_gen} beam_off={}",
        final_bundle.calibrated_nlos_beam_offset
    );

    assert_eq!(
        dropped_slots, 0,
        "0 / {processed_slots} slots may be dropped during hot-swap"
    );
    assert!(processed_slots >= OPEN_LOOP_SLOTS);
    assert_eq!(bg_swaps, TARGET_SWAPS);
    assert_eq!(final_gen, (TARGET_SWAPS as u64) + 1);
    assert!(observed_generation_transitions >= 1);
}

#[test]
fn dtil_em_and_harq_calibration_improves_28ghz_nlos_bler_by_over_50_percent() {
    let true_materials = [
        EmMaterialParams {
            material_id: TwinMaterialId::FacadeConcrete,
            eps_r: 8.20,
            sigma_s_per_m: 1.42,
            phase_offset_rad: 0.24,
        },
        EmMaterialParams {
            material_id: TwinMaterialId::CoatedGlass,
            eps_r: 7.15,
            sigma_s_per_m: 0.88,
            phase_offset_rad: -0.18,
        },
        EmMaterialParams {
            material_id: TwinMaterialId::TruckSteelMesh,
            eps_r: 22.5,
            sigma_s_per_m: 11.20,
            phase_offset_rad: 0.12,
        },
    ];
    let true_beam_offset: u8 = 11;

    let mut calibrator = CollimaDtilCalibrator::new();
    let bler_uncalibrated =
        calibrator.evaluate_nlos_blockage_coded_bler(&true_materials, true_beam_offset, 0.62, 14.2);

    let collector = CollimaResidualCollector::new(256);

    // 1. Push 60 multi-angle 28 GHz specular reflection observations from `Kovara`
    for mat in &true_materials {
        for k in 0..20 {
            let theta = 0.22 + 0.055 * f64::from(k);
            let (g_db, ph_rad) = fresnel_te_reflection_28ghz(mat, theta);
            assert!(collector.try_push_spatial(SpatialPathResidualSample {
                slot_id: k as u64,
                material: mat.material_id as u8,
                incidence_angle_rad: theta as f32,
                measured_refl_db: g_db as f32,
                measured_phase_rad: ph_rad as f32,
                measured_optimal_beam_offset: true_beam_offset as i8,
            }));
        }
    }

    // 2. Push real `Kymara` HARQ-IR soft-combining ground-truth bit residuals (`arXiv:2603.09644`)
    let mut harq_bank = HarqProcessBank::new(256, 4);
    let noisy_tx1: Vec<F16> = (0..256)
        .map(|i| {
            // 12% sign errors in initial NLoS transmission before HARQ-IR Chase/IR combining
            let sign = if i % 8 == 3 { -0.45 } else { 0.85 };
            F16::from_f32(sign)
        })
        .collect();
    let clean_retx2: Vec<F16> = vec![F16::from_f32(2.4); 256];

    let _ = harq_bank.update_from_f16(0, true, &noisy_tx1);
    let combine_rep = harq_bank.update_from_f16(0, false, &clean_retx2);
    assert!(combine_rep.corrected_initial_bit_errors > 0);

    for slot in 0..16u64 {
        let sample = HarqResidualSample::from_kymara_report(
            slot,
            0x42,
            KymaraProfileId::NlosDeepRx,
            8,
            14,
            true,
            256,
            &combine_rep,
        );
        assert!(collector.try_push_harq(sample));
    }

    // 3. Drain residuals on DTIL thread and execute damped Gauss-Newton + HARQ calibration
    let (harq_batch, spatial_batch) = collector.drain_snapshots();
    let report = calibrator.run_calibration_epoch(&spatial_batch, &harq_batch, 18);

    let bler_calibrated =
        calibrator.evaluate_nlos_blockage_coded_bler(&true_materials, true_beam_offset, 0.62, 14.2);
    let relative_bler_improvement =
        (bler_uncalibrated - bler_calibrated) / bler_uncalibrated.max(1e-9);

    println!(
        "[Collima 28 GHz DTIL Calibration] EM_RMS: {:.4} dB -> {:.5} dB | NLoS BLER: {:.2}% -> {:.2}% ({:.1}% relative improvement)",
        report.em_rms_gain_residual_db_before,
        report.em_rms_gain_residual_db_after,
        bler_uncalibrated * 100.0,
        bler_calibrated * 100.0,
        relative_bler_improvement * 100.0
    );

    assert!(
        report.em_rms_gain_residual_db_after < 0.05,
        "28 GHz Fresnel EM residual must converge below 0.05 dB (got {:.5})",
        report.em_rms_gain_residual_db_after
    );
    assert_eq!(report.calibrated_nlos_beam_offset, true_beam_offset);
    assert!(
        relative_bler_improvement > 0.50,
        "calibrated 28 GHz NLoS BLER must improve by > 50% (observed {:.1}%)",
        relative_bler_improvement * 100.0
    );

    let table = ZevrikStateTable::new(16).unwrap();
    calibrator
        .mark_session_calibrated_in_zevrik(&table, 0x42)
        .unwrap();
    let (st, _) = table.read_session(0x42).unwrap();
    assert_ne!(st.flags & LINK_FLAG_TWIN_CALIBRATED, 0);
}
