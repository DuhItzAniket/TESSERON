use std::sync::Arc;

use apsidal_du::{
    execute_du_reflex_over_zevrik, infer_joint_reflex, ApsidalFaultKind, ApsidalSandboxConfig,
    ApsidalSandboxPool, FaultInjectMode, APSIDAL_STATUS_GPU_HANDLE_DISPATCHED,
    EMBEDDED_REFLEX_DAPP_WASM,
};
use zevrik_fabric::{
    PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable, GRANT_STATUS_PRE_BLOCKAGE_REFLEX,
    GRANT_STATUS_SAFE_FALLBACK, GRANT_STATUS_VALID, KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX,
    KYMARA_ENGINE_LOS_SHALLOW, KYMARA_ENGINE_NLOS_DEEPRX, OKTARA_POLICY_L2_MAGNITUDE,
    OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE, OKTARA_POLICY_TAYLOR_SENSITIVITY, TTA_CLEAR_LOS_MS,
};

#[test]
fn aot_cwasm_simd128_matches_native_host_bit_for_bit_across_all_6g_regimes() {
    assert_eq!(
        &EMBEDDED_REFLEX_DAPP_WASM[..4],
        b"\0asm",
        "embedded guest binary must carry valid WebAssembly magic header"
    );

    let cfg = ApsidalSandboxConfig {
        active_slots: 4,
        spare_slots: 8,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (_engine, cwasm, mut pool) =
        ApsidalSandboxPool::from_embedded_cwasm(cfg, None).expect("AOT .cwasm pool init");
    assert!(
        cwasm.len() > 1_024,
        "serialized Cranelift .cwasm image must be non-trivial"
    );

    // Sweep 256 diverse 6G channel + 3D spatial kinematics states and verify 100.00% bit-exact parity
    // between `wasm32::v128` (`i32x4_dot_i16x8`) AOT execution and host `infer_joint_reflex`.
    for idx in 0..256u64 {
        let sinr_centidb = -600 + (((idx * 137) % 3_400) as i16);
        let doppler_hz = ((idx * 313) % 3_800) as u16;
        let (tta_ms, p_nlos_q15) = match idx % 5 {
            0 => (15, 29_000),            // Imminent Fresnel blockage
            1 => (85, 22_000),            // Approaching truck occlusion
            _ => (TTA_CLEAR_LOS_MS, 500), // Clear Line-of-Sight
        };
        let state = ZevrikLinkState {
            session_id: 0xABCD_0000 + idx + 1,
            slot_id: idx * 2,
            rbir_sinr_centidb: sinr_centidb,
            sinr_ewma_centidb: sinr_centidb - 50,
            doppler_hz_u16: doppler_hz,
            tta_blockage_ms: tta_ms,
            p_nlos_q15,
            bler_ewma_q16: ((idx * 521) % 12_000) as u16,
            next_tbs_bytes: 16_384,
            pos_xyz_dm: [
                (((idx * 29) % 400) as i16) - 200,
                (((idx * 43) % 400) as i16) - 200,
                16,
            ],
            active_mcs: (idx % 28) as u8,
            active_beam: (idx % 64) as u8,
            harq_rv_ack: if idx % 4 == 0 { 0x01 } else { 0x80 },
            target_class: (idx % 4) as u8,
            engine_profile: 0,
            flags: 0,
            prb_load_q8: ((idx * 19) % 255) as u8,
            slice_5qi: 82,
            app_tag_u16: 0,
            tai_timestamp_ns: 0,
        };

        let expected_inbox =
            ApsidalSandboxPool::build_inbox_from_zevrik(&state, None, FaultInjectMode::None, 132);
        let host_ref = infer_joint_reflex(&expected_inbox);
        let wasm_out = pool
            .invoke_reflex_slot((idx as usize) % 4, &state, None, FaultInjectMode::None, 132)
            .expect("wasm slot invocation");

        assert!(wasm_out.fault.is_none());
        assert!(!wasm_out.spare_swapped);
        assert!(wasm_out.grant.is_valid());
        assert_eq!(
            wasm_out.grant.to_le_bytes(),
            host_ref.to_le_bytes(),
            "100% bit-for-bit SIMD128 parity required at sweep idx={idx}"
        );
    }

    // Check physical domain policies across canonical regimes:
    // 1. Clear LoS high SINR (24 dB, low Doppler) -> Shallow LoS engine + Taylor pruning
    let clear_los = ZevrikLinkState {
        session_id: 1,
        slot_id: 10,
        rbir_sinr_centidb: 2_400,
        sinr_ewma_centidb: 2_350,
        doppler_hz_u16: 120,
        tta_blockage_ms: TTA_CLEAR_LOS_MS,
        p_nlos_q15: 200,
        bler_ewma_q16: 300,
        next_tbs_bytes: 24_576,
        pos_xyz_dm: [150, 50, 15],
        active_mcs: 22,
        active_beam: 4,
        harq_rv_ack: 0x80,
        target_class: 2,
        ..ZevrikLinkState::default()
    };
    let out_los = pool
        .invoke_reflex_slot(0, &clear_los, None, FaultInjectMode::None, 132)
        .unwrap();
    assert_eq!(out_los.grant.kymara_engine_id, KYMARA_ENGINE_LOS_SHALLOW);
    assert_eq!(
        out_los.grant.oktara_policy_id,
        OKTARA_POLICY_TAYLOR_SENSITIVITY
    );
    assert!(out_los.grant.mcs_index >= 20);

    // 2. High-Doppler UAV LoS (18 dB, 2600 Hz) -> HighDoppler DeepRx engine
    let uav_doppler = ZevrikLinkState {
        rbir_sinr_centidb: 1_800,
        sinr_ewma_centidb: 1_750,
        doppler_hz_u16: 2_600,
        target_class: 3,
        ..clear_los
    };
    let out_dop = pool
        .invoke_reflex_slot(1, &uav_doppler, None, FaultInjectMode::None, 132)
        .unwrap();
    assert_eq!(
        out_dop.grant.kymara_engine_id,
        KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX
    );

    // 3. Moderate SINR (<12 dB, clear TTA) -> NLoS/L2 Magnitude regime on FR2 50 MHz (66 RB)
    let mid_sinr = ZevrikLinkState {
        rbir_sinr_centidb: 750,
        sinr_ewma_centidb: 780,
        doppler_hz_u16: 180,
        ..clear_los
    };
    let out_mid = pool
        .invoke_reflex_slot(2, &mid_sinr, None, FaultInjectMode::None, 66)
        .unwrap();
    assert_eq!(out_mid.grant.kymara_engine_id, KYMARA_ENGINE_NLOS_DEEPRX);
    assert_eq!(out_mid.grant.oktara_policy_id, OKTARA_POLICY_L2_MAGNITUDE);

    // 4. Imminent Fresnel truck blockage (`TTA = 18 ms`, `P_NLoS = 0.88`) -> Proactive reflex!
    let pre_block = ZevrikLinkState {
        tta_blockage_ms: 18,
        p_nlos_q15: 28_800,
        ..clear_los
    };
    let out_blk = pool
        .invoke_reflex_slot(3, &pre_block, None, FaultInjectMode::None, 132)
        .unwrap();
    assert_eq!(out_blk.grant.kymara_engine_id, KYMARA_ENGINE_NLOS_DEEPRX);
    assert_eq!(
        out_blk.grant.oktara_policy_id,
        OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE
    );
    assert_ne!(
        out_blk.grant.status_flags & GRANT_STATUS_PRE_BLOCKAGE_REFLEX,
        0
    );
    assert!(
        out_blk.grant.mcs_index + 5 <= out_los.grant.mcs_index,
        "pre-blockage reflex must step down MCS proactively before NLoS shock"
    );
    assert_eq!(
        out_blk.grant.beam_index,
        (out_los.grant.beam_index + 8) & 0x3F,
        "imminent blockage must steer +8 NLoS specular bypass lobe"
    );
}

#[test]
fn wasm_256kib_guest_dispatches_710kib_wideband_fr2_264rb_kymara_slot_zero_copy_and_rejects_stale_handles(
) {
    // FR2 200 MHz 264-PRB (@ 60 kHz SCS, TS 38.101-2 Table 5.3.2-1) x 12 subcarriers x 14 symbols x 4 RX x 2 (I/Q) x 2B (FP16) = 709,632 B!
    // That is 2.71x larger than the Wasm guest's entire 256 KiB linear memory ceiling!
    const WIDEBAND_FR2_264RB_IQ_BYTES: usize = 264 * 12 * 14 * 4 * 2 * 2;
    let arena = Arc::new(ZevrikArena::new(8, 768 * 1024).expect("768 KiB slab arena"));

    let mut lease = arena.try_acquire().expect("alloc wideband slab");
    lease.as_mut_slice()[..WIDEBAND_FR2_264RB_IQ_BYTES].fill(0x3C);
    let live_handle = lease
        .freeze(WIDEBAND_FR2_264RB_IQ_BYTES, PayloadKind::OfdmIqGrid, 0x01)
        .expect("freeze 710 KiB wideband FR2 I/Q grid");

    let cfg = ApsidalSandboxConfig {
        active_slots: 2,
        spare_slots: 4,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (_engine, _cwasm, mut pool) =
        ApsidalSandboxPool::from_embedded_cwasm(cfg, Some(Arc::clone(&arena))).unwrap();

    let state = ZevrikLinkState {
        session_id: 42,
        slot_id: 777,
        rbir_sinr_centidb: 620, // < 8 dB -> selects NLoS DeepRx (`engine_id = 1`)
        sinr_ewma_centidb: 650,
        doppler_hz_u16: 400,
        tta_blockage_ms: 45,
        p_nlos_q15: 20_000,
        bler_ewma_q16: 1_200,
        next_tbs_bytes: 8_192,
        pos_xyz_dm: [80, -60, 15],
        active_mcs: 12,
        active_beam: 11,
        harq_rv_ack: 0x80,
        target_class: 2,
        ..ZevrikLinkState::default()
    };

    let ok_tick = pool
        .invoke_reflex_slot(0, &state, Some(live_handle), FaultInjectMode::None, 264)
        .expect("valid capability handle tick");
    assert!(ok_tick.fault.is_none());
    assert!(ok_tick.grant.is_valid());
    assert_ne!(
        ok_tick.grant.status_flags & APSIDAL_STATUS_GPU_HANDLE_DISPATCHED,
        0
    );
    let disp = ok_tick
        .gpu_dispatch
        .expect("linked apsidal_gpu::dispatch_kymara_slot must record verified capability");
    assert_eq!(disp.handle, live_handle);
    assert_eq!(disp.kymara_engine_id, KYMARA_ENGINE_NLOS_DEEPRX);
    assert_eq!(
        disp.verified_payload_bytes,
        WIDEBAND_FR2_264RB_IQ_BYTES as u32
    );

    // Release slab in ZevrikArena -> `live_handle` becomes temporally stale!
    arena.release(live_handle).expect("release wideband slab");

    let stale_tick = pool
        .invoke_reflex_slot(0, &state, Some(live_handle), FaultInjectMode::None, 264)
        .expect("stale capability handle must be cleanly rejected, not trap");
    assert!(stale_tick.fault.is_none());
    assert!(stale_tick.gpu_dispatch.is_none());
    assert!(stale_tick.grant.is_valid());
    assert_eq!(
        stale_tick.grant.status_flags & APSIDAL_STATUS_GPU_HANDLE_DISPATCHED,
        0,
        "guest must clear GPU_HANDLE_DISPATCHED bit and reseal CRC when host rejects stale capability"
    );

    let m = pool.metrics();
    assert_eq!(m.gpu_dispatches_ok, 1);
    assert_eq!(m.gpu_dispatches_rejected, 1);
}

#[test]
fn execute_du_reflex_over_zevrik_closes_seqlock_actuation_loop_and_replenishes_spares() {
    let table = ZevrikStateTable::new(64).unwrap();
    let session_id = 0x600D_BEEF;
    table
        .upsert_with(session_id, |prev| {
            let mut s = prev.unwrap_or_default();
            s.session_id = session_id;
            s.slot_id = 501;
            s.rbir_sinr_centidb = 2_100;
            s.sinr_ewma_centidb = 2_050;
            s.doppler_hz_u16 = 250;
            s.tta_blockage_ms = 22;
            s.p_nlos_q15 = 25_000;
            s.pos_xyz_dm = [100, 100, 15];
            s.harq_rv_ack = 0x80;
            s
        })
        .unwrap();

    let cfg = ApsidalSandboxConfig {
        active_slots: 2,
        spare_slots: 4,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (engine, cwasm, mut pool) = ApsidalSandboxPool::from_embedded_cwasm(cfg, None).unwrap();
    // SAFETY: `cwasm` was precompiled by `engine` two lines above.
    let module = unsafe { engine.deserialize_cwasm(&cwasm).unwrap() };

    let tick = execute_du_reflex_over_zevrik(&mut pool, &table, 0, session_id, None, 273).unwrap();
    assert_eq!(
        tick.grant.status_flags & GRANT_STATUS_VALID,
        GRANT_STATUS_VALID
    );

    let (updated, _) = table.read_session(session_id).unwrap();
    assert_eq!(updated.active_mcs, tick.grant.mcs_index);
    assert_eq!(updated.active_beam, tick.grant.beam_index);
    assert_eq!(updated.engine_profile, tick.grant.kymara_engine_id);
    assert_eq!(updated.next_tbs_bytes, tick.grant.granted_tbs_bytes);
    assert!(updated.tai_timestamp_ns > 0);

    // Trigger all 3 hardware/fuel fault modes and verify spare replenishment restores full standby capacity
    let (snap, _) = table.read_session(session_id).unwrap();
    let f1 = pool
        .invoke_reflex_slot(1, &snap, None, FaultInjectMode::InfiniteLoop, 273)
        .unwrap();
    assert_eq!(f1.fault, Some(ApsidalFaultKind::OutOfFuel));
    assert_ne!(f1.grant.status_flags & GRANT_STATUS_SAFE_FALLBACK, 0);

    let f2 = pool
        .invoke_reflex_slot(1, &snap, None, FaultInjectMode::OutOfBoundsWrite, 273)
        .unwrap();
    assert_eq!(f2.fault, Some(ApsidalFaultKind::MemoryOutOfBounds));

    let f3 = pool
        .invoke_reflex_slot(1, &snap, None, FaultInjectMode::MemoryExhaustion, 273)
        .unwrap();
    assert_eq!(
        f3.fault,
        Some(ApsidalFaultKind::UnreachableOrMemoryExhausted)
    );

    assert_eq!(pool.remaining_spares(), 1);
    let rebuilt = pool.replenish_retired_spares(&engine, &module).unwrap();
    assert_eq!(rebuilt, 3);
    assert_eq!(pool.remaining_spares(), 4);
}
