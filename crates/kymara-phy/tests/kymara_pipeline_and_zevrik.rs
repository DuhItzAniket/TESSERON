//! Functional, schema-validation, multi-profile CUDA-Graph switching, HARQ-IR soft-combining,
//! pre-DMA `Kovara` ISAC tap, and `ZevrikStateTable` integration tests for `kymara-phy`.

use std::time::Instant;

use kymara_phy::{
    build_mock_plan, publish_completed_slot_to_zevrik, EngineError, EngineSchema, HarqProcessBank,
    KymaraEngineBank, KymaraPipeline, KymaraPipelineConfig, KymaraProfileId, KymaraSlotPool,
    KymaraTrtEngine, OfdmGridShape, SampleDtype, SubmitOutcome, F16,
};
use zevrik_fabric::{
    ApsidalReflexGrant, PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable,
};

#[test]
fn f16_ieee754_roundtrip_and_schema_validation() {
    for &val in &[0.0f32, -0.0, 1.0, -1.0, 0.25, -12.5, 6.1e-5, 1e-6] {
        let h = F16::from_f32(val);
        let back = h.to_f32();
        assert!(
            (back - val).abs() <= 0.02,
            "F16 roundtrip error on {val} -> {back}"
        );
    }
    assert!(F16::from_f32(f32::INFINITY).to_f32().is_infinite());
    assert!(F16::from_f32(f32::NAN).to_f32().is_nan());

    // Schema validator must reject mismatched bandwidth (`51rb` plan loaded against `compact` schema)
    // and mismatched precision (`F32` plan loaded against `F16` schema).
    let compact = OfdmGridShape::nr_pusch_compact();
    let midband = OfdmGridShape::nr_pusch_51rb();
    let bad_dim_plan = build_mock_plan(midband, SampleDtype::F16, 200);
    let res = KymaraTrtEngine::from_plan_bytes(
        &bad_dim_plan,
        EngineSchema::for_pusch(compact, SampleDtype::F16),
        KymaraProfileId::LosShallow,
    );
    assert!(matches!(res, Err(EngineError::DimensionMismatch { .. })));

    let bad_dtype_plan = build_mock_plan(compact, SampleDtype::F32, 200);
    let res2 = KymaraTrtEngine::from_plan_bytes(
        &bad_dtype_plan,
        EngineSchema::for_pusch(compact, SampleDtype::F16),
        KymaraProfileId::LosShallow,
    );
    assert!(matches!(res2, Err(EngineError::DtypeMismatch { .. })));
}

#[test]
fn multi_profile_cuda_graph_switching_isac_tap_and_zevrik_bridge() {
    let shape = OfdmGridShape::nr_pusch_compact();
    let pool = KymaraSlotPool::new_with_dtype(shape, SampleDtype::F16, 6).unwrap();
    let bank = KymaraEngineBank::build_mock_bank(shape, SampleDtype::F16).unwrap();
    let mut pipe = KymaraPipeline::new(
        &pool,
        &bank,
        KymaraPipelineConfig {
            num_streams: 3,
            use_cuda_graphs: true,
        },
    )
    .unwrap();

    let state_table = ZevrikStateTable::new(32).unwrap();
    let arena = ZevrikArena::new(16, 16_384).unwrap();

    // Seed Kovara 3D trajectory & imminent Fresnel blockage in `ZevrikStateTable` (`tta = 8 ms`, `P_NLoS = 0.85`).
    const SESSION: u64 = 101;
    state_table
        .publish(ZevrikLinkState {
            session_id: SESSION,
            slot_id: 1,
            rbir_sinr_centidb: 900,
            tta_blockage_ms: 8,
            p_nlos_q15: 27_852,
            pos_xyz_dm: [210, -45, 195],
            active_mcs: 14,
            next_tbs_bytes: 12_288,
            ..ZevrikLinkState::default()
        })
        .unwrap();

    // Apsidal reads `Zevrik` and issues a pre-blockage grant commanding `NlosDeepRx` (`profile = 1`)!
    let (pre_state, _) = state_table.read_session(SESSION).unwrap();
    let grant = ApsidalReflexGrant::safe_fallback(&pre_state);
    let commanded_profile = KymaraProfileId::from_u8_lossy(grant.kymara_engine_id);
    assert_eq!(commanded_profile, KymaraProfileId::NlosDeepRx);

    let mut sinr_los_centidb = 0i16;
    let mut sinr_nlos_centidb = 0i16;
    let mut tapped_isac_handle = None;

    // Slot 10: Run `LosShallow` on degraded I/Q amplitude `0.85`
    let out1 = pipe
        .try_submit_open_loop(
            10,
            KymaraProfileId::LosShallow,
            Instant::now(),
            |pinned| {
                pinned.as_iq_f16_mut_slice().fill(F16::from_f32(0.85));
                tapped_isac_handle = pinned.tap_iq_into_zevrik(&arena, 2).unwrap();
            },
            |_| {},
        )
        .unwrap();
    assert!(matches!(out1, SubmitOutcome::Enqueued { .. }));

    pipe.flush(|done| {
        assert!(done.used_cuda_graph);
        assert_eq!(done.profile, KymaraProfileId::LosShallow);
        let (rbir, _) =
            publish_completed_slot_to_zevrik(&done.slot, SESSION, true, &state_table).unwrap();
        sinr_los_centidb = rbir.rbir_sinr_centidb;
    })
    .unwrap();

    // Verify Kovara's zero-copy pre-DMA ISAC tap landed intact in `ZevrikArena`.
    let isac_h = tapped_isac_handle.expect("ISAC tap must succeed");
    assert_eq!(isac_h.payload_kind, PayloadKind::IsacCirEcho as u16);
    {
        let guard = arena.read_frozen(isac_h).unwrap();
        assert_eq!(guard.len(), shape.iq_bytes(SampleDtype::F16));
    }
    arena.release(isac_h).unwrap();

    // Slot 11: Switch zero-alloc to `Apsidal`-commanded `NlosDeepRx` on identical input amplitude `0.85`
    pipe.try_submit_open_loop_f16(
        11,
        commanded_profile,
        Instant::now(),
        |iq| iq.fill(F16::from_f32(0.85)),
        |_| {},
    )
    .unwrap();

    pipe.flush(|done| {
        assert!(done.used_cuda_graph);
        assert_eq!(done.profile, KymaraProfileId::NlosDeepRx);
        let (rbir, _) =
            publish_completed_slot_to_zevrik(&done.slot, SESSION, true, &state_table).unwrap();
        sinr_nlos_centidb = rbir.rbir_sinr_centidb;
    })
    .unwrap();

    assert!(
        sinr_nlos_centidb > sinr_los_centidb + 200,
        "NLoS DeepRx ({sinr_nlos_centidb} c-dB) must improve effective SINR over Shallow NRX ({sinr_los_centidb} c-dB)"
    );

    // Confirm Kovara's 3D coordinates and Fresnel TTA were preserved across Kymara seqlock updates!
    let (post_state, _) = state_table.read_session(SESSION).unwrap();
    assert_eq!(post_state.slot_id, 11);
    assert_eq!(post_state.engine_profile, KymaraProfileId::NlosDeepRx as u8);
    assert_eq!(post_state.pos_xyz_dm, [210, -45, 195]);
    assert_eq!(post_state.tta_blockage_ms, 8);
    assert!(post_state.next_tbs_bytes >= 32);
}

#[test]
fn harq_ir_soft_combiner_recovers_pilotless_bit_error_residuals() {
    let mut harq = HarqProcessBank::new(256, 4);

    // Initial RV=0 transmission: true bit is `0` (+LLR), but 32 bits suffered deep fade flips (`-0.6`).
    let mut tx1 = [F16::from_f32(1.1); 256];
    for item in tx1.iter_mut().take(32) {
        *item = F16::from_f32(-0.6);
    }
    let rep1 = harq.update_from_f16(3, true, &tx1);
    assert_eq!(rep1.transmission_count, 1);
    assert_eq!(rep1.corrected_initial_bit_errors, 0);

    // HARQ RV=1 retransmission (`+1.8` across all bits) flips all 32 corrupted bits back positive!
    let tx2 = [F16::from_f32(1.8); 256];
    let rep2 = harq.update_from_f16(3, false, &tx2);
    assert_eq!(rep2.transmission_count, 2);
    assert_eq!(rep2.corrected_initial_bit_errors, 32);
    assert!(
        rep2.post_combine_rbir.rbir_sinr_centidb > rep1.post_combine_rbir.rbir_sinr_centidb + 250
    );
}
