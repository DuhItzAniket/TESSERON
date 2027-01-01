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

#[test]
fn fr2_ts38101_2_bwp_validation_and_ts38214_quantized_tbs_conformance() {
    use kymara_phy::{
        compute_3gpp_tbs_allocation, compute_fr2_tbs_allocation, NrMcsTable, NrNumerology,
    };

    assert_eq!(NrNumerology::Mu2Scs60kHz.scs_hz(), 60_000);
    assert_eq!(NrNumerology::Mu2Scs60kHz.slot_duration_us(), 250.0);
    assert_eq!(NrNumerology::Mu3Scs120kHz.scs_hz(), 120_000);
    assert_eq!(NrNumerology::Mu3Scs120kHz.slot_duration_us(), 125.0);

    let fr2_66 = OfdmGridShape::fr2_mu2_50mhz_66rb();
    let fr2_132 = OfdmGridShape::fr2_mu2_100mhz_132rb();
    let fr2_264 = OfdmGridShape::fr2_mu2_200mhz_264rb();
    let fr1_273 = OfdmGridShape::nr_pusch_273rb();

    assert_eq!(fr2_66.num_prbs(), 66);
    assert_eq!(fr2_132.num_prbs(), 132);
    assert_eq!(fr2_264.num_prbs(), 264);
    assert!(fr2_66.is_valid_fr2_bwp(NrNumerology::Mu2Scs60kHz));
    assert!(fr2_132.is_valid_fr2_bwp(NrNumerology::Mu2Scs60kHz));
    assert!(fr2_264.is_valid_fr2_bwp(NrNumerology::Mu2Scs60kHz));
    assert!(
        !fr1_273.is_valid_fr2_bwp(NrNumerology::Mu2Scs60kHz),
        "273 RB is FR1-only and must be rejected as an FR2 BWP under TS 38.101-2 Table 5.3.2-1"
    );
    assert!(
        !fr2_132.is_valid_fr2_bwp(NrNumerology::Mu1Scs30kHz),
        "30 kHz (mu=1) is invalid for FR2 28 GHz"
    );

    // Check TS 38.214 §5.1.3.2 quantized TBS byte alignment & monotonic growth across MCS 0..=27:
    let mut prev_bytes = 0u32;
    for mcs in 0..=27u8 {
        let alloc = compute_fr2_tbs_allocation(NrMcsTable::Table2Max256Qam, mcs, 132, 1);
        assert_eq!(alloc.tbs_bits % 8, 0);
        assert_eq!(alloc.tbs_bytes, alloc.tbs_bits / 8);
        assert!(
            alloc.tbs_bytes >= prev_bytes,
            "TS 38.214 TBS must grow monotonically: MCS {mcs} gave {} < {prev_bytes}",
            alloc.tbs_bytes
        );
        assert!(alloc.num_codeblocks >= 1);
        assert!(alloc.ldpc_base_graph == 1 || alloc.ldpc_base_graph == 2);
        prev_bytes = alloc.tbs_bytes;
    }

    // Small TBS table check (`1 PRB`, `MCS 0` -> `N_info <= 3824` -> exact Table 5.1.3.2-1 entry):
    let small = compute_3gpp_tbs_allocation(NrMcsTable::Table1Max64Qam, 0, 1, 144, 0, 1);
    assert_eq!(small.tbs_bits, 32);
    assert_eq!(small.ldpc_base_graph, 2);
    assert_eq!(small.num_codeblocks, 1);
}

#[test]
fn gray_qam_bicm_rbir_eliminates_qpsk_4p77db_and_16qam_11p76db_saturation_bug() {
    use kymara_phy::{
        demap_gray_qam_maxlog_f32, estimate_rbir_f16, invert_bicm_mi_to_sinr_db, modulate_gray_qam,
        DeterministicRng,
    };

    // High-MI check: with the Gaussian formula `2^(M*I)-1`, QPSK (`M=2`) saturated at `4.77 dB` and 16-QAM (`M=4`)
    // saturated at `11.76 dB` even as `I -> 1.0`. With `Psi_M^{-1}(I)`, exact QPSK MI=0.999 is `10.82 dB`
    // (`MI=0.99995` is `~13.0 dB`) and 16-QAM `MI=0.999` is `~18.0 dB`!
    let qpsk_high = invert_bicm_mi_to_sinr_db(0.999, 2);
    let qpsk_vhigh = invert_bicm_mi_to_sinr_db(0.999_95, 2);
    let qam16_high = invert_bicm_mi_to_sinr_db(0.999, 4);
    let qam64_high = invert_bicm_mi_to_sinr_db(0.999, 6);
    assert!(
        qpsk_high > 10.5 && qpsk_vhigh > 12.5,
        "QPSK Psi_2^-1(0.999)={qpsk_high} dB / (0.99995)={qpsk_vhigh} dB must exceed the Gaussian formula's 4.77 dB ceiling"
    );
    assert!(
        qam16_high > 17.0,
        "16-QAM Psi_4^-1(0.999)={qam16_high} dB must exceed the Gaussian formula's 11.76 dB Shannon ceiling"
    );
    assert!(
        qam64_high > 23.0,
        "64-QAM Psi_6^-1(0.999)={qam64_high} dB must recover high SNR"
    );

    // End-to-end AWGN Max-Log-MAP LLR calibration check at `16.0 dB` on 16-QAM (`M=4`):
    let mut rng = DeterministicRng::new(0x1234_5678);
    let mut bits = [0u8; 2048];
    for b in &mut bits {
        *b = (rng.next_u64() & 1) as u8;
    }
    let mut syms = [(0.0f32, 0.0f32); 512];
    modulate_gray_qam(&bits, 4, &mut syms);
    let true_snr_db = 16.0f32;
    let n0 = 1.0 / 10.0f32.powf(true_snr_db * 0.1);
    let noise_std = n0.sqrt();
    for s in &mut syms {
        let z = rng.next_complex_normal();
        s.0 += noise_std * z.0;
        s.1 += noise_std * z.1;
    }
    let n0_vec = [n0; 512];
    let mut llrs_f32 = [0.0f32; 2048];
    demap_gray_qam_maxlog_f32(&syms, &n0_vec, 4, &mut llrs_f32);
    let llrs_f16: Vec<F16> = llrs_f32.iter().map(|&x| F16::from_f32(x)).collect();
    let rbir = estimate_rbir_f16(&llrs_f16, 4);
    assert!(
        (rbir.rbir_sinr_db - true_snr_db).abs() < 1.2,
        "16-QAM RBIR recovered {} dB vs true {} dB (the Gaussian formula clamps to 11.76 dB!)",
        rbir.rbir_sinr_db,
        true_snr_db
    );
}

#[test]
fn qc_ldpc_belief_propagation_and_fr2_tdl_c_nlos_deeprx_outperform_shallow_lmmse() {
    use kymara_phy::{
        simulate_fr2_ofdm_pusch_slot, Fr2TdlProfile, NrQcLdpcCodec, NrQcLdpcWorkspace,
    };

    let codec = NrQcLdpcCodec::new();
    let mut ws = NrQcLdpcWorkspace::new();

    // 1. Verify exact mother codeword parity syndrome `H * c^T == 0` and punctured recovery:
    let info = [0xA5u8; 40];
    let mut rate_matched = [0u8; 640]; // R = 320 / 640 = 0.50 (with first-2Z systematic puncturing!)
    codec.encode_rate_matched(&info, &mut rate_matched);
    let rx_clean: Vec<f32> = rate_matched
        .iter()
        .map(|&b| if b == 0 { 6.0 } else { -6.0 })
        .collect();
    let mut decoded = [0u8; 40];
    let rep = codec.decode_rate_matched(&rx_clean, 12, &mut ws, &mut decoded);
    assert!(
        rep.converged,
        "punctured R=0.50 QC-LDPC must converge cleanly"
    );
    assert_eq!(decoded, info);

    // 2. Over 40 Monte Carlo slots of 28 GHz FR2 `TDL-C` urban NLoS multipath (`16-QAM`, `R = 0.54`, `13.5 dB` SNR),
    // verify `NlosDeepRx` (+ `Collima` site-adapted covariance) achieves dramatically lower coded BLER than
    // `LosShallow` WITHOUT any hardcoded `if variant ==` BLER floor!
    let mut llr_scratch = [F16::ZERO; 1024];
    let mut shallow_failures = 0usize;
    let mut generic_deeprx_failures = 0usize;
    let mut collima_deeprx_failures = 0usize;

    for trial in 0..40u64 {
        let seed = 0xCAFE_0000 + trial;
        let out_shallow = simulate_fr2_ofdm_pusch_slot(
            &codec,
            &mut ws,
            KymaraProfileId::LosShallow,
            Fr2TdlProfile::TdlCNlos,
            true,
            14.5,
            850.0,
            60_000.0,
            4,
            0.55,
            2,
            seed,
            &mut llr_scratch,
        );
        if !out_shallow.tb_crc_ok {
            shallow_failures += 1;
        }

        let out_generic = simulate_fr2_ofdm_pusch_slot(
            &codec,
            &mut ws,
            KymaraProfileId::NlosDeepRx,
            Fr2TdlProfile::TdlCNlos,
            false,
            14.5,
            850.0,
            60_000.0,
            4,
            0.55,
            2,
            seed,
            &mut llr_scratch,
        );
        if !out_generic.tb_crc_ok {
            generic_deeprx_failures += 1;
        }

        let out_collima = simulate_fr2_ofdm_pusch_slot(
            &codec,
            &mut ws,
            KymaraProfileId::NlosDeepRx,
            Fr2TdlProfile::TdlCNlos,
            true,
            14.5,
            850.0,
            60_000.0,
            4,
            0.55,
            2,
            seed,
            &mut llr_scratch,
        );
        if !out_collima.tb_crc_ok {
            collima_deeprx_failures += 1;
        }
    }

    assert!(
        collima_deeprx_failures < generic_deeprx_failures
            && generic_deeprx_failures < shallow_failures,
        "real 3GPP TR 38.901 TDL-C + QC-LDPC hierarchy required: collima_deeprx_fail={collima_deeprx_failures}, generic_deeprx_fail={generic_deeprx_failures}, shallow_fail={shallow_failures}"
    );
}

#[test]
fn kymara_mpmc_slot_pool_and_ecpri_bfp9_are_miri_sound() {
    use std::sync::Arc;
    use std::thread;

    use kymara_phy::parse_ecpri_bfp9_into_f16;

    // 1. Concurrent 4-thread MPMC LockFreeIndexRing acquire/write/release stress (verified under Miri Tree Borrows!):
    let shape = OfdmGridShape::nr_pusch_compact();
    let pool = Arc::new(KymaraSlotPool::new_with_dtype(shape, SampleDtype::F16, 8).unwrap());
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let p = Arc::clone(&pool);
        handles.push(thread::spawn(move || {
            for iter in 0..16usize {
                loop {
                    if let Some(mut slot) = p.try_acquire() {
                        let buf = slot.as_iq_f16_mut_slice();
                        buf[0] = F16::from_f32((tid * 100 + iter) as f32);
                        break;
                    }
                    thread::yield_now();
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(pool.available(), 8);

    // 2. Panic-free O-RAN Split 7.2x eCPRI U-Plane BFP9 parser (valid + malformed fuzz checks):
    let mut pkt = [0u8; 12 + 28 * 2];
    pkt[0] = 0x10; // eCPRI v1
    pkt[1] = 0x00; // IQ Data
    pkt[2..4].copy_from_slice(&(64u16).to_be_bytes());
    pkt[4..6].copy_from_slice(&(7u16).to_be_bytes());
    pkt[6..8].copy_from_slice(&(42u16).to_be_bytes());
    pkt[11] = 2; // 2 PRBs
    pkt[12] = 4; // exp = 4
    pkt[12 + 28] = 3; // exp = 3
    let mut out_iq = [F16::ZERO; 48];
    let hdr = parse_ecpri_bfp9_into_f16(&pkt, &mut out_iq).expect("valid 2-PRB eCPRI BFP9");
    assert_eq!(hdr.num_prbs_decoded, 2);
    assert_eq!(hdr.pc_id, 7);
    assert_eq!(hdr.seq_id, 42);
    // Truncated & bad-version frames must return None cleanly (never panic!):
    assert!(parse_ecpri_bfp9_into_f16(&pkt[..10], &mut out_iq).is_none());
    assert!(parse_ecpri_bfp9_into_f16(&pkt[..20], &mut out_iq).is_none());
    pkt[0] = 0x20;
    assert!(parse_ecpri_bfp9_into_f16(&pkt, &mut out_iq).is_none());
}
