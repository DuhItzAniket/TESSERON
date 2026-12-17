use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use oktara_upf::{
    f16_bits_to_f32, f32_to_f16_bits, prune_and_tile_tensor, reconstruct_tensor_from_tiles,
    OktaraError, OktaraHoLFreeAssembler, OktaraLinkImpairment, OktaraPruningRegime, OktaraQuicPair,
    OktaraScratchWorkspace, OktaraTaskRegistry, TensorShape, DEFAULT_5G_N3_LINK_MTU,
    OKTARA_QUIC_1400_SAFE_TILE_BYTES, TASK_SPLIT_RESNET18, TILE_FLAG_ERASURE_PARITY,
};
use quinn::SendDatagramError;
use zevrik_fabric::{
    OktaraTileHeader, PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable,
    OKTARA_DEFAULT_QUIC_TILE_MTU, TTA_CLEAR_LOS_MS,
};

fn build_realistic_resnet18_fp16_tensor(registry: &OktaraTaskRegistry) -> Vec<u8> {
    let shape = TensorShape::split_resnet18_fp16(); // [1, 256, 8, 8] FP16 = 32,768 B
    let prof = registry
        .get(TASK_SPLIT_RESNET18, shape.channels)
        .expect("canonical Split-ResNet-18 profile");
    let elems_per_chan = shape.elements_per_channel();
    let mut raw = Vec::with_capacity(shape.total_bytes());

    for ch in 0..(shape.channels as usize) {
        let mean = prof.bn_means_f32[ch];
        let amp = 0.40 * prof.taylor_weights[ch];
        for px in 0..elems_per_chan {
            let wave = ((((ch * 17 + px * 31) % 23) as f32) - 11.0) / 11.0;
            let val = mean + amp * wave;
            raw.extend_from_slice(&f32_to_f16_bits(val).to_le_bytes());
        }
    }
    raw
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mtls_quic_1400_mtu_streams_32kib_tensors_under_15pct_datagram_erasures_with_xor_parity_and_dedup(
) {
    let quic_pair = OktaraQuicPair::connect_loopback(DEFAULT_5G_N3_LINK_MTU)
        .await
        .expect("Mutual TLS 1.3 QUIC RFC 9221 loopback handshake");
    assert_ne!(
        quic_pair.verified_client_cert_fp64, 0,
        "mTLS handshake must verify X.509 client certificate chain"
    );

    // 1. Prove standalone PithRoute gap: an unfragmented 32 KiB tensor datagram is immediately
    //    rejected with `SendDatagramError::TooLarge` on a strict 1,400 B 5G N3 PMTU connection!
    let unfragmented_err = quic_pair
        .try_send_unfragmented_datagram(Bytes::from(vec![0x42u8; 32_768]))
        .expect_err("32 KiB single datagram must exceed 1,400 B QUIC PMTU");
    assert!(
        matches!(unfragmented_err, SendDatagramError::TooLarge),
        "expected SendDatagramError::TooLarge, got {unfragmented_err:?}"
    );
    assert!(
        quic_pair.effective_tile_mtu() <= OKTARA_DEFAULT_QUIC_TILE_MTU,
        "locked 1,400 B QUIC MTU must report <= 1,350 B max datagram payload (got {})",
        quic_pair.effective_tile_mtu()
    );

    // 2. Stage a 32 KiB FP16 Split-ResNet-18 [1, 256, 8, 8] tensor zero-copy in ZevrikArena
    let shape = TensorShape::split_resnet18_fp16();
    let registry = Arc::new(OktaraTaskRegistry::with_canonical_split_models());
    let src_tensor = build_realistic_resnet18_fp16_tensor(&registry);

    let arena = ZevrikArena::new(8, 64 * 1024).unwrap();
    let mut lease = arena.try_acquire().unwrap();
    lease.as_mut_slice()[..src_tensor.len()].copy_from_slice(&src_tensor);
    let tensor_handle = lease
        .freeze(src_tensor.len(), PayloadKind::SemanticTensor, 1)
        .unwrap();

    let table = ZevrikStateTable::new(32).unwrap();
    let session_id = 0x6000_0042u64;

    // 3. Spawn asynchronous cloud split-DNN mTLS QUIC RFC 9221 receiver task bound strictly to `session_id`
    let server_conn = quic_pair.server_conn.clone();
    let rx_metrics = Arc::clone(&quic_pair.metrics);
    let rx_reg = Arc::clone(&registry);
    let rx_task = tokio::spawn(async move {
        let mut assembler =
            OktaraHoLFreeAssembler::new(shape, true, 1).with_security_policy(vec![session_id], 8);
        let mut finalized = Vec::new();
        while let Ok(Ok(dgram)) =
            tokio::time::timeout(Duration::from_millis(120), server_conn.read_datagram()).await
        {
            rx_metrics
                .tiles_received
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match assembler.ingest_datagram(dgram, Some(&rx_reg)) {
                Ok(mut batch) => finalized.append(&mut batch),
                Err(OktaraError::UnauthorizedSession { .. }) => {
                    rx_metrics
                        .unauthorized_rejected
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Err(other) => panic!("unexpected assembler error: {other:?}"),
            }
            assert!(
                assembler.inflight_frame_count() <= 8,
                "bounded assembler ring must never exceed max_inflight_frames=8"
            );
        }
        let mut tail = assembler
            .flush_all(Some(&rx_reg))
            .expect("flush remaining partial frames cleanly");
        finalized.append(&mut tail);
        (finalized, assembler.duplicate_tiles_ignored())
    });

    // 4. First inject 1 spoofed unauthorized `session_id = 0xDEAD_BEEF` datagram over the QUIC socket
    //    to prove mTLS session-ACL enforcement rejects cross-tenant spoofing!
    let spoof_hdr = OktaraTileHeader {
        flags: 0,
        dtype: 1,
        session_id: 0xDEAD_BEEF,
        frame_seq: 0,
        task_id: TASK_SPLIT_RESNET18,
        tile_idx: 0,
        num_tiles: 2,
        chan_start: 0,
        chan_count: 8,
    };
    quic_pair
        .client_conn
        .send_datagram(Bytes::copy_from_slice(&spoof_hdr.encode()))
        .unwrap();

    // 5. Transmit 100 consecutive 32 KiB tensor frames across 3 wireless regimes WITH 15% whole-datagram
    //    erasures (`1,500 bps`) AND duplicate `tile_idx=0` packets!
    let mut workspace = OktaraScratchWorkspace::new();
    let impairment = OktaraLinkImpairment {
        tile_drop_bps: 1_500, // 15.0% whole-datagram QUIC packet erasure rate
        inject_duplicate_tile0: true,
        seed: 0x2026_6600_DEC1_3004,
    };

    for seq in 0..100u32 {
        let (sinr_centidb, tta_ms, p_nlos_q15, next_tbs_bytes) = match seq % 3 {
            0 => (2_200i16, TTA_CLEAR_LOS_MS, 400u16, 30_000u32),
            1 => (700i16, TTA_CLEAR_LOS_MS, 2_000u16, 14_000u32),
            _ => (1_500i16, 22u16, 28_000u16, 9_500u32),
        };
        table
            .upsert_with(session_id, |prev| {
                let mut st = prev.unwrap_or_default();
                st.session_id = session_id;
                st.slot_id = seq as u64;
                st.rbir_sinr_centidb = sinr_centidb;
                st.sinr_ewma_centidb = sinr_centidb;
                st.tta_blockage_ms = tta_ms;
                st.p_nlos_q15 = p_nlos_q15;
                st.next_tbs_bytes = next_tbs_bytes;
                st
            })
            .unwrap();

        let summary = quic_pair
            .forward_zevrik_tensor_datagrams(
                &arena,
                &table,
                tensor_handle,
                shape,
                session_id,
                seq,
                TASK_SPLIT_RESNET18,
                None,
                Some(&registry),
                impairment,
                &mut workspace,
            )
            .expect("forward MTU-tiled semantic tensor over 1,400B mTLS QUIC");

        assert!(
            summary.total_wire_bytes <= summary.tbs_budget_bytes,
            "strict TBS-atomic violation at seq={seq}: wire={} > tbs={}",
            summary.total_wire_bytes,
            summary.tbs_budget_bytes
        );
        assert!(
            (summary.max_single_tile_bytes as usize) <= quic_pair.effective_tile_mtu(),
            "tile exceeded QUIC MTU: {} > {}",
            summary.max_single_tile_bytes,
            quic_pair.effective_tile_mtu()
        );

        let deadline_ns = zevrik_fabric::tai_now_ns() + 100_000;
        while zevrik_fabric::tai_now_ns() < deadline_ns {
            tokio::task::yield_now().await;
        }
    }

    let (reconstructed_frames, dup_ignored) = rx_task.await.expect("join QUIC receiver");
    let snap = quic_pair.metrics.snapshot();
    let total_generated_tiles = snap.tiles_sent + snap.tiles_dropped_simulated;
    let empirical_drop_rate =
        (snap.tiles_dropped_simulated as f64) / (total_generated_tiles.max(1) as f64);

    assert_eq!(snap.frames_sent, 100);
    assert_eq!(
        snap.unauthorized_rejected, 1,
        "spoofed session_id datagram must be rejected by mTLS session ACL"
    );
    assert!(
        dup_ignored >= 50,
        "duplicate tile_idx=0 datagrams must be deduplicated via u128 bitmap (ignored={dup_ignored})"
    );
    assert!(
        (0.10..=0.20).contains(&empirical_drop_rate),
        "expected ~15% datagram erasure rate, observed {:.2}% ({}/{})",
        empirical_drop_rate * 100.0,
        snap.tiles_dropped_simulated,
        total_generated_tiles
    );
    assert!(reconstructed_frames.len() >= 98);

    let mut total_erasure_recovered = 0u32;
    let mut assembly_spans_ns: Vec<u64> = Vec::with_capacity(reconstructed_frames.len());
    for f in &reconstructed_frames {
        assert_eq!(f.tensor_bytes.len(), 32_768);
        assert!(f.report.channels_reconstructed >= 1);
        total_erasure_recovered += u32::from(f.report.erasure_recovered_tiles);
        assembly_spans_ns.push(f.assembly_span_ns);
    }

    assembly_spans_ns.sort_unstable();
    let p50_span_ns = assembly_spans_ns[assembly_spans_ns.len() / 2];
    let p95_span_ns = assembly_spans_ns[(assembly_spans_ns.len() * 95) / 100];

    println!(
        "[Oktara mTLS QUIC 1400B + 15% Erasure] frames={}/100 | tiles_tx={} (parity={}) dropped={} ({:.1}%) | xor_parity_recovered_tiles={} | dup_ignored={} | hol_p50={}us p95={}us",
        reconstructed_frames.len(),
        snap.tiles_sent,
        snap.parity_tiles_sent,
        snap.tiles_dropped_simulated,
        empirical_drop_rate * 100.0,
        total_erasure_recovered,
        dup_ignored,
        p50_span_ns / 1_000,
        p95_span_ns / 1_000,
    );

    assert!(
        total_erasure_recovered > 0,
        "cross-tile XOR erasure parity datagrams must recover whole dropped QUIC datagrams in 0 ms"
    );
    assert!(
        p50_span_ns < 5_000_000,
        "HoL-free assembly p50 ({p50_span_ns} ns) must avoid 45-120 ms retransmission stalls"
    );
}

#[test]
fn cross_tile_xor_erasure_parity_lossless_recovery_duplicate_dos_and_tai_deadline_eviction() {
    let shape = TensorShape::split_resnet18_fp16();
    let registry = OktaraTaskRegistry::with_canonical_split_models();
    let src_tensor = build_realistic_resnet18_fp16_tensor(&registry);
    let mut ws = OktaraScratchWorkspace::new();

    // High-SINR frame with generous TBS (`32,000 B`) so Oktara emits P = 2 interleaved parity tiles:
    let state = ZevrikLinkState {
        session_id: 99,
        slot_id: 1,
        rbir_sinr_centidb: 2_100,
        tta_blockage_ms: TTA_CLEAR_LOS_MS,
        p_nlos_q15: 100,
        next_tbs_bytes: 32_000,
        ..ZevrikLinkState::default()
    };
    let summary = prune_and_tile_tensor(
        &src_tensor,
        shape,
        99,
        10,
        TASK_SPLIT_RESNET18,
        &state,
        None,
        Some(&registry),
        OKTARA_QUIC_1400_SAFE_TILE_BYTES,
        &mut ws,
    )
    .unwrap();
    assert_eq!(summary.parity_tiles, 2);
    assert!(summary.total_wire_bytes <= 32_000);

    // Drop 2 whole systematic data datagrams (`tile_idx = 2` even group AND `tile_idx = 5` odd group),
    // keeping parity tiles `K` and `K+1`: both dropped QUIC datagrams must be recovered 100% losslessly!
    let mut reference_no_loss = vec![0u8; shape.total_bytes()];
    let _ = reconstruct_tensor_from_tiles(
        (0..ws.data_tiles()).map(|i| ws.tile_bytes(i)),
        shape,
        TASK_SPLIT_RESNET18,
        Some(&registry),
        true,
        &mut reference_no_loss,
    )
    .unwrap();

    let erased_two: Vec<&[u8]> = (0..ws.num_tiles())
        .filter(|&i| i != 2 && i != 5)
        .map(|i| ws.tile_bytes(i))
        .collect();
    // Verify parity flag is set on last two tiles:
    let last_hdr = OktaraTileHeader::decode(ws.tile_bytes(ws.num_tiles() - 1)).unwrap();
    assert_ne!(last_hdr.flags & TILE_FLAG_ERASURE_PARITY, 0);

    let mut recovered_tensor = vec![0u8; shape.total_bytes()];
    let rep = reconstruct_tensor_from_tiles(
        erased_two,
        shape,
        TASK_SPLIT_RESNET18,
        Some(&registry),
        true,
        &mut recovered_tensor,
    )
    .unwrap();
    assert_eq!(rep.erasure_recovered_tiles, 2);
    assert!(rep.complete_frame);
    assert_eq!(rep.channels_reconstructed, summary.retained_channels);
    assert_eq!(
        recovered_tensor, reference_no_loss,
        "2-erasure even/odd XOR parity recovery must be bit-for-bit identical to lossless reception!"
    );

    // Verify assembler resists duplicate `tile_idx = 0` flood AND enforces `evict_expired`:
    let mut asm = OktaraHoLFreeAssembler::new(shape, true, 4).with_security_policy(vec![99], 4);
    let t0_ns = 1_000_000_000u64;
    let dgram0 = Bytes::copy_from_slice(ws.tile_bytes(0));
    for _ in 0..25 {
        let done = asm
            .ingest_datagram_at(dgram0.clone(), Some(&registry), t0_ns)
            .unwrap();
        assert!(
            done.is_empty(),
            "25 duplicate copies of tile_idx=0 must NOT falsely complete multi-tile frame!"
        );
    }
    assert_eq!(asm.duplicate_tiles_ignored(), 24);
    assert_eq!(asm.inflight_frame_count(), 1);

    // Wall-clock deadline eviction after `2.0 ms` stall (`max_age_ns = 1_500_000`):
    let evicted = asm
        .evict_expired(t0_ns + 2_000_000, 1_500_000, Some(&registry))
        .unwrap();
    assert_eq!(evicted.len(), 1);
    assert_eq!(evicted[0].frame_seq, 10);
    assert_eq!(asm.inflight_frame_count(), 0);
}

#[test]
fn hybrid_regime_switching_tbs_atomicity_and_batchnorm_mean_shift_gain() {
    let shape = TensorShape::split_resnet18_fp16();
    let registry = OktaraTaskRegistry::with_canonical_split_models();
    let src_tensor = build_realistic_resnet18_fp16_tensor(&registry);
    let mut ws = OktaraScratchWorkspace::new();

    let hi_los = ZevrikLinkState {
        session_id: 7,
        slot_id: 1,
        rbir_sinr_centidb: 1_850,
        tta_blockage_ms: TTA_CLEAR_LOS_MS,
        p_nlos_q15: 200,
        next_tbs_bytes: 28_000,
        ..ZevrikLinkState::default()
    };
    let s_taylor = prune_and_tile_tensor(
        &src_tensor,
        shape,
        7,
        1,
        TASK_SPLIT_RESNET18,
        &hi_los,
        None,
        Some(&registry),
        OKTARA_QUIC_1400_SAFE_TILE_BYTES,
        &mut ws,
    )
    .unwrap();
    assert_eq!(s_taylor.regime, OktaraPruningRegime::TaylorSensitivity);
    assert!(s_taylor.total_wire_bytes <= 28_000);

    let lo_sinr = ZevrikLinkState {
        rbir_sinr_centidb: 650,
        next_tbs_bytes: 10_000,
        ..hi_los
    };
    let s_l2 = prune_and_tile_tensor(
        &src_tensor,
        shape,
        7,
        2,
        TASK_SPLIT_RESNET18,
        &lo_sinr,
        None,
        Some(&registry),
        OKTARA_QUIC_1400_SAFE_TILE_BYTES,
        &mut ws,
    )
    .unwrap();
    assert_eq!(s_l2.regime, OktaraPruningRegime::L2Magnitude);
    assert!(s_l2.total_wire_bytes <= 10_000);

    let pre_block = ZevrikLinkState {
        rbir_sinr_centidb: 1_900,
        tta_blockage_ms: 35,
        p_nlos_q15: 24_000,
        next_tbs_bytes: 7_200,
        ..hi_los
    };
    let s_blk = prune_and_tile_tensor(
        &src_tensor,
        shape,
        7,
        3,
        TASK_SPLIT_RESNET18,
        &pre_block,
        None,
        Some(&registry),
        OKTARA_QUIC_1400_SAFE_TILE_BYTES,
        &mut ws,
    )
    .unwrap();
    assert_eq!(s_blk.regime, OktaraPruningRegime::PreBlockageAggressive);
    assert!(s_blk.total_wire_bytes <= 7_200);

    // Drop >P systematic data tiles (`i % 3 == 1`) without parity tiles so concealment fallback engages,
    // and prove BatchNorm mean-shift compensation cuts tensor MSE by > 2x vs. blind zero-filling!
    let surviving_data_only: Vec<Vec<u8>> = (0..ws.data_tiles())
        .filter(|i| i % 3 != 1)
        .rev()
        .map(|i| ws.tile_bytes(i).to_vec())
        .collect();
    assert!(!surviving_data_only.is_empty());

    let mut out_zero_fill = vec![0u8; shape.total_bytes()];
    let mut out_bn_comp = vec![0u8; shape.total_bytes()];

    let rep_zero = reconstruct_tensor_from_tiles(
        surviving_data_only.iter(),
        shape,
        TASK_SPLIT_RESNET18,
        Some(&registry),
        false,
        &mut out_zero_fill,
    )
    .unwrap();
    let rep_bn = reconstruct_tensor_from_tiles(
        surviving_data_only.iter(),
        shape,
        TASK_SPLIT_RESNET18,
        Some(&registry),
        true,
        &mut out_bn_comp,
    )
    .unwrap();

    assert_eq!(
        rep_zero.channels_reconstructed,
        rep_bn.channels_reconstructed
    );
    assert!(rep_bn.channels_bn_compensated > 150);

    let mse_zero = compute_fp16_mse(&src_tensor, &out_zero_fill);
    let mse_bn = compute_fp16_mse(&src_tensor, &out_bn_comp);
    assert!(
        mse_bn < mse_zero * 0.45,
        "BatchNorm mean-shift compensation ({mse_bn:.6}) must reduce deep-fade MSE by >2x over zero-filling ({mse_zero:.6})"
    );
}

fn compute_fp16_mse(a: &[u8], b: &[u8]) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut n = 0usize;
    for (pa, pb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        let va = f16_bits_to_f32(u16::from_le_bytes([pa[0], pa[1]])) as f64;
        let vb = f16_bits_to_f32(u16::from_le_bytes([pb[0], pb[1]])) as f64;
        let d = va - vb;
        sum_sq += d * d;
        n += 1;
    }
    sum_sq / (n.max(1) as f64)
}
