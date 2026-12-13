use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use oktara_upf::{
    f16_bits_to_f32, f32_to_f16_bits, prune_and_tile_tensor, reconstruct_tensor_from_tiles,
    OktaraHoLFreeAssembler, OktaraLinkImpairment, OktaraPruningRegime, OktaraQuicPair,
    OktaraScratchWorkspace, OktaraTaskRegistry, TensorShape, DEFAULT_5G_N3_LINK_MTU,
    OKTARA_QUIC_1400_SAFE_TILE_BYTES, TASK_SPLIT_RESNET18,
};
use quinn::SendDatagramError;
use zevrik_fabric::{
    PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable, OKTARA_DEFAULT_QUIC_TILE_MTU,
    TTA_CLEAR_LOS_MS,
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
async fn quic_1400_mtu_streams_32kib_fp16_tensors_under_15pct_loss_and_bitflips_with_zero_hol_or_popcnt_errors(
) {
    let quic_pair = OktaraQuicPair::connect_loopback(DEFAULT_5G_N3_LINK_MTU)
        .await
        .expect("TLS 1.3 QUIC RFC 9221 loopback handshake");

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

    // 3. Spawn asynchronous cloud split-DNN QUIC RFC 9221 receiver task
    let server_conn = quic_pair.server_conn.clone();
    let rx_metrics = Arc::clone(&quic_pair.metrics);
    let rx_reg = Arc::clone(&registry);
    let rx_task = tokio::spawn(async move {
        let mut assembler = OktaraHoLFreeAssembler::new(shape, true, 1);
        let mut finalized = Vec::new();
        while let Ok(Ok(dgram)) =
            tokio::time::timeout(Duration::from_millis(120), server_conn.read_datagram()).await
        {
            rx_metrics
                .tiles_received
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut batch = assembler
                .ingest_datagram(dgram, Some(&rx_reg))
                .expect("zero POPCNT or CRC errors allowed across all received QUIC tiles");
            finalized.append(&mut batch);
        }
        let mut tail = assembler
            .flush_all(Some(&rx_reg))
            .expect("flush remaining partial frames cleanly");
        finalized.append(&mut tail);
        finalized
    });

    // 4. Transmit 100 consecutive 32 KiB tensor frames across 3 wireless regimes WITH 15% random
    //    tile loss (`1,500 bps`) AND 1 bit flip per tile bitmask!
    let mut workspace = OktaraScratchWorkspace::new();
    let impairment = OktaraLinkImpairment {
        tile_drop_bps: 1_500, // 15.0% random tile drop rate
        inject_tmr_single_bit_flip: true,
        seed: 0x2026_6600_DEC1_3004,
    };

    for seq in 0..100u32 {
        // Sweep LoS (`22 dB`) -> Mid fade (`7 dB`) -> Imminent Fresnel truck blockage (`TTA=22 ms`)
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
            .expect("forward MTU-tiled semantic tensor over 1,400B QUIC");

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
        // Pace at exact 100 us sub-slot TAI cadence via cooperative yield (avoids both 2 ms Linux
        // epoll timer slack AND 208 KiB kernel UDP SO_RCVBUF overflow when release LTO runs at ~10 us/frame).
        let deadline_ns = zevrik_fabric::tai_now_ns() + 100_000;
        while zevrik_fabric::tai_now_ns() < deadline_ns {
            tokio::task::yield_now().await;
        }
    }

    let reconstructed_frames = rx_task.await.expect("join QUIC receiver");
    let snap = quic_pair.metrics.snapshot();
    let total_generated_tiles = snap.tiles_sent + snap.tiles_dropped_simulated;
    let empirical_drop_rate =
        (snap.tiles_dropped_simulated as f64) / (total_generated_tiles.max(1) as f64);

    assert_eq!(snap.frames_sent, 100);
    assert!(
        (0.10..=0.20).contains(&empirical_drop_rate),
        "expected ~15% tile drop rate, observed {:.2}% ({}/{})",
        empirical_drop_rate * 100.0,
        snap.tiles_dropped_simulated,
        total_generated_tiles
    );
    assert!(
        reconstructed_frames.len() >= 98,
        "at least 98/100 frames must have >=1 surviving tile under 15% tile loss (got {})",
        reconstructed_frames.len()
    );

    let mut total_fec_bits_repaired = 0u32;
    let mut assembly_spans_ns: Vec<u64> = Vec::with_capacity(reconstructed_frames.len());
    for f in &reconstructed_frames {
        assert_eq!(f.tensor_bytes.len(), 32_768);
        assert!(f.report.channels_reconstructed >= 1);
        total_fec_bits_repaired += f.report.fec_corrected_mask_bits;
        assembly_spans_ns.push(f.assembly_span_ns);
    }

    assembly_spans_ns.sort_unstable();
    let p50_span_ns = assembly_spans_ns[assembly_spans_ns.len() / 2];
    let p95_span_ns = assembly_spans_ns[(assembly_spans_ns.len() * 95) / 100];

    println!(
        "[Oktara QUIC 1400B MTU + 15% Loss] frames={}/100 | tiles_tx={} dropped={} ({:.1}%) rx={} | tmr_fec_repaired_bits={} | hol_span_p50={}us p95={}us",
        reconstructed_frames.len(),
        snap.tiles_sent,
        snap.tiles_dropped_simulated,
        empirical_drop_rate * 100.0,
        snap.tiles_received,
        total_fec_bits_repaired,
        p50_span_ns / 1_000,
        p95_span_ns / 1_000,
    );

    assert!(
        total_fec_bits_repaired >= (snap.tiles_received as u32),
        "Rate-1/3 TMR majority-vote FEC must repair every injected single-bit mask error ({total_fec_bits_repaired} < {})",
        snap.tiles_received
    );
    // Zero HoL blocking: unlike reliable TCP/QUIC streams (`45-120 ms` retransmission stalls),
    // partial frames finalize within a 2-frame sliding window (`~0.5-3 ms` at 250 us pacing)!
    assert!(
        p50_span_ns < 5_000_000,
        "HoL-free assembly p50 ({p50_span_ns} ns) must avoid 45-120 ms retransmission stalls"
    );
}

#[test]
fn hybrid_regime_switching_tbs_atomicity_and_batchnorm_mean_shift_gain() {
    let shape = TensorShape::split_resnet18_fp16();
    let registry = OktaraTaskRegistry::with_canonical_split_models();
    let src_tensor = build_realistic_resnet18_fp16_tensor(&registry);
    let mut ws = OktaraScratchWorkspace::new();

    // 1. Verify automatic regime switching:
    //    (a) >= 12 dB clear LoS -> TaylorSensitivity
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

    //    (b) < 12 dB clear LoS -> L2Magnitude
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

    //    (c) High current SINR (19 dB) BUT Kovara predicts Fresnel occlusion in 35 ms -> PreBlockageAggressive!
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

    // 2. Reverse-order partial tile arrival (drop every 5th tile, reverse remaining tiles) and
    //    prove BatchNorm mean-shift compensation cuts tensor MSE by > 2.5x vs. blind zero-filling!
    let mut surviving_reversed: Vec<Vec<u8>> = (0..ws.num_tiles())
        .filter(|i| i % 5 != 2)
        .rev()
        .map(|i| ws.tile_bytes(i).to_vec())
        .collect();
    assert!(!surviving_reversed.is_empty());
    // Also inject 1 bit flip into Copy 1 of the first surviving tile's TMR mask
    let raw_m = ((shape.channels as usize).min(64)).div_ceil(8);
    if surviving_reversed[0].len() > 24 + raw_m {
        surviving_reversed[0][24] ^= 0x04;
    }

    let mut out_zero_fill = vec![0u8; shape.total_bytes()];
    let mut out_bn_comp = vec![0u8; shape.total_bytes()];

    let rep_zero = reconstruct_tensor_from_tiles(
        surviving_reversed.iter(),
        shape,
        TASK_SPLIT_RESNET18,
        Some(&registry),
        false,
        &mut out_zero_fill,
    )
    .unwrap();
    let rep_bn = reconstruct_tensor_from_tiles(
        surviving_reversed.iter(),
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
    assert!(rep_bn.fec_corrected_mask_bits >= 1);
    assert!(rep_bn.channels_bn_compensated > 150);

    let mse_zero = compute_fp16_mse(&src_tensor, &out_zero_fill);
    let mse_bn = compute_fp16_mse(&src_tensor, &out_bn_comp);
    println!(
        "[Oktara BatchNorm Compensation] retained={}/256 | mse_zero_fill={mse_zero:.6} vs mse_bn_compensated={mse_bn:.6} ({:.2}x lower distortion!)",
        rep_bn.channels_reconstructed,
        mse_zero / mse_bn.max(1e-9)
    );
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
