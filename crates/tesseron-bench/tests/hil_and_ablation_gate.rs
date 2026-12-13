use tesseron_bench::{run_aerial_e3_ota_replay, run_full_6way_knockout_ablation, AblationVariant};

#[test]
fn six_engine_munich_knockout_ablation_clears_sub250us_and_eliminates_nlos_semantic_cliff() {
    let rows = run_full_6way_knockout_ablation();
    assert_eq!(rows.len(), 6);

    let full = &rows[0];
    let wo_kovara = &rows[1];
    let wo_kymara = &rows[2];
    let wo_apsidal = &rows[3];
    let wo_oktara = &rows[4];
    let wo_collima = &rows[5];

    assert_eq!(full.variant, AblationVariant::FullTesseron);
    #[cfg(not(debug_assertions))]
    assert!(
        full.critical_path_p50_us < 250.0,
        "Full TESSERON release critical-path P50 ({:.2} us) must clear 250 us (mu=2) slot budget",
        full.critical_path_p50_us
    );
    #[cfg(debug_assertions)]
    assert!(
        full.critical_path_p50_us < 5_000.0,
        "Full TESSERON unoptimized debug critical-path P50 ({:.2} us) sanity bound",
        full.critical_path_p50_us
    );
    assert!(
        full.nlos_window_mean_bler_pct < 5.0,
        "Full TESSERON NLoS BLER ({:.2}%) must remain < 5%",
        full.nlos_window_mean_bler_pct
    );
    assert!(
        full.resnet18_nlos_acc_pct > 84.0 && full.vit_tiny_nlos_acc_pct > 82.0,
        "Full TESSERON must sustain >84% ResNet-18 ({:.2}%) and >82% ViT-Tiny ({:.2}%) accuracy through 28 GHz truck blockage",
        full.resnet18_nlos_acc_pct,
        full.vit_tiny_nlos_acc_pct
    );
    assert!(
        full.frame_delivery_p99_ms < 1.0,
        "Full TESSERON QUIC RFC 9221 delivery P99 ({:.2} ms) must be < 1.0 ms (0 HoL stall)",
        full.frame_delivery_p99_ms
    );

    // Verify each Leave-One-Out knockout demonstrates its expected physical failure mode:
    assert!(
        wo_kovara.nlos_window_mean_bler_pct > full.nlos_window_mean_bler_pct + 5.0
            || wo_kovara.semantic_cliff_outage_ms > full.semantic_cliff_outage_ms + 2.0,
        "w/o Kovara must exhibit reactive NLoS onset cliff (full BLER={:.2}%, wo_kovara BLER={:.2}%)",
        full.nlos_window_mean_bler_pct,
        wo_kovara.nlos_window_mean_bler_pct
    );
    assert!(
        wo_kymara.nlos_window_mean_bler_pct > full.nlos_window_mean_bler_pct * 4.0,
        "w/o Kymara static LoS PHY must suffer >4x NLoS BLER degradation ({:.2}% vs {:.2}%)",
        wo_kymara.nlos_window_mean_bler_pct,
        full.nlos_window_mean_bler_pct
    );
    assert!(
        wo_apsidal.critical_path_p50_us > 250.0,
        "w/o Apsidal out-of-process E3/jBPF socket must exceed 250 us mu=2 budget ({:.2} us)",
        wo_apsidal.critical_path_p50_us
    );
    assert!(
        wo_oktara.frame_delivery_p99_ms > 25.0,
        "w/o Oktara unpruned reliable stream must exhibit HoL retransmission spikes ({:.2} ms)",
        wo_oktara.frame_delivery_p99_ms
    );
    assert!(
        wo_collima.nlos_window_mean_bler_pct > full.nlos_window_mean_bler_pct * 3.0,
        "w/o Collima uncalibrated twin must degrade NLoS specular beam/NRX BLER ({:.2}% vs {:.2}%)",
        wo_collima.nlos_window_mean_bler_pct,
        full.nlos_window_mean_bler_pct
    );
}

#[test]
fn aerial_sense_e3_shm_v110_ota_replay_completes_with_zero_overwrites() {
    let rep = run_aerial_e3_ota_replay(256);
    assert_eq!(rep.frames_replayed, 256);
    assert_eq!(rep.cpis_processed, 8);
    assert_eq!(rep.e3_ring_overwrites, 0);
    assert!(
        rep.detected_moving_targets >= 8,
        "Kovara must detect the moving vehicle scatterer across all 8 OTA CPIs (got {})",
        rep.detected_moving_targets
    );
}
