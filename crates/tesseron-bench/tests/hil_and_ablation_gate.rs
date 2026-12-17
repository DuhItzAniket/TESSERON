use tesseron_bench::{
    run_aerial_e3_ota_replay, run_monte_carlo_6way_ablation, run_multi_ue_scaling_sweep,
    AblationVariant,
};

#[test]
fn six_engine_munich_surrogate_free_ablation_clears_sub250us_and_resolves_deadline_paradox() {
    // Run 3 Monte Carlo seeds in CI test (`--release` & debug) to verify statistical & physical invariants fast;
    // the full N=50 Monte Carlo suite runs in `run_tesseron_ablation`.
    let seeds = if cfg!(debug_assertions) { 1 } else { 3 };
    let rows = run_monte_carlo_6way_ablation(seeds);
    assert_eq!(rows.len(), 6);

    let full = &rows[0];
    let wo_kovara = &rows[1];
    let wo_kymara = &rows[2];
    #[cfg_attr(debug_assertions, allow(unused_variables))]
    let wo_apsidal = &rows[3];
    let wo_oktara = &rows[4];
    let wo_collima = &rows[5];

    assert_eq!(full.variant, AblationVariant::FullTesseron);
    #[cfg(not(debug_assertions))]
    assert!(
        full.critical_path_p50_us.mean < 250.0,
        "Full TESSERON release critical-path P50 ({:.2} us) must clear 250 us (FR2 mu=2) slot budget",
        full.critical_path_p50_us.mean
    );
    #[cfg(debug_assertions)]
    assert!(
        full.critical_path_p50_us.mean < 5_000.0,
        "Full TESSERON debug critical-path P50 ({:.2} us) sanity bound",
        full.critical_path_p50_us.mean
    );

    assert!(
        full.raw_phy_nlos_bler_pct.mean < 12.0,
        "Full TESSERON raw PHY NLoS QC-LDPC BLER ({:.2}%) must remain low under real TDL-C decoding",
        full.raw_phy_nlos_bler_pct.mean
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(
            full.effective_nlos_ser_pct.mean < 12.0,
            "Full TESSERON NLoS SER_eff ({:.2}%) must remain low under real TDL-C + QC-LDPC + FAPI deadline",
            full.effective_nlos_ser_pct.mean
        );
        assert!(
            full.resnet18_deadline_acc_pct.mean > 80.0 && full.vit_tiny_deadline_acc_pct.mean > 78.0,
            "Full TESSERON must sustain >80% ResNet-18 ({:.2}%) and >78% ViT-Tiny ({:.2}%) deadline-valid accuracy",
            full.resnet18_deadline_acc_pct.mean,
            full.vit_tiny_deadline_acc_pct.mean
        );
        assert!(
            full.delivery_p99_ms.mean < 1.5,
            "Full TESSERON QUIC RFC 9221 delivery P99 ({:.2} ms) must be < 1.5 ms (0 HoL stall)",
            full.delivery_p99_ms.mean
        );
    }

    // Verify each Leave-One-Out knockout demonstrates its genuine emergent physical failure mode:
    #[cfg(not(debug_assertions))]
    assert!(
        wo_kovara.effective_nlos_ser_pct.mean > full.effective_nlos_ser_pct.mean + 3.0
            || wo_kovara.total_outage_ms.mean > full.total_outage_ms.mean + 2.0,
        "w/o Kovara must exhibit reactive NLoS onset cliff (full SER={:.2}%, wo_kovara SER={:.2}%)",
        full.effective_nlos_ser_pct.mean,
        wo_kovara.effective_nlos_ser_pct.mean
    );
    #[cfg(debug_assertions)]
    assert!(
        wo_kovara.raw_phy_nlos_bler_pct.mean > full.raw_phy_nlos_bler_pct.mean + 3.0,
        "w/o Kovara must exhibit higher reactive NLoS PHY BLER ({:.2}% vs {:.2}%)",
        wo_kovara.raw_phy_nlos_bler_pct.mean,
        full.raw_phy_nlos_bler_pct.mean
    );
    assert!(
        wo_kymara.raw_phy_nlos_bler_pct.mean > full.raw_phy_nlos_bler_pct.mean + 10.0,
        "w/o Kymara static LoS-Shallow LMMSE must suffer higher real TDL-C QC-LDPC BLER ({:.2}% vs {:.2}%)",
        wo_kymara.raw_phy_nlos_bler_pct.mean,
        full.raw_phy_nlos_bler_pct.mean
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(
            wo_apsidal.critical_path_p50_us.mean > full.critical_path_p50_us.mean + 10.0
                && wo_apsidal.host_cpu_p50_us.mean > full.host_cpu_p50_us.mean * 1.4,
            "w/o Apsidal Linux UnixStream E3 IPC must incur higher control latency (crit {:.2} vs {:.2} us, host {:.2} vs {:.2} us)",
            wo_apsidal.critical_path_p50_us.mean,
            full.critical_path_p50_us.mean,
            wo_apsidal.host_cpu_p50_us.mean,
            full.host_cpu_p50_us.mean
        );
        // Verify the v1.0 `w/o Apsidal` zero-outage paradox is resolved across all runner speeds:
        // out-of-process IPC + 8-slot E3 control delay always incurs strictly higher outage than Full TESSERON,
        // and whenever IPC pushes `crit_p50 > 250 us` (e.g., 2-vCPU / loaded DU), deadline accuracy collapses.
        assert!(
            wo_apsidal.total_outage_ms.mean > full.total_outage_ms.mean
                && wo_apsidal.total_outage_ms.mean > 50.0
                && (wo_apsidal.critical_path_p50_us.mean <= 250.0
                    || wo_apsidal.resnet18_deadline_acc_pct.mean
                        < full.resnet18_deadline_acc_pct.mean),
            "w/o Apsidal deadline paradox check failed: outage={:.2}ms (full {:.2}ms), crit={:.2}us, acc={:.2}% (full {:.2}%)",
            wo_apsidal.total_outage_ms.mean,
            full.total_outage_ms.mean,
            wo_apsidal.critical_path_p50_us.mean,
            wo_apsidal.resnet18_deadline_acc_pct.mean,
            full.resnet18_deadline_acc_pct.mean
        );
    }
    assert!(
        wo_oktara.delivery_p99_ms.mean > 5.0,
        "w/o Oktara unpruned reliable stream must exhibit multi-slot / HARQ HoL stalls > 5 ms ({:.2} ms)",
        wo_oktara.delivery_p99_ms.mean
    );
    assert!(
        wo_collima.raw_phy_nlos_bler_pct.mean > full.raw_phy_nlos_bler_pct.mean + 5.0,
        "w/o Collima uncalibrated beam/Wiener prior must degrade TDL-C QC-LDPC BLER ({:.2}% vs {:.2}%)",
        wo_collima.raw_phy_nlos_bler_pct.mean,
        full.raw_phy_nlos_bler_pct.mean
    );

    let ue_scaling = run_multi_ue_scaling_sweep(&[1, 8, 16]);
    assert_eq!(ue_scaling.len(), 3);
}

#[test]
fn e3_shm_v110_4cell_per_gnb_dsp_conformance_completes_with_zero_overwrites() {
    let rep = run_aerial_e3_ota_replay(256);
    assert_eq!(rep.frames_replayed, 256);
    // 256 frames across 4 demultiplexed gNBs = 64 slow-time symbols/cell = 2 CPIs/cell * 4 cells = 8 CPIs!
    assert_eq!(rep.cpis_processed, 8);
    assert_eq!(rep.e3_ring_overwrites, 0);
    assert!(
        rep.detected_moving_targets >= 8,
        "Per-cell Kovara DSP banks must detect the moving scatterer across all 8 4-cell CPIs (got {})",
        rep.detected_moving_targets
    );
}
