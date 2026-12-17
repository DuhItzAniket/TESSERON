//! CLI runner executing TESSERON v2.0 Surrogate-Free 50-Seed Monte Carlo FR2 HIL benchmarks,
//! Velocity Sweeps (`5..25 m/s`), Multi-UE Scaling (`1..32 UEs`), and Multi-Cell `.e3trace` E3
//! Replay, exporting reproducible CSV datasets with 95% Bootstrap Confidence Intervals.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;

use tesseron_bench::{
    export_canonical_4cell_e3trace, run_e3trace_file_replay, run_monte_carlo_6way_ablation,
    run_multi_ue_scaling_sweep, run_velocity_sweep_ablation, AblationVariant,
};

fn main() {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/tesseron_benchmarks"));
    let num_seeds: usize = env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    fs::create_dir_all(&out_dir).expect("create benchmark output directory");

    println!("==========================================================================================================================");
    println!(
        " TESSERON v2.0 — 3GPP FR2 mu=2 (100 MHz 132-RB, 250 us Slot) Surrogate-Free 6-Way Ablation (N = {num_seeds} Monte Carlo Seeds)"
    );
    println!("==========================================================================================================================");

    let mc_rows = run_monte_carlo_6way_ablation(num_seeds);

    println!(
        "{:<37} | {:>10} | {:>10} | {:>10} | {:>10} | {:>11} | {:>10} | {:>9}",
        "Configuration",
        "Host CPU",
        "Slot P50",
        "PHY BLER",
        "SER_eff",
        "ResNet18 DL",
        "Outage",
        "250us Hit"
    );
    println!("{}", "-".repeat(126));
    for r in &mc_rows {
        println!(
            "{:<37} | {:>8.2}us | {:>8.2}us | {:>8.2}% | {:>8.2}% | {:>5.1}+-{:>3.1}% | {:>7.1}ms | {:>8.2}%",
            r.variant.label(),
            r.host_cpu_p50_us.mean,
            r.critical_path_p50_us.mean,
            r.raw_phy_nlos_bler_pct.mean,
            r.effective_nlos_ser_pct.mean,
            r.resnet18_deadline_acc_pct.mean,
            0.5 * (r.resnet18_deadline_acc_pct.ci95_high - r.resnet18_deadline_acc_pct.ci95_low),
            r.total_outage_ms.mean,
            r.deadline_250us_hit_pct.mean,
        );
    }

    // 1. Export 50-seed 6-way knockout ablation summary CSV (preserving backward-compatible column names + v2 CI95 columns!)
    let mut ablation_csv = String::from(
        "slug,configuration,num_seeds,host_cpu_p50_us,gpu_trt_p50_us,crit_p50_us,crit_p50_ci95_lo,crit_p50_ci95_hi,crit_p99_us,kovara_p50_us,kymara_p50_us,apsidal_p50_us,oktara_p50_us,raw_phy_bler_pct,nlos_bler_pct,nlos_ser_ci95_lo,nlos_ser_ci95_hi,outage_ms,max_contig_outage_ms,resnet18_nlos_acc_pct,resnet18_ci95_lo,resnet18_ci95_hi,resnet18_raw_delivered_acc_pct,vit_tiny_nlos_acc_pct,vit_tiny_ci95_lo,vit_tiny_ci95_hi,delivery_p99_ms,deadline_250us_hit_pct\n",
    );
    for r in &mc_rows {
        let rep = &r.representative;
        ablation_csv.push_str(&format!(
            "{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2}\n",
            r.variant.slug(),
            r.variant.label(),
            r.num_seeds,
            r.host_cpu_p50_us.mean,
            rep.gpu_trt_p50_us,
            r.critical_path_p50_us.mean,
            r.critical_path_p50_us.ci95_low,
            r.critical_path_p50_us.ci95_high,
            r.critical_path_p99_us.mean,
            rep.stage_p50_us[0],
            rep.stage_p50_us[1],
            rep.stage_p50_us[2],
            rep.stage_p50_us[3],
            r.raw_phy_nlos_bler_pct.mean,
            r.effective_nlos_ser_pct.mean,
            r.effective_nlos_ser_pct.ci95_low,
            r.effective_nlos_ser_pct.ci95_high,
            r.total_outage_ms.mean,
            r.max_contiguous_outage_ms.mean,
            r.resnet18_deadline_acc_pct.mean,
            r.resnet18_deadline_acc_pct.ci95_low,
            r.resnet18_deadline_acc_pct.ci95_high,
            r.resnet18_raw_acc_pct.mean,
            r.vit_tiny_deadline_acc_pct.mean,
            r.vit_tiny_deadline_acc_pct.ci95_low,
            r.vit_tiny_deadline_acc_pct.ci95_high,
            r.delivery_p99_ms.mean,
            r.deadline_250us_hit_pct.mean,
        ));
    }
    let ablation_path = out_dir.join("tesseron_6way_ablation.csv");
    fs::write(&ablation_path, ablation_csv).expect("write ablation CSV");

    // 2. Export 1,600-slot (`400.0 ms`, `0.250 ms/slot`) time-series CSV across key variants
    let mut ts_csv = String::from(
        "variant,slot,time_ms,true_los_sinr_db,post_eq_sinr_db,tta_ms,p_nlos,phy_coded_bler,effective_slot_err,resnet18_acc_pct,vit_tiny_acc_pct,delivery_ms,host_cpu_us,gpu_trt_us,crit_us,mcs,engine,pruning_bps\n",
    );
    for r in &mc_rows {
        if matches!(
            r.variant,
            AblationVariant::FullTesseron
                | AblationVariant::WithoutKovara
                | AblationVariant::WithoutApsidal
                | AblationVariant::WithoutOktara
                | AblationVariant::WithoutCollima
        ) {
            for s in &r.representative.timeseries {
                ts_csv.push_str(&format!(
                    "{},{},{:.2},{:.3},{:.3},{},{:.4},{:.5},{:.1},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{}\n",
                    r.variant.slug(),
                    s.slot,
                    s.time_ms,
                    s.true_los_sinr_db,
                    s.post_eq_sinr_db,
                    s.tta_ms,
                    s.p_nlos,
                    s.phy_coded_bler,
                    s.effective_slot_err,
                    s.resnet18_top1_acc_pct,
                    s.vit_tiny_top1_acc_pct,
                    s.frame_delivery_latency_ms,
                    s.host_cpu_us,
                    s.gpu_trt_us,
                    s.critical_path_us,
                    s.active_mcs,
                    s.active_engine,
                    s.active_pruning_bps,
                ));
            }
        }
    }
    let ts_path = out_dir.join("tesseron_munich_timeseries.csv");
    fs::write(&ts_path, ts_csv).expect("write timeseries CSV");

    // 3. Velocity sweep (`5..25 m/s`, `10` seeds/point) & Multi-UE scaling (`1..32 UEs`)
    let vel_rows = run_velocity_sweep_ablation(&[5.0, 10.0, 15.0, 20.0, 25.0], 10);
    let mut vel_csv = String::from(
        "truck_speed_mps,full_effective_ser_pct,full_resnet18_acc_pct,wo_kovara_effective_ser_pct,wo_kovara_resnet18_acc_pct\n",
    );
    println!("\n[28 GHz FR2 Half-Slot SRS (T_SRS=125us, v_max=21.4m/s) Velocity Sweep]");
    for v in &vel_rows {
        println!(
            "  v={:>4.1} m/s | Full SER={:>5.2}% Acc={:>5.2}% | w/o Kovara SER={:>6.2}% Acc={:>5.2}%",
            v.truck_speed_mps,
            v.full_effective_ser_pct,
            v.full_resnet18_acc_pct,
            v.wo_kovara_effective_ser_pct,
            v.wo_kovara_resnet18_acc_pct,
        );
        vel_csv.push_str(&format!(
            "{:.1},{:.3},{:.3},{:.3},{:.3}\n",
            v.truck_speed_mps,
            v.full_effective_ser_pct,
            v.full_resnet18_acc_pct,
            v.wo_kovara_effective_ser_pct,
            v.wo_kovara_resnet18_acc_pct,
        ));
    }
    fs::write(out_dir.join("tesseron_velocity_sweep.csv"), vel_csv).expect("write velocity CSV");

    let ue_rows = run_multi_ue_scaling_sweep(&[1, 2, 4, 8, 16, 32]);
    let mut ue_csv = String::from(
        "num_ues,total_host_du_upf_p50_us,total_host_du_upf_p99_us,per_ue_amortized_us,fits_sub250us_fapi_pipeline\n",
    );
    println!("\n[Multi-UE Host DU (Zevrik + Apsidal Wasm Pool) + UPF (Oktara) Scaling]");
    for u in &ue_rows {
        println!(
            "  UEs={:>2} | total_host_p50={:>6.2}us p99={:>6.2}us | per_ue={:>5.2}us | sub250us_fapi={}",
            u.num_ues,
            u.total_host_du_upf_p50_us,
            u.total_host_du_upf_p99_us,
            u.per_ue_amortized_us,
            u.fits_sub250us_with_gpu_pipelining,
        );
        ue_csv.push_str(&format!(
            "{},{:.3},{:.3},{:.3},{}\n",
            u.num_ues,
            u.total_host_du_upf_p50_us,
            u.total_host_du_upf_p99_us,
            u.per_ue_amortized_us,
            u.fits_sub250us_with_gpu_pipelining,
        ));
    }
    fs::write(out_dir.join("tesseron_multi_ue_scaling.csv"), ue_csv).expect("write UE scaling CSV");

    // 4. Testbed 2: Export & replay canonical 4-cell binary `.e3trace` file (`1,024` frames = `256` symbols/cell = `8` CPIs/cell = `32` CPIs total!)
    let trace_path = out_dir.join("canonical_4cell_fr2_mu2.e3trace");
    export_canonical_4cell_e3trace(&trace_path, 1_024).expect("export .e3trace binary fixture");
    let ota =
        run_e3trace_file_replay(&trace_path).expect("replay .e3trace file over E3 v1.1.0 SHM");
    println!("\n[O-RAN E3 v1.1.0 4-Cell Per-gNB DSP `.e3trace` Replay]");
    println!(
        "  source={} | frames={} | cpis={} | ring_overwrites={} | detected_targets={} | ingest_to_grant_p50={:.2}us p99={:.2}us",
        ota.source_kind,
        ota.frames_replayed,
        ota.cpis_processed,
        ota.e3_ring_overwrites,
        ota.detected_moving_targets,
        ota.ingest_to_grant_p50_us,
        ota.ingest_to_grant_p99_us
    );

    let ota_csv = format!(
        "source_kind,frames_replayed,cpis_processed,e3_ring_overwrites,detected_moving_targets,ingest_to_grant_p50_us,ingest_to_grant_p99_us\n{},{},{},{},{},{:.3},{:.3}\n",
        ota.source_kind,
        ota.frames_replayed,
        ota.cpis_processed,
        ota.e3_ring_overwrites,
        ota.detected_moving_targets,
        ota.ingest_to_grant_p50_us,
        ota.ingest_to_grant_p99_us
    );
    fs::write(out_dir.join("tesseron_aerial_e3_ota_replay.csv"), ota_csv).expect("write E3 CSV");

    println!(
        "\nExported all TESSERON v2.0 CSV datasets to {}",
        out_dir.display()
    );
}
