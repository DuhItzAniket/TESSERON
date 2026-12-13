//! CLI runner executing TESSERON Phase 6 benchmarks and exporting reproducible CSV datasets
//! for IEEE manuscript tables/figures and Google Drive `TESSERON/benchmarks/` archival.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;

use tesseron_bench::{run_aerial_e3_ota_replay, run_full_6way_knockout_ablation, AblationVariant};

fn main() {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/tesseron_benchmarks"));
    fs::create_dir_all(&out_dir).expect("create benchmark output directory");

    println!("==========================================================================================");
    println!(
        " TESSERON Phase 6 — 6-Engine 28 GHz Munich Fresnel Blockage & 6-Way Knockout Ablation"
    );
    println!("==========================================================================================");

    let rows = run_full_6way_knockout_ablation();

    println!(
        "{:<37} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Configuration", "Crit P50", "NLoS BLER", "Outage", "ResNet18", "ViT-Tiny", "Deliv P99"
    );
    println!("{}", "-".repeat(109));
    for r in &rows {
        println!(
            "{:<37} | {:>7.2}us | {:>8.2}% | {:>7.1}ms | {:>8.2}% | {:>8.2}% | {:>7.2}ms",
            r.variant.label(),
            r.critical_path_p50_us,
            r.nlos_window_mean_bler_pct,
            r.semantic_cliff_outage_ms,
            r.resnet18_nlos_acc_pct,
            r.vit_tiny_nlos_acc_pct,
            r.frame_delivery_p99_ms
        );
    }

    // 1. Export 6-way knockout ablation summary CSV
    let mut ablation_csv = String::from(
        "slug,configuration,crit_p50_us,crit_p99_us,kovara_p50_us,kymara_p50_us,apsidal_p50_us,oktara_p50_us,nlos_bler_pct,outage_ms,resnet18_nlos_acc_pct,vit_tiny_nlos_acc_pct,delivery_p99_ms,deadline_250us_hit_pct\n",
    );
    for r in &rows {
        ablation_csv.push_str(&format!(
            "{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.3},{:.3},{:.3},{:.2}\n",
            r.variant.slug(),
            r.variant.label(),
            r.critical_path_p50_us,
            r.critical_path_p99_us,
            r.stage_p50_us[0],
            r.stage_p50_us[1],
            r.stage_p50_us[2],
            r.stage_p50_us[3],
            r.nlos_window_mean_bler_pct,
            r.semantic_cliff_outage_ms,
            r.resnet18_nlos_acc_pct,
            r.vit_tiny_nlos_acc_pct,
            r.frame_delivery_p99_ms,
            r.deadline_250us_hit_rate_pct,
        ));
    }
    let ablation_path = out_dir.join("tesseron_6way_ablation.csv");
    fs::write(&ablation_path, ablation_csv).expect("write ablation CSV");

    // 2. Export 400-slot time-series CSV for `Full TESSERON`, `w/o Kovara`, `w/o Oktara`, and `w/o Collima`
    let mut ts_csv = String::from(
        "variant,slot,time_ms,true_los_sinr_db,post_eq_sinr_db,tta_ms,p_nlos,coded_bler,resnet18_acc_pct,vit_tiny_acc_pct,delivery_ms,crit_us,mcs,engine,pruning_bps\n",
    );
    for r in &rows {
        if matches!(
            r.variant,
            AblationVariant::FullTesseron
                | AblationVariant::WithoutKovara
                | AblationVariant::WithoutOktara
                | AblationVariant::WithoutCollima
        ) {
            for s in &r.timeseries {
                ts_csv.push_str(&format!(
                    "{},{},{:.2},{:.3},{:.3},{},{:.4},{:.5},{:.3},{:.3},{:.3},{:.3},{},{},{}\n",
                    r.variant.slug(),
                    s.slot,
                    s.time_ms,
                    s.true_los_sinr_db,
                    s.post_eq_sinr_db,
                    s.tta_ms,
                    s.p_nlos,
                    s.coded_bler,
                    s.resnet18_top1_acc_pct,
                    s.vit_tiny_top1_acc_pct,
                    s.frame_delivery_latency_ms,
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

    // 3. Run Testbed 2: NVIDIA Aerial Sense E3 SharedMemoryHeader v1.1.0 OTA trace replay (1,024 frames)
    let ota = run_aerial_e3_ota_replay(1_024);
    println!("\n[NVIDIA Aerial Sense E3 v1.1.0 OTA Replay]");
    println!(
        "  frames={} | cpis={} | ring_overwrites={} | detected_targets={} | ingest_to_grant_p50={:.2}us p99={:.2}us",
        ota.frames_replayed,
        ota.cpis_processed,
        ota.e3_ring_overwrites,
        ota.detected_moving_targets,
        ota.ingest_to_grant_p50_us,
        ota.ingest_to_grant_p99_us
    );

    let ota_csv = format!(
        "frames_replayed,cpis_processed,e3_ring_overwrites,detected_moving_targets,ingest_to_grant_p50_us,ingest_to_grant_p99_us\n{},{},{},{},{:.3},{:.3}\n",
        ota.frames_replayed,
        ota.cpis_processed,
        ota.e3_ring_overwrites,
        ota.detected_moving_targets,
        ota.ingest_to_grant_p50_us,
        ota.ingest_to_grant_p99_us
    );
    let ota_path = out_dir.join("tesseron_aerial_e3_ota_replay.csv");
    fs::write(&ota_path, ota_csv).expect("write OTA CSV");

    println!("\nExported benchmark CSVs to {}", out_dir.display());
}
