//! Testbed 2: **O-RAN E3 (`SharedMemoryHeader v1.1.0`) Multi-Cell Conformance & `.e3trace` Binary
//! Replay** over `zevrik-e3` (`/dev/shm/e3_ran_buffers`) into `Zevrik` $\to$ per-cell `Kovara`
//! 2D Range-Doppler DSP + `Apsidal` Wasmtime AOT SIMD128 DU reflex control.
//!
//! ## v2.0 Methodological & DSP Fixes
//! 1. **Per-Cell Slow-Time Doppler Demultiplexing**: Maintains 4 independent per-gNB
//!    [`NeuralMtiRangeDopplerDsp`] banks (`dsps[cell_id]`) so slow-time Doppler FFTs never mix
//!    phases across distinct gNBs.
//! 2. **3GPP FR2 $\mu = 2$ Half-Slot SRS Profile**: Uses [`IsacRadioProfile::fr2_28ghz_200mhz_mu2_halfslot_srs`]
//!    ($B = 200\text{ MHz}$ `264 RB`, $T_{\text{SRS}} = 125\,\mu\text{s}$, $T_{\text{CPI}} = 4.0\text{ ms} = 16\text{ slots}$).
//! 3. **Honest `.e3trace` File vs. Synthetic SHM Conformance Labeling**: Supports replaying external
//!    recorded `.e3trace` binary captures via [`run_e3trace_file_replay`] alongside deterministic
//!    multi-cell E3 shared-memory conformance benchmarking.

use std::f32::consts::PI;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::sync::Arc;

use apsidal_du::{execute_du_reflex_over_zevrik, ApsidalSandboxConfig, ApsidalSandboxPool};
use kovara_sdf::{
    Cfar2dConfig, Cfar2dSubBinDetector, Complex32, DelayDopplerMap, DopplerNetV2, IsacRadioProfile,
    NeuralMtiRangeDopplerDsp, SensingCirEcho, NUM_DOPPLER_BINS, NUM_RANGE_BINS,
};
use zevrik_e3::{
    read_e3_ota_trace, write_e3_ota_trace, E3OtaTraceFrame, E3PoolConfig, E3RanBufferPool,
};
use zevrik_fabric::{tai_now_ns, ZevrikArena, ZevrikStateTable};

/// Summary metrics for an O-RAN E3 `SharedMemoryHeader v1.1.0` multi-cell replay run.
#[derive(Debug, Clone, Copy)]
pub struct AerialOtaReplaySummary {
    /// Source mode: `"e3trace_file"` when replayed from disk `.e3trace`, `"synthetic_e3_shm_conformance"` in CI.
    pub source_kind: &'static str,
    pub frames_replayed: usize,
    pub cpis_processed: usize,
    pub e3_ring_overwrites: u64,
    pub detected_moving_targets: usize,
    pub ingest_to_grant_p50_us: f64,
    pub ingest_to_grant_p99_us: f64,
}

fn build_synthetic_4cell_frames(num_frames: usize) -> Vec<E3OtaTraceFrame> {
    let frames = num_frames.max(32);
    let num_cells = if frames >= 128 { 4usize } else { 1usize };
    let mut records = Vec::with_capacity(frames);

    for idx in 0..frames {
        let cell_id = (idx % num_cells) as u16;
        let sym_in_cell_cpi = (idx / num_cells) % NUM_DOPPLER_BINS;

        let mut pusch_iq = vec![0x3Cu8; 8_192];
        pusch_iq[0] = (idx & 0xFF) as u8;
        pusch_iq[1] = cell_id as u8;
        let dmrs_hest = vec![0x2Au8; 2_048];
        let mut srs_iq = vec![0u8; 512];

        let cell_range_bin = 14.5f32 + 2.4 * (cell_id as f32);
        let cell_doppler_bins = 5.2f32 - 1.1 * (cell_id as f32);
        let clutter_bin = 6 + (cell_id as usize) * 3;

        for tap in 0..NUM_RANGE_BINS {
            let clutter_re = if tap == clutter_bin { 6.5f32 } else { 0.02f32 };
            let target_env = (-0.5f32 * ((tap as f32 - cell_range_bin) / 0.72).powi(2)).exp();
            let doppler_phase =
                2.0 * PI * cell_doppler_bins * (sym_in_cell_cpi as f32) / (NUM_DOPPLER_BINS as f32);
            let re = clutter_re + 1.95 * target_env * doppler_phase.cos();
            let im = 1.95 * target_env * doppler_phase.sin();
            srs_iq[tap * 8..tap * 8 + 4].copy_from_slice(&re.to_le_bytes());
            srs_iq[tap * 8 + 4..tap * 8 + 8].copy_from_slice(&im.to_le_bytes());
        }

        records.push(E3OtaTraceFrame {
            slot_id: (idx / num_cells) as u64,
            session_id: 0xAE21_A100 + u64::from(cell_id) + 1,
            cell_id,
            ue_rnti: 0x4401 + cell_id,
            n_prb_ul_bwp: 66, // Exact FR2 mu=2 50 MHz BWP (TS 38.101-2 Table 5.3.2-1)
            rb_snr_centidb: 1_650 - (((idx * 23) % 900) as i16),
            doppler_hz_u16: 520 + (((idx * 41) % 1_100) as u16),
            harq_rv_ack: 0x80,
            active_mcs: 16,
            pusch_iq,
            dmrs_hest,
            srs_iq,
        });
    }
    records
}

/// Generates a deterministic 4-cell FR2 $\mu = 2$ (`66 RB`, `50 MHz`) `.e3trace` binary fixture on disk.
pub fn export_canonical_4cell_e3trace(path: &Path, num_frames: usize) -> std::io::Result<()> {
    let records = build_synthetic_4cell_frames(num_frames);
    let file = File::create(path)?;
    write_e3_ota_trace(BufWriter::new(file), &records)
}

/// Replays a binary `.e3trace` file from disk through `E3RanBufferPool` (`NVE3SHM1 v1.1.0`) into
/// per-cell `Kovara` 2D Range-Doppler DSP banks (`dsps[0..4]`) and `Apsidal` DU Wasm reflex control.
pub fn run_e3trace_file_replay(path: &Path) -> std::io::Result<AerialOtaReplaySummary> {
    let file = File::open(path)?;
    let records = read_e3_ota_trace(BufReader::new(file))?;
    Ok(replay_records_over_e3_shm(&records, "e3trace_file"))
}

/// Runs the deterministic in-memory 4-cell O-RAN E3 `SharedMemoryHeader v1.1.0` conformance & per-cell
/// ISAC DSP benchmark across `num_frames` frames (`num_frames / 4` slow-time symbols per cell).
pub fn run_e3_shm_conformance_benchmark(num_frames: usize) -> AerialOtaReplaySummary {
    let records = build_synthetic_4cell_frames(num_frames);
    replay_records_over_e3_shm(&records, "synthetic_e3_shm_conformance")
}

/// Backward-compatible entrypoint invoking [`run_e3_shm_conformance_benchmark`].
#[inline]
pub fn run_aerial_e3_ota_replay(num_frames: usize) -> AerialOtaReplaySummary {
    run_e3_shm_conformance_benchmark(num_frames)
}

fn replay_records_over_e3_shm(
    records: &[E3OtaTraceFrame],
    source_kind: &'static str,
) -> AerialOtaReplaySummary {
    let e3_cfg = E3PoolConfig::compact_mu2();
    let e3_pool = E3RanBufferPool::new_in_memory(e3_cfg).expect("init E3 v1.1.0 SHM pool");
    e3_pool.verify_header().expect("verify NVE3SHM1 v1.1.0");

    let state_table = ZevrikStateTable::new(64).unwrap();
    let arena = Arc::new(ZevrikArena::new(32, 16 * 1024).unwrap());

    let apsidal_cfg = ApsidalSandboxConfig {
        active_slots: 4,
        spare_slots: 16,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (_engine, _cwasm, mut apsidal_pool) =
        ApsidalSandboxPool::from_embedded_cwasm(apsidal_cfg, Some(Arc::clone(&arena))).unwrap();

    // 3GPP FR2 mu=2 half-slot SRS profile (200 MHz 264 RB, T_SRS = 125 us, T_CPI = 4.0 ms = 16 slots):
    let radio = IsacRadioProfile::fr2_28ghz_200mhz_mu2_halfslot_srs();
    // 4 independent per-cell DSP instances (`dsps[cell_id]`) — never mixes Doppler phases across gNBs!
    let mut dsps = [
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
    ];
    let mut rd_maps = [DelayDopplerMap::default(); 4];
    let mut per_cell_sym_count = [0usize; 4];

    let mut detector = Cfar2dSubBinDetector::new(Cfar2dConfig::default());
    let classifier = DopplerNetV2::new_physics_calibrated();

    let mut latencies_us = Vec::with_capacity(records.len());
    let mut cpis_processed = 0usize;
    let mut detected_moving_targets = 0usize;

    for (idx, rec) in records.iter().enumerate() {
        let cell_slot = (rec.cell_id as usize) & 3;
        let sym_in_cpi = per_cell_sym_count[cell_slot] % NUM_DOPPLER_BINS;
        let cell_cpi_idx = (per_cell_sym_count[cell_slot] / NUM_DOPPLER_BINS) as u32;
        per_cell_sym_count[cell_slot] += 1;

        let t0 = tai_now_ns();

        let ind = e3_pool
            .publish_slot(
                rec.slot_id,
                rec.session_id,
                rec.cell_id,
                rec.ue_rnti,
                rec.n_prb_ul_bwp,
                rec.rb_snr_centidb,
                rec.doppler_hz_u16,
                rec.harq_rv_ack,
                rec.active_mcs,
                &rec.pusch_iq,
                &rec.dmrs_hest,
                &rec.srs_iq,
            )
            .expect("publish E3 slot");

        let ingested = e3_pool
            .ingest_into_zevrik(&ind, &state_table, &arena)
            .expect("ingest E3 slot into Zevrik");

        if let Some(srs_handle) = ingested.isac_echo_handle {
            {
                let guard = arena.read_frozen(srs_handle).unwrap();
                let mut taps = [Complex32::ZERO; NUM_RANGE_BINS];
                for (t, chunk) in taps.iter_mut().zip(guard.chunks_exact(8)) {
                    t.re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    t.im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                }
                let echo = SensingCirEcho {
                    frame_seq: idx as u64,
                    t_ingress_ns: ind.tai_ns,
                    cpi_idx: cell_cpi_idx,
                    cell_id: ind.cell_id,
                    symbol_idx: sym_in_cpi as u16,
                    cir_taps: taps,
                };
                if dsps[cell_slot].ingest_echo(&echo, &mut rd_maps[cell_slot]) {
                    cpis_processed += 1;
                    let batch = detector.detect_multi_target(&rd_maps[cell_slot], &classifier);
                    detected_moving_targets += batch.len;
                }
            }
            arena.release(srs_handle).unwrap();
        }

        let tick = execute_du_reflex_over_zevrik(
            &mut apsidal_pool,
            &state_table,
            cell_slot,
            rec.session_id,
            Some(ingested.pusch_iq_handle),
            ind.n_prb_ul_bwp,
        )
        .expect("Apsidal DU reflex over E3 frame");
        assert!(tick.grant.is_valid());
        assert!(tick.gpu_dispatch.is_some());

        arena.release(ingested.pusch_iq_handle).unwrap();

        let dt_us = (tai_now_ns().saturating_sub(t0)) as f64 / 1_000.0;
        latencies_us.push(dt_us);
    }

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies_us
        .get(latencies_us.len() / 2)
        .copied()
        .unwrap_or(0.0);
    let p99 = latencies_us
        .get((latencies_us.len() * 99) / 100)
        .copied()
        .unwrap_or(0.0);

    AerialOtaReplaySummary {
        source_kind,
        frames_replayed: records.len(),
        cpis_processed,
        e3_ring_overwrites: e3_pool
            .header()
            .overwrites_or_drops
            .load(std::sync::atomic::Ordering::Relaxed),
        detected_moving_targets,
        ingest_to_grant_p50_us: p50,
        ingest_to_grant_p99_us: p99,
    }
}
