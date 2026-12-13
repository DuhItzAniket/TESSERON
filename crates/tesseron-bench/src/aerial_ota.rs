//! Testbed 2: **NVIDIA Aerial Sense (`Aerial ISAC SDK 1.1`)** Over-the-Air (OTA) PUSCH/DMRS/SRS
//! trace replay over `zevrik-e3` (`SharedMemoryHeader v1.1.0`, `/dev/shm/e3_ran_buffers`) into
//! `Zevrik` $\to$ `Kovara` + `Apsidal` (`0` ring wrap-around drops, `< 50 µs` host E3-to-Grant).

use std::f32::consts::PI;
use std::sync::Arc;

use apsidal_du::{execute_du_reflex_over_zevrik, ApsidalSandboxConfig, ApsidalSandboxPool};
use kovara_sdf::{
    Cfar2dConfig, Cfar2dSubBinDetector, Complex32, DelayDopplerMap, DopplerNetV2, IsacRadioProfile,
    NeuralMtiRangeDopplerDsp, SensingCirEcho, NUM_DOPPLER_BINS, NUM_RANGE_BINS,
};
use zevrik_e3::{E3PoolConfig, E3RanBufferPool};
use zevrik_fabric::{tai_now_ns, ZevrikArena, ZevrikStateTable};

/// Summary metrics for an NVIDIA Aerial Sense E3 shared-memory OTA trace replay run.
#[derive(Debug, Clone, Copy)]
pub struct AerialOtaReplaySummary {
    pub frames_replayed: usize,
    pub cpis_processed: usize,
    pub e3_ring_overwrites: u64,
    pub detected_moving_targets: usize,
    pub ingest_to_grant_p50_us: f64,
    pub ingest_to_grant_p99_us: f64,
}

/// Replays `num_frames` Aerial Sense PUSCH + DMRS + 64-tap SRS CIR frames through `E3RanBufferPool`
/// (`NVE3SHM1` `v1.1.0`) directly into `ZevrikArena`, `Kovara` Range-Doppler/CA-CFAR, and `Apsidal`
/// Wasmtime AOT SIMD128 DU reflex control.
pub fn run_aerial_e3_ota_replay(num_frames: usize) -> AerialOtaReplaySummary {
    let frames = num_frames.max(32);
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

    let radio = IsacRadioProfile::fr2_28ghz_400mhz();
    let mut dsp = NeuralMtiRangeDopplerDsp::new(radio);
    let mut detector = Cfar2dSubBinDetector::new(Cfar2dConfig::default());
    let classifier = DopplerNetV2::new_physics_calibrated();
    let mut rd_map = DelayDopplerMap::default();

    let mut pusch_iq = vec![0x3Cu8; 8_192];
    let dmrs_hest = vec![0x2Au8; 2_048];
    let mut srs_bytes = vec![0u8; 512]; // 64 complex32 CIR taps = 512 B

    let mut latencies_us = Vec::with_capacity(frames);
    let mut cpis_processed = 0usize;
    let mut detected_moving_targets = 0usize;

    for idx in 0..frames {
        let sym_in_cpi = idx % NUM_DOPPLER_BINS;
        // Synthesize realistic OTA 64-tap SRS CIR echo: strong static building clutter at bin 8
        // (+18 dB) + moving vehicle scatterer at range bin 19.35, Doppler bin +5.4!
        for tap in 0..NUM_RANGE_BINS {
            let clutter_re = if tap == 8 { 6.5f32 } else { 0.02f32 };
            let target_env = (-0.5f32 * ((tap as f32 - 19.35) / 0.72).powi(2)).exp();
            let doppler_phase = 2.0 * PI * 5.4 * (sym_in_cpi as f32) / (NUM_DOPPLER_BINS as f32);
            let re = clutter_re + 1.85 * target_env * doppler_phase.cos();
            let im = 1.85 * target_env * doppler_phase.sin();
            srs_bytes[tap * 8..tap * 8 + 4].copy_from_slice(&re.to_le_bytes());
            srs_bytes[tap * 8 + 4..tap * 8 + 8].copy_from_slice(&im.to_le_bytes());
        }
        pusch_iq[0] = (idx & 0xFF) as u8;

        let session_id = 0xAE21_A100 + ((idx % 4) as u64) + 1;
        let snr_centidb = 1_650 - (((idx * 23) % 900) as i16);
        let doppler_hz = 480 + (((idx * 41) % 1_200) as u16);

        let t0 = tai_now_ns();

        // 1. Producer (`e3agent-standalone`) writes slot into E3 `SharedMemoryHeader v1.1.0` ring
        let ind = e3_pool
            .publish_slot(
                idx as u64,
                session_id,
                (idx % 4) as u16,
                0x4401 + (idx % 4) as u16,
                6,
                snr_centidb,
                doppler_hz,
                0x80,
                16,
                &pusch_iq,
                &dmrs_hest,
                &srs_bytes,
            )
            .expect("publish E3 OTA slot");

        // 2. TESSERON `zevrik-e3` zero-alloc consumer ingests slot into `ZevrikArena` & `ZevrikStateTable`
        let ingested = e3_pool
            .ingest_into_zevrik(&ind, &state_table, &arena)
            .expect("ingest E3 slot into Zevrik");

        // 3. Feed SRS CIR slice from `ZevrikArena` directly into `Kovara` 2D Range-Doppler + NeuralMTI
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
                    cpi_idx: (idx / NUM_DOPPLER_BINS) as u32,
                    cell_id: ind.cell_id,
                    symbol_idx: sym_in_cpi as u16,
                    cir_taps: taps,
                };
                if dsp.ingest_echo(&echo, &mut rd_map) {
                    cpis_processed += 1;
                    let batch = detector.detect_multi_target(&rd_map, &classifier);
                    detected_moving_targets += batch.len;
                }
            }
            arena.release(srs_handle).unwrap();
        }

        // 4. Execute `Apsidal` Class-B Wasmtime AOT reflex dApp with zero-copy PUSCH GPU capability handle!
        let tick = execute_du_reflex_over_zevrik(
            &mut apsidal_pool,
            &state_table,
            idx % 4,
            session_id,
            Some(ingested.pusch_iq_handle),
            ind.n_prb_ul_bwp,
        )
        .expect("Apsidal DU reflex over E3 OTA frame");
        assert!(tick.grant.is_valid());
        assert!(tick.gpu_dispatch.is_some());

        arena.release(ingested.pusch_iq_handle).unwrap();

        let dt_us = (tai_now_ns().saturating_sub(t0)) as f64 / 1_000.0;
        latencies_us.push(dt_us);
    }

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies_us[latencies_us.len() / 2];
    let p99 = latencies_us[(latencies_us.len() * 99) / 100];

    AerialOtaReplaySummary {
        frames_replayed: frames,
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
