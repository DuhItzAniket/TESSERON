//! Integration, Miri data-race-free concurrency, `.e3trace` binary OTA roundtrip, and
//! `CountingAllocator` zero-allocation proofs for `zevrik-e3` (`SharedMemoryHeader v1.1.0`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use zevrik_e3::{
    read_e3_ota_trace, write_e3_ota_trace, E3Error, E3OtaTraceFrame, E3PoolConfig, E3RanBufferPool,
    E3_SHM_MAGIC, E3_SHM_VERSION_V1_1_0,
};
use zevrik_fabric::{ZevrikArena, ZevrikStateTable};

struct CountingAllocator;

thread_local! {
    static ARMED_ON_THREAD: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn is_armed() -> bool {
    ARMED_ON_THREAD.try_with(|c| c.get()).unwrap_or(false)
}

// SAFETY: Forwards all allocations directly to `std::alloc::System` while counting armed RT thread allocations.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if is_armed() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded verbatim to standard `System` allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded verbatim to standard `System` allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if is_armed() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded verbatim to standard `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn e3_shm_v110_cross_attach_overwrite_detection_and_10k_zero_alloc() {
    let cfg = E3PoolConfig::compact_mu2();
    let table = ZevrikStateTable::new(64).unwrap();
    let arena = ZevrikArena::new(32, 16_384).unwrap();

    #[cfg(all(unix, not(miri)))]
    let (producer_pool, consumer_pool, shm_path) = {
        let p = std::env::temp_dir().join(format!(
            "tesseron_e3_ran_buffers_{}.shm",
            std::process::id()
        ));
        let prod = E3RanBufferPool::open_or_create_shm(&p, cfg, true).unwrap();
        let cons = E3RanBufferPool::open_or_create_shm(&p, cfg, false).unwrap();
        (prod, cons, Some(p))
    };

    #[cfg(any(not(unix), miri))]
    let (producer_pool, consumer_pool, shm_path): (_, _, Option<std::path::PathBuf>) = {
        let prod = Arc::new(E3RanBufferPool::new_in_memory(cfg).unwrap());
        let cons = Arc::clone(&prod);
        (prod, cons, None)
    };

    assert!(producer_pool.header().is_ready());
    assert_eq!(producer_pool.header().magic_bytes(), E3_SHM_MAGIC);
    assert_eq!(consumer_pool.header().version(), E3_SHM_VERSION_V1_1_0);

    // Pre-populate Kovara 3D spatial track in `ZevrikStateTable` for session 7 to prove E3 PHY
    // ingestion merges SINR without clobbering 3D ISAC coordinates or Fresnel TTA!
    table
        .upsert_with(7, |prev| {
            let mut st = prev.unwrap_or_default();
            st.pos_xyz_dm = [150, -90, 215];
            st.tta_blockage_ms = 11;
            st.p_nlos_q15 = 24_000;
            st
        })
        .unwrap();

    let pusch_sample = [0x5Au8; 4_096];
    let dmrs_sample = [0x33u8; 512];
    let srs_sample = [0xC7u8; 512];

    // 1. Verify Producer Rule wrap-around lap detection (stale indication cleanly rejected with 0 leaked slabs).
    let stale_ind = producer_pool
        .publish_slot(
            1,
            7,
            0,
            0x1234,
            6,
            1650,
            420,
            1,
            14,
            &pusch_sample,
            &dmrs_sample,
            &srs_sample,
        )
        .unwrap();

    for s in 2..=(u64::from(cfg.ring_rows) + 1) {
        let _ = producer_pool
            .publish_slot(
                s,
                7,
                0,
                0x1234,
                6,
                1650,
                420,
                1,
                14,
                &pusch_sample,
                &dmrs_sample,
                &srs_sample,
            )
            .unwrap();
    }

    assert_eq!(
        consumer_pool.ingest_into_zevrik(&stale_ind, &table, &arena),
        Err(E3Error::RowOverwrittenDuringRead)
    );
    assert_eq!(arena.available(), 32, "failed ingest must leak zero slabs");

    // 2. Arm CountingAllocator and verify live E3 slot ingestions execute with 0 heap allocations!
    const SLOTS: u64 = if cfg!(miri) { 16 } else { 10_000 };
    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for slot in 100..(100 + SLOTS) {
        let ind = producer_pool
            .publish_slot(
                slot,
                7,
                1,
                0x1234,
                6,
                1420,
                380,
                1,
                16,
                &pusch_sample,
                &dmrs_sample,
                &srs_sample,
            )
            .unwrap();

        let outcome = consumer_pool
            .ingest_into_zevrik(&ind, &table, &arena)
            .unwrap();

        {
            let iq_guard = arena.read_frozen(outcome.pusch_iq_handle).unwrap();
            assert_eq!(iq_guard.len(), pusch_sample.len());
            assert_eq!(iq_guard[0], 0x5A);
            assert_eq!(iq_guard[pusch_sample.len() - 1], 0x5A);
        }
        arena.release(outcome.pusch_iq_handle).unwrap();

        let echo_handle = outcome.isac_echo_handle.unwrap();
        {
            let echo_guard = arena.read_frozen(echo_handle).unwrap();
            assert_eq!(echo_guard.len(), srs_sample.len());
            assert_eq!(echo_guard[0], 0xC7);
        }
        arena.release(echo_handle).unwrap();
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations across {SLOTS} E3 slot ingestions, observed {allocs}"
    );

    let (merged, _) = table.read_session(7).unwrap();
    assert_eq!(merged.slot_id, 100 + SLOTS - 1);
    assert_eq!(merged.rbir_sinr_centidb, 1420);
    assert_eq!(merged.pos_xyz_dm, [150, -90, 215]);
    assert_eq!(merged.tta_blockage_ms, 11);
    assert_eq!(merged.p_nlos_q15, 24_000);

    if let Some(p) = shm_path {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn concurrent_producer_lap_overwrite_has_zero_data_race_ub_under_miri() {
    // Small 2-row ring deliberately forces frequent concurrent producer/consumer lap collisions.
    let mut cfg = E3PoolConfig::compact_mu2();
    cfg.ring_rows = 2;
    cfg.pusch_iq_row_bytes = 256;
    cfg.dmrs_hest_row_bytes = 64;
    cfg.srs_iq_row_bytes = 64;
    cfg.pdu_row_bytes = 64;

    let pool = Arc::new(E3RanBufferPool::new_in_memory(cfg).unwrap());
    let table = Arc::new(ZevrikStateTable::new(16).unwrap());
    let arena = Arc::new(ZevrikArena::new(16, 512).unwrap());
    let stop = Arc::new(AtomicBool::new(false));

    let first_ind = pool
        .publish_slot(
            1,
            3,
            0,
            0x2201,
            6,
            1500,
            250,
            0x80,
            12,
            &[0x11u8; 133], // Intentionally non-multiple-of-8 length to test tail word atomic copy!
            &[0x22u8; 32],
            &[0x33u8; 29],
        )
        .unwrap();

    let p_cons = Arc::clone(&pool);
    let t_cons = Arc::clone(&table);
    let a_cons = Arc::clone(&arena);
    let s_cons = Arc::clone(&stop);
    let consumer = thread::spawn(move || {
        while !s_cons.load(Ordering::Acquire) {
            match p_cons.ingest_into_zevrik(&first_ind, &t_cons, &a_cons) {
                Ok(out) => {
                    let g = a_cons.read_frozen(out.pusch_iq_handle).unwrap();
                    // If accepted, every single byte MUST match `0x11` (zero torn writes!).
                    assert!(g.iter().all(|&b| b == 0x11));
                    drop(g);
                    a_cons.release(out.pusch_iq_handle).unwrap();
                    if let Some(sh) = out.isac_echo_handle {
                        a_cons.release(sh).unwrap();
                    }
                }
                Err(E3Error::RowOverwrittenDuringRead) => {}
                Err(other) => panic!("unexpected E3 error: {other:?}"),
            }
            thread::yield_now();
        }
    });

    let laps: u64 = if cfg!(miri) { 12 } else { 2_000 };
    for s in 2..=(laps + 1) {
        let fill = ((s & 0xFE) as u8) | 0x01;
        let _ = pool
            .publish_slot(
                s,
                3,
                0,
                0x2201,
                6,
                1500,
                250,
                0x80,
                12,
                &[fill; 133],
                &[0x44u8; 32],
                &[0x55u8; 29],
            )
            .unwrap();
    }

    stop.store(true, Ordering::Release);
    consumer.join().unwrap();
    assert_eq!(arena.available(), 16);
}

#[test]
fn binary_e3trace_file_roundtrip_preserves_exact_iq_and_metadata() {
    let frames = vec![
        E3OtaTraceFrame {
            slot_id: 10,
            session_id: 0x99,
            cell_id: 0,
            ue_rnti: 0x4401,
            n_prb_ul_bwp: 66,
            rb_snr_centidb: 1840,
            doppler_hz_u16: 620,
            harq_rv_ack: 0x80,
            active_mcs: 17,
            pusch_iq: vec![0xA5; 128],
            dmrs_hest: vec![0x5A; 32],
            srs_iq: vec![0x3C; 64],
        },
        E3OtaTraceFrame {
            slot_id: 11,
            session_id: 0x99,
            cell_id: 1,
            ue_rnti: 0x4401,
            n_prb_ul_bwp: 132,
            rb_snr_centidb: 910,
            doppler_hz_u16: 1120,
            harq_rv_ack: 0x01,
            active_mcs: 9,
            pusch_iq: vec![0x7E; 96],
            dmrs_hest: vec![],
            srs_iq: vec![0xE7; 64],
        },
    ];
    let mut buf = Vec::new();
    write_e3_ota_trace(&mut buf, &frames).unwrap();
    let decoded = read_e3_ota_trace(&buf[..]).unwrap();
    assert_eq!(decoded, frames);
}
