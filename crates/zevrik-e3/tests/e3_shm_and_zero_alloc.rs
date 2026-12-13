//! Integration and `CountingAllocator` zero-allocation proofs for `zevrik-e3`
//! (NVIDIA AI Aerial `SharedMemoryHeader v1.1.0` ring buffer + `Zevrik` cross-layer ingestion).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use zevrik_e3::{E3Error, E3PoolConfig, E3RanBufferPool, E3_SHM_MAGIC, E3_SHM_VERSION_V1_1_0};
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

    #[cfg(unix)]
    let (producer_pool, consumer_pool, shm_path) = {
        let p = std::env::temp_dir().join(format!(
            "tesseron_e3_ran_buffers_{}.shm",
            std::process::id()
        ));
        let prod = E3RanBufferPool::open_or_create_shm(&p, cfg, true).unwrap();
        let cons = E3RanBufferPool::open_or_create_shm(&p, cfg, false).unwrap();
        (prod, cons, Some(p))
    };

    #[cfg(not(unix))]
    let (producer_pool, consumer_pool, shm_path): (_, _, Option<std::path::PathBuf>) = {
        let prod = std::sync::Arc::new(E3RanBufferPool::new_in_memory(cfg).unwrap());
        let cons = std::sync::Arc::clone(&prod);
        (prod, cons, None)
    };

    assert_eq!(producer_pool.header().magic, E3_SHM_MAGIC);
    assert_eq!(consumer_pool.header().version_packed, E3_SHM_VERSION_V1_1_0);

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

    // 2. Arm CountingAllocator and verify 10,000 live E3 slot ingestions execute with 0 heap allocations!
    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for slot in 100..10_100u64 {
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
        "Expected 0 heap allocations across 10,000 E3 slot ingestions, observed {allocs}"
    );

    // Verify Kovara's 3D spatial track and Fresnel blockage forecast remained intact after 10,000 E3 updates!
    let (merged, _) = table.read_session(7).unwrap();
    assert_eq!(merged.slot_id, 10_099);
    assert_eq!(merged.rbir_sinr_centidb, 1420);
    assert_eq!(merged.pos_xyz_dm, [150, -90, 215]);
    assert_eq!(merged.tta_blockage_ms, 11);
    assert_eq!(merged.p_nlos_q15, 24_000);

    if let Some(p) = shm_path {
        let _ = std::fs::remove_file(p);
    }
}
