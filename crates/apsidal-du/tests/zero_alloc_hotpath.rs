use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use apsidal_du::{
    execute_du_reflex_over_zevrik, ApsidalFaultKind, ApsidalSandboxConfig, ApsidalSandboxPool,
    FaultInjectMode,
};
use zevrik_fabric::{
    tai_now_ns, PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable, TTA_CLEAR_LOS_MS,
};

struct CountingAllocator;

thread_local! {
    static ARMED_ON_THREAD: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn is_armed() -> bool {
    ARMED_ON_THREAD.try_with(|c| c.get()).unwrap_or(false)
}

// SAFETY: Delegates directly to `std::alloc::System` while counting allocations on the armed RT test thread.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if is_armed() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwards exact `layout` to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwards exact `(ptr, layout)` to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if is_armed() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Forwards exact arguments to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn arm_alloc_counters() {
    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));
}

#[test]
fn ten_thousand_tti_zevrik_gpu_capability_and_spare_swap_ticks_allocate_zero_bytes() {
    const NUM_SLOTS: usize = 16;
    const NUM_SPARES: usize = 256;
    const WIDEBAND_273RB_IQ_BYTES: usize = 273 * 12 * 14 * 4 * 2 * 2; // 734,208 B

    let table = ZevrikStateTable::new(64).unwrap();
    for s in 1..=NUM_SLOTS as u64 {
        table
            .upsert_with(s, |prev| {
                let mut st = prev.unwrap_or_default();
                st.session_id = s;
                st.slot_id = 1;
                st.rbir_sinr_centidb = 1_650;
                st.sinr_ewma_centidb = 1_600;
                st.doppler_hz_u16 = 350;
                st.tta_blockage_ms = TTA_CLEAR_LOS_MS;
                st.p_nlos_q15 = 1_000;
                st.next_tbs_bytes = 16_384;
                st.pos_xyz_dm = [120, -45, 16];
                st.active_mcs = 18;
                st.active_beam = 7;
                st.harq_rv_ack = 0x80;
                st.target_class = 2;
                st
            })
            .unwrap();
    }

    let arena = Arc::new(ZevrikArena::new(8, 768 * 1024).unwrap());
    let mut live_lease = arena.try_acquire().unwrap();
    live_lease.as_mut_slice()[..WIDEBAND_273RB_IQ_BYTES].fill(0x5A);
    let live_cap = live_lease
        .freeze(WIDEBAND_273RB_IQ_BYTES, PayloadKind::OfdmIqGrid, 1)
        .unwrap();

    let mut temp_lease = arena.try_acquire().unwrap();
    temp_lease.as_mut_slice()[..1024].fill(0x11);
    let stale_cap = temp_lease.freeze(1024, PayloadKind::OfdmIqGrid, 0).unwrap();
    arena.release(stale_cap).unwrap();

    let cfg = ApsidalSandboxConfig {
        active_slots: NUM_SLOTS,
        spare_slots: NUM_SPARES,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (_engine, _cwasm, mut pool) =
        ApsidalSandboxPool::from_embedded_cwasm(cfg, Some(Arc::clone(&arena))).unwrap();

    let sample_state = ZevrikLinkState {
        session_id: 1,
        slot_id: 1,
        rbir_sinr_centidb: 900,
        sinr_ewma_centidb: 920,
        doppler_hz_u16: 600,
        tta_blockage_ms: 40,
        p_nlos_q15: 21_000,
        bler_ewma_q16: 1_500,
        next_tbs_bytes: 8_192,
        pos_xyz_dm: [90, 30, 15],
        active_mcs: 11,
        active_beam: 9,
        harq_rv_ack: 0x80,
        target_class: 2,
        ..ZevrikLinkState::default()
    };

    // Arm CountingAllocator across 10,000 live TTI ticks + 200 standby spare-ring fault swaps!
    arm_alloc_counters();

    for tti in 0..10_000usize {
        let slot_idx = tti % NUM_SLOTS;
        let session_id = (slot_idx + 1) as u64;

        // Every 50th TTI (200 times across 10,000 TTIs), execute the RT standby spare-instance swap
        // and fallback grant recovery path (`< 200 ns`, `0` heap allocations!).
        if tti % 50 == 49 {
            let fault_kind = match (tti / 50) % 4 {
                0 => ApsidalFaultKind::OutOfFuel,
                1 => ApsidalFaultKind::MemoryOutOfBounds,
                2 => ApsidalFaultKind::UnreachableOrMemoryExhausted,
                _ => ApsidalFaultKind::CorruptGrantCrcOrBounds,
            };
            let rec = pool
                .recover_slot_with_spare_and_fallback(
                    slot_idx,
                    &sample_state,
                    fault_kind,
                    tai_now_ns(),
                )
                .unwrap();
            assert!(rec.spare_swapped);
            assert!(rec.grant.is_valid());
        } else if tti % 4 == 1 {
            // Exercise stale-handle rejection over Wasm hostcall (`0` allocations!)
            let out = pool
                .invoke_reflex_slot(
                    slot_idx,
                    &sample_state,
                    Some(stale_cap),
                    FaultInjectMode::None,
                    273,
                )
                .unwrap();
            assert!(out.grant.is_valid());
            assert!(out.gpu_dispatch.is_none());
        } else {
            // Full Zevrik seqlock read -> Wasm SIMD128 reflex + 734 KiB GPU capability bridge -> Zevrik writeback
            let out = execute_du_reflex_over_zevrik(
                &mut pool,
                &table,
                slot_idx,
                session_id,
                Some(live_cap),
                273,
            )
            .unwrap();
            assert!(out.grant.is_valid());
            assert!(out.gpu_dispatch.is_some());
        }
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Apsidal steady-state 10,000-TTI SIMD + 734 KiB GPU capability + 200 spare-ring swaps must perform 0 heap allocations (observed {allocs} allocs, {bytes} B)"
    );
    assert_eq!(bytes, 0);
    assert_eq!(pool.metrics().spare_swaps, 200);
}
