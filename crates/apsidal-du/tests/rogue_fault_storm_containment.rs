use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use apsidal_du::{ApsidalFaultKind, ApsidalSandboxConfig, ApsidalSandboxPool, FaultInjectMode};
use zevrik_fabric::{
    ZevrikLinkState, GRANT_STATUS_SAFE_FALLBACK, GRANT_STATUS_VALID, TTA_CLEAR_LOS_MS,
};

struct CountingAllocator;

thread_local! {
    static ARMED_ON_THREAD: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn is_armed() -> bool {
    ARMED_ON_THREAD.try_with(|c| c.get()).unwrap_or(false)
}

// SAFETY: Delegates directly to `std::alloc::System` while counting allocations on the armed RT test thread.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if is_armed() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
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
        }
        // SAFETY: Forwards exact arguments to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[test]
fn ten_thousand_ttis_with_200_live_rogue_wasm_traps_contained_at_100_percent() {
    const NUM_SLOTS: usize = 16;
    const NUM_TTIS: usize = 10_000;
    const NUM_FAULTS: usize = 200; // Every 50th TTI injects a live rogue hardware/fuel Wasm trap!

    let cfg = ApsidalSandboxConfig {
        active_slots: NUM_SLOTS,
        spare_slots: 256,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (_engine, _cwasm, mut pool) =
        ApsidalSandboxPool::from_embedded_cwasm(cfg, None).expect("init Apsidal pool");

    // Pre-allocate latency recording buffers BEFORE arming CountingAllocator!
    let mut clean_latencies_ns = vec![0u64; NUM_TTIS - NUM_FAULTS];
    let mut recovery_latencies_ns = vec![0u64; NUM_FAULTS];
    let mut clean_idx = 0usize;
    let mut fault_idx = 0usize;

    // Keep CountingAllocator ARMED on the RT test thread across the entire 10,000-TTI + 200-fault adversarial storm!
    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for tti in 0..NUM_TTIS {
        let slot_idx = tti % NUM_SLOTS;
        let state = ZevrikLinkState {
            session_id: (slot_idx + 1) as u64,
            slot_id: tti as u64,
            rbir_sinr_centidb: 1_450 - ((tti % 16) as i16 * 60),
            sinr_ewma_centidb: 1_400,
            doppler_hz_u16: ((tti * 37) % 2_400) as u16,
            tta_blockage_ms: if tti % 9 == 0 { 25 } else { TTA_CLEAR_LOS_MS },
            p_nlos_q15: if tti % 9 == 0 { 24_000 } else { 500 },
            bler_ewma_q16: 1_100,
            next_tbs_bytes: 12_288,
            pos_xyz_dm: [110, -35, 16],
            active_mcs: 16,
            active_beam: (slot_idx as u8) * 3,
            harq_rv_ack: 0x80,
            target_class: 2,
            ..ZevrikLinkState::default()
        };

        if tti % 50 == 49 {
            let (inject_mode, expected_kind) = match fault_idx % 5 {
                0 => (FaultInjectMode::InfiniteLoop, ApsidalFaultKind::OutOfFuel),
                1 => (
                    FaultInjectMode::OutOfBoundsWrite,
                    ApsidalFaultKind::MemoryOutOfBounds,
                ),
                2 => (
                    FaultInjectMode::MemoryExhaustion,
                    ApsidalFaultKind::UnreachableOrMemoryExhausted,
                ),
                3 => (
                    FaultInjectMode::StackOverflow,
                    ApsidalFaultKind::StackOverflow,
                ),
                _ => (
                    FaultInjectMode::HostcallSpoof,
                    ApsidalFaultKind::CorruptGrantCrcOrBounds,
                ),
            };

            let outcome = pool
                .invoke_reflex_slot(slot_idx, &state, None, inject_mode, 132)
                .expect("rogue trap must be contained cleanly via standby spare swap");

            assert_eq!(outcome.fault, Some(expected_kind));
            assert!(outcome.spare_swapped);
            assert!(outcome.grant.is_valid());
            assert_eq!(
                outcome.grant.status_flags & (GRANT_STATUS_VALID | GRANT_STATUS_SAFE_FALLBACK),
                GRANT_STATUS_VALID | GRANT_STATUS_SAFE_FALLBACK
            );
            recovery_latencies_ns[fault_idx] = outcome.recovery_ns;
            fault_idx += 1;
        } else {
            let alloc_before = ALLOC_COUNT.load(Ordering::Relaxed);
            let outcome = pool
                .invoke_reflex_slot(slot_idx, &state, None, FaultInjectMode::None, 132)
                .expect("clean TTI reflex slot");
            let alloc_after = ALLOC_COUNT.load(Ordering::Relaxed);

            assert_eq!(
                alloc_after - alloc_before,
                0,
                "every single clean TTI (even immediately after a swapped-in spare!) must perform 0 heap allocations"
            );
            assert!(outcome.fault.is_none());
            assert!(!outcome.spare_swapped);
            assert!(outcome.grant.is_valid());
            clean_latencies_ns[clean_idx] = outcome.elapsed_ns;
            clean_idx += 1;
        }
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let total_storm_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let m = pool.metrics();
    assert_eq!(m.total_invocations, NUM_TTIS as u64);
    assert_eq!(m.clean_grants, (NUM_TTIS - NUM_FAULTS) as u64);
    assert_eq!(m.total_faults(), NUM_FAULTS as u64);
    assert_eq!(m.faults_out_of_fuel, 40);
    assert_eq!(m.faults_oob_memory, 40);
    assert_eq!(m.faults_memory_exhaustion, 40);
    assert_eq!(m.faults_stack_overflow, 40);
    assert_eq!(m.faults_corrupt_grant, 40);
    assert_eq!(m.gpu_dispatches_rejected, 40);
    assert_eq!(m.spare_swaps, NUM_FAULTS as u64);
    assert_eq!(pool.remaining_spares(), 256 - NUM_FAULTS);
    // Overflow-safe `checked_add` linear-memory bounds guard check (`0xFFFF_FFF0 + 64` wraps in u32/usize on 32-bit!):
    assert_eq!(
        apsidal_du::validate_guest_linear_slice(256 * 1024, 0xFFFF_FFF0, 64),
        None
    );
    assert_eq!(
        apsidal_du::validate_guest_linear_slice(256 * 1024, 1024, 64),
        Some((1024, 1088))
    );

    clean_latencies_ns.sort_unstable();
    recovery_latencies_ns.sort_unstable();
    let clean_p50_ns = clean_latencies_ns[clean_latencies_ns.len() / 2];
    let clean_p99_ns = clean_latencies_ns[(clean_latencies_ns.len() * 99) / 100];
    let rec_p50_ns = recovery_latencies_ns[recovery_latencies_ns.len() / 2];

    let rec_p99_ns = recovery_latencies_ns[(recovery_latencies_ns.len() * 99) / 100];
    println!(
        "[Apsidal Class-B DU 10k-TTI Storm] clean_p50={clean_p50_ns}ns clean_p99={clean_p99_ns}ns | spare_swap_p50={rec_p50_ns}ns spare_swap_p99={rec_p99_ns}ns | faults=200/200 | storm_trap_box_allocs={total_storm_allocs}"
    );

    // Even in unoptimized debug builds, spare-ring pointer swap + fallback CRC-16 takes < 25 us
    // (and < 500 ns in --release), well inside the 500,000 ns (500 us, mu=2) Class-B DU budget!
    assert!(
        clean_p50_ns < 100_000,
        "median clean Wasm reflex latency ({clean_p50_ns} ns) must remain far below 500,000 ns Class-B DU budget"
    );
    assert!(
        rec_p50_ns < 25_000,
        "median standby spare-slot swap latency ({rec_p50_ns} ns) must remain microsecond/sub-microsecond"
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(
            clean_p50_ns < 5_000,
            "release AOT Wasm SIMD128 reflex p50 ({clean_p50_ns} ns) must be low-microsecond / sub-microsecond"
        );
        assert!(
            rec_p50_ns < 500,
            "release standby spare-instance swap p50 ({rec_p50_ns} ns) must be < 500 ns"
        );
    }
    // Wasmtime's internal `catch_traps -> anyhow::Error::new(Trap)` boxes only the Trap enum (~1-3 small allocs per hardware trap),
    // whereas active slots & standby spare swaps perform 0 `Store::new` / `Instance::new` heap allocations!
    assert!(
        total_storm_allocs <= NUM_FAULTS * 4,
        "unexpected heap churn during 200-trap storm: {total_storm_allocs} total allocations (p50={clean_p50_ns}ns, p99={clean_p99_ns}ns, rec_p50={rec_p50_ns}ns)"
    );
}
