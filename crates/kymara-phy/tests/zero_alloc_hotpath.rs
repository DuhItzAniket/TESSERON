//! Runtime `#[global_allocator]` proof verifying `0` heap allocations across 10,000 consecutive
//! open-loop $\mu=2$ `KymaraPipeline` slots with dynamic per-slot profile switching (`LoS` <->
//! `NLoS` <-> `HighDoppler`), pre-DMA `Kovara` ISAC taps, out-of-order bitmask harvesting,
//! LUT-accelerated FP16 RBIR SINR estimation, HARQ-IR soft combining, and `ZevrikStateTable` updates.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use kymara_phy::{
    publish_completed_slot_to_zevrik, warmup_rbir_lut, HarqProcessBank, KymaraEngineBank,
    KymaraPipeline, KymaraPipelineConfig, KymaraProfileId, KymaraSlotPool, OfdmGridShape,
    SampleDtype, F16,
};
use zevrik_fabric::{tai_now_ns, ZevrikArena, ZevrikStateTable};

struct CountingAllocator;

thread_local! {
    static ARMED_ON_THREAD: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn is_armed() -> bool {
    ARMED_ON_THREAD.try_with(|c| c.get()).unwrap_or(false)
}

// SAFETY: Forwards directly to `std::alloc::System` while counting allocations on the armed RT test thread.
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
fn kymara_10k_slots_multi_profile_graph_rbir_harq_zero_allocations() {
    // 1. Pre-initialize all pools, LUTs, CUDA Graphs, and Zevrik tables once at startup.
    let _ = tai_now_ns();
    let _ = warmup_rbir_lut();

    let shape = OfdmGridShape::nr_pusch_compact();
    let pool = KymaraSlotPool::new_with_dtype(shape, SampleDtype::F16, 8).unwrap();
    let bank = KymaraEngineBank::build_mock_bank(shape, SampleDtype::F16).unwrap();
    let mut pipe = KymaraPipeline::new(
        &pool,
        &bank,
        KymaraPipelineConfig {
            num_streams: 4,
            use_cuda_graphs: true,
        },
    )
    .unwrap();

    let mut harq_bank = HarqProcessBank::new(shape.llr_element_count(), shape.bits_per_symbol);
    let state_table = ZevrikStateTable::new(64).unwrap();
    let arena = ZevrikArena::new(16, 16_384).unwrap();
    let sample_val = F16::from_f32(1.25);

    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for seq in 1..=10_000u64 {
        let profile = KymaraProfileId::from_u8_lossy((seq % 3) as u8);
        let session_id = (seq & 15) + 1;
        let now = Instant::now();
        let mut isac_tap = None;

        pipe.try_submit_open_loop(
            seq,
            profile,
            now,
            |pinned| {
                let iq = pinned.as_iq_f16_mut_slice();
                iq[0] = sample_val;
                iq[iq.len() - 1] = sample_val;
                if (seq & 3) == 0 {
                    isac_tap = pinned.tap_iq_into_zevrik(&arena, 0).unwrap();
                }
            },
            |done| {
                let harq_pid = (done.slot.seq() & 15) as u8;
                let is_new = (done.slot.seq() & 1) == 1;
                let _rep =
                    harq_bank.update_from_f16(harq_pid, is_new, done.slot.as_llr_f16_slice());
                let _ =
                    publish_completed_slot_to_zevrik(&done.slot, session_id, true, &state_table)
                        .unwrap();
            },
        )
        .unwrap();

        if let Some(h) = isac_tap {
            arena.release(h).unwrap();
        }
    }

    pipe.flush(|done| {
        let _ = publish_completed_slot_to_zevrik(&done.slot, 1, true, &state_table).unwrap();
    })
    .unwrap();

    ARMED_ON_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Expected 0 steady-state heap allocations across 10,000 Kymara slots, observed {allocs}"
    );
    assert_eq!(pipe.frames_completed(), 10_000);
    assert_eq!(pipe.frames_dropped(), 0);
}
