use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use oktara_upf::{
    f32_to_f16_bits, prune_and_tile_from_zevrik_arena, reconstruct_tensor_from_tiles,
    warm_fp16_lut, OktaraScratchWorkspace, OktaraTaskRegistry, TensorShape,
    OKTARA_QUIC_1400_SAFE_TILE_BYTES, TASK_SPLIT_RESNET18,
};
use zevrik_fabric::{PayloadKind, ZevrikArena, ZevrikStateTable, TTA_CLEAR_LOS_MS};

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

// SAFETY: Thin wrapper delegating directly to `std::alloc::System` while counting armed RT thread heap allocations.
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

#[test]
fn five_thousand_32kib_frames_prune_tile_fec_and_reconstruct_with_zero_heap_allocations() {
    let _ = warm_fp16_lut();
    let shape = TensorShape::split_resnet18_fp16(); // 32,768 B
    let registry = OktaraTaskRegistry::with_canonical_split_models();

    let arena = ZevrikArena::new(4, 64 * 1024).unwrap();
    let mut lease = arena.try_acquire().unwrap();
    for (i, pair) in lease.as_mut_slice()[..shape.total_bytes()]
        .chunks_exact_mut(2)
        .enumerate()
    {
        let v = (((i * 29) % 101) as f32 - 50.0) * 0.02;
        pair.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    let handle = lease
        .freeze(shape.total_bytes(), PayloadKind::SemanticTensor, 1)
        .unwrap();

    let table = ZevrikStateTable::new(16).unwrap();
    // Pre-register 3 sessions representing LoS Taylor (>=12 dB), L2 Magnitude (<12 dB), and Fresnel Pre-Blockage
    let configs = [
        (1u64, 2_100i16, TTA_CLEAR_LOS_MS, 200u16, 26_000u32),
        (2u64, 680i16, TTA_CLEAR_LOS_MS, 1_500u16, 11_000u32),
        (3u64, 1_600i16, 20u16, 27_000u16, 7_500u32),
    ];
    for &(sid, sinr, tta, pnlos, tbs) in &configs {
        table
            .upsert_with(sid, |prev| {
                let mut st = prev.unwrap_or_default();
                st.session_id = sid;
                st.slot_id = 1;
                st.rbir_sinr_centidb = sinr;
                st.sinr_ewma_centidb = sinr;
                st.tta_blockage_ms = tta;
                st.p_nlos_q15 = pnlos;
                st.next_tbs_bytes = tbs;
                st
            })
            .unwrap();
    }

    let mut workspace = OktaraScratchWorkspace::new();
    let mut recon_buf = vec![0u8; shape.total_bytes()];

    // Arm CountingAllocator across 5,000 full 32 KiB prune -> MTU-tile -> TMR-FEC -> POPCNT+BN reconstructions!
    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for frame_seq in 0..5_000u32 {
        let session_id = ((frame_seq % 3) + 1) as u64;
        let summary = prune_and_tile_from_zevrik_arena(
            &arena,
            &table,
            handle,
            shape,
            session_id,
            frame_seq,
            TASK_SPLIT_RESNET18,
            None,
            Some(&registry),
            OKTARA_QUIC_1400_SAFE_TILE_BYTES,
            &mut workspace,
        )
        .unwrap();

        let k = workspace.num_tiles();
        let report = reconstruct_tensor_from_tiles(
            (0..k).map(|idx| workspace.tile_bytes(idx)),
            shape,
            TASK_SPLIT_RESNET18,
            Some(&registry),
            true,
            &mut recon_buf,
        )
        .unwrap();

        assert!(report.complete_frame);
        assert_eq!(report.channels_reconstructed, summary.retained_channels);
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Oktara 5,000-frame (160 MiB) TBS-atomic prune + MTU tile + TMR-FEC + POPCNT+BN hot path must perform 0 heap allocations (got {allocs} allocs, {bytes} B)"
    );
    assert_eq!(bytes, 0);
}
