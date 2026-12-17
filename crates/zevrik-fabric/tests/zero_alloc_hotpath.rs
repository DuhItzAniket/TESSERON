//! Runtime `#[global_allocator]` proof asserting literally `0` heap allocations across 50,000
//! consecutive `zevrik-fabric` hot-path cycles (seqlock publish/read, slab acquire/freeze/read/release,
//! `ApsidalReflexGrant` fallback/CRC, and `OktaraTileHeader` + TMR-FEC bitmask encode/decode).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use zevrik_fabric::{
    decode_protected_tile_mask, encode_protected_tile_mask, tai_now_ns, ApsidalReflexGrant,
    OktaraTileHeader, PayloadKind, ZevrikArena, ZevrikSlotHandle, ZevrikStateTable,
    TTA_CLEAR_LOS_MS,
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
fn zevrik_hot_path_performs_zero_heap_allocations_across_50k_ttis() {
    // 1. Pre-allocate steady-state structures and warm monotonic clock before arming allocator.
    let _ = tai_now_ns();
    let table = ZevrikStateTable::new(128).unwrap();
    let arena = ZevrikArena::new(32, 32_768).unwrap();

    let mut mask_wire = [0u8; 28];
    let mut recovered_mask = [0u8; 8];
    let raw_mask = [0xAAu8, 0x55, 0xF0, 0x0F, 0xCC, 0x33, 0x81, 0x18];

    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    const TTIS: u64 = if cfg!(miri) { 32 } else { 50_000 };
    for tti in 1..=TTIS {
        let session_id = (tti & 63) + 1;

        // A. Atomic 64B seqlock upsert & wait-free read
        table
            .upsert_with(session_id, |prev| {
                let mut st = prev.unwrap_or_default();
                st.slot_id = tti;
                st.rbir_sinr_centidb = 1125;
                st.tta_blockage_ms = if (tti & 7) == 0 { 9 } else { TTA_CLEAR_LOS_MS };
                st.p_nlos_q15 = if (tti & 7) == 0 { 25_000 } else { 1_000 };
                st.next_tbs_bytes = 16_384;
                st.tai_timestamp_ns = tai_now_ns();
                st
            })
            .unwrap();

        let (snapshot, _) = table.read_session(session_id).unwrap();

        // B. Apsidal 32B reflex grant construction, byte roundtrip, and CRC-16 check
        let grant = ApsidalReflexGrant::safe_fallback(&snapshot);
        let grant_bytes = grant.to_le_bytes();
        let parsed_grant = ApsidalReflexGrant::from_le_bytes(&grant_bytes);
        assert!(parsed_grant.is_valid());

        // C. ZevrikArena zero-copy multi-cacheline (256 B) slab acquire -> Wasm register pass -> read guard -> recycle
        let mut lease = arena.try_acquire().unwrap();
        lease.as_mut_slice()[..32].copy_from_slice(&grant_bytes);
        lease.as_mut_slice()[224..256].copy_from_slice(&grant_bytes);
        let handle = lease.freeze(256, PayloadKind::SemanticTensor, 1).unwrap();
        let (r0, r1) = handle.to_wasm_regs();
        let guest_handle = ZevrikSlotHandle::from_wasm_regs(r0, r1);
        {
            let guard = arena.read_frozen(guest_handle).unwrap();
            assert_eq!(guard.len(), 256);
            assert_eq!(&guard[224..256], &grant_bytes);
        }
        arena.release(guest_handle).unwrap();

        // D. Oktara 24B MTU tile header + TMR-FEC bitmask encode/decode
        let tile_hdr = OktaraTileHeader {
            flags: 1,
            dtype: 1,
            session_id,
            frame_seq: tti as u32,
            task_id: 1,
            tile_idx: 0,
            num_tiles: 4,
            chan_start: 0,
            chan_count: 64,
        };
        let hdr_bytes = tile_hdr.encode();
        let decoded_hdr = OktaraTileHeader::decode(&hdr_bytes).unwrap();
        assert_eq!(decoded_hdr.chan_count, 64);

        let n = encode_protected_tile_mask(&raw_mask, 0x3800, &mut mask_wire).unwrap();
        let (bn, _) =
            decode_protected_tile_mask(&mask_wire[..n], raw_mask.len(), &mut recovered_mask)
                .unwrap();
        assert_eq!(bn, 0x3800);
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let total_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        total_allocs, 0,
        "Expected 0 hot-path heap allocations across 50,000 TTIs, observed {total_allocs}"
    );
}
