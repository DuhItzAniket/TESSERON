use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use apsidal_du::{ApsidalEngine, ApsidalSandboxConfig, EMBEDDED_REFLEX_DAPP_WASM};
use collima_twin::{
    CollimaHotSwapManager, CollimaResidualCollector, CollimaTwinBundle, EmMaterialParams,
    HarqResidualSample, SpatialPathResidualSample,
};
use kymara_phy::{KymaraEngineBank, OfdmGridShape, SampleDtype};
use zevrik_fabric::tai_now_ns;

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

// SAFETY: Delegates directly to `std::alloc::System` while counting armed RT thread heap allocations.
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
fn hundred_thousand_rcu_bundle_loads_and_residual_pushes_allocate_zero_bytes() {
    let shape = OfdmGridShape::nr_pusch_compact();
    let engine = ApsidalEngine::new(ApsidalSandboxConfig::default()).unwrap();
    let kymara_bank = KymaraEngineBank::build_mock_bank(shape, SampleDtype::F16).unwrap();
    let cwasm = engine.precompile_embedded_reflex_cwasm().unwrap();
    let apsidal_module = engine.compile_wasm(EMBEDDED_REFLEX_DAPP_WASM).unwrap();

    let manager = CollimaHotSwapManager::new(CollimaTwinBundle {
        generation_id: 1,
        calibrated_at_tai_ns: tai_now_ns(),
        kymara_bank,
        apsidal_module,
        cwasm_bytes: cwasm.into_boxed_slice(),
        calibrated_nlos_beam_offset: 11,
        calibrated_nlos_gain_centidb: 380,
        em_materials: EmMaterialParams::uncalibrated_nominal_munich(),
    });
    let collector = CollimaResidualCollector::new(512);

    let harq_sample = HarqResidualSample {
        slot_id: 1,
        session_id: 99,
        profile_id: 1,
        active_beam: 11,
        active_mcs: 16,
        is_nlos_occlusion: true,
        post_combine_sinr_centidb: 1_240,
        corrected_initial_bit_errors: 18,
        total_coded_bits: 1_024,
    };
    let spatial_sample = SpatialPathResidualSample {
        slot_id: 1,
        material: 0,
        incidence_angle_rad: 0.58,
        measured_refl_db: -4.8,
        measured_phase_rad: 3.01,
        measured_optimal_beam_offset: 11,
    };

    // Arm CountingAllocator across 100,000 RT RCU bundle loads + residual collector pushes!
    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for slot in 0..100_000u64 {
        let (gen, bundle) = manager.acquire_active_bundle();
        assert_eq!(gen, 1);
        assert_eq!(bundle.calibrated_nlos_beam_offset, 11);

        if slot % 16 == 0 {
            let _ = collector.try_push_harq(harq_sample);
            let _ = collector.try_push_spatial(spatial_sample);
        }
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Collima 100,000-slot RT RCU load + residual push path must perform 0 heap allocations (got {allocs} allocs, {bytes} B)"
    );
    assert_eq!(bytes, 0);
}
