//! Runtime `#[global_allocator]` proof asserting literally `0` heap allocations across 50
//! consecutive 4-cell 3D ISAC CPIs (`6,400` CIR echoes + `200` `NeuralMTI` 2D FFTs + `200`
//! integral-image sub-bin 2D CA-CFAR & `DopplerNetV2` passes + `50` 3D Gauss-Newton tracker
//! epochs + `50` 3D Fresnel blockage forecasts + `50` `ZevrikStateTable` updates).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use kovara_sdf::{
    default_munich_4cell_3d_anchors, predict_3d_fresnel_blockage, publish_kovara_spatial_to_zevrik,
    Cfar2dConfig, Cfar2dSubBinDetector, CommFastFrame, Complex32, DelayDopplerMap, DopplerNetV2,
    IsacRadioProfile, KovaraIngressFrame, KovaraMultiTargetTracker, NeuralMtiRangeDopplerDsp,
    SensingCirEcho, WaitFreeIsacSplitter, NUM_DOPPLER_BINS, NUM_RANGE_BINS,
};
use zevrik_fabric::{tai_now_ns, ZevrikSlotHandle, ZevrikStateTable};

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
fn kovara_50_cpis_4cell_full_3d_pipeline_performs_zero_heap_allocations() {
    let _ = tai_now_ns();
    let radio = IsacRadioProfile::fr2_28ghz_400mhz();
    let anchors = default_munich_4cell_3d_anchors();

    let splitter = WaitFreeIsacSplitter::new(64, 64);
    let mut dsps = [
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
        NeuralMtiRangeDopplerDsp::new(radio),
    ];
    let mut maps = [DelayDopplerMap::default(); 4];
    let mut cfar = Cfar2dSubBinDetector::new(Cfar2dConfig::default());
    let classifier = DopplerNetV2::new_physics_calibrated();
    let mut tracker = KovaraMultiTargetTracker::new(
        &anchors,
        radio.range_resolution_m(),
        (NUM_DOPPLER_BINS as f32) * radio.symbol_interval_s,
    );
    let state_table = ZevrikStateTable::new(32).unwrap();

    let mut taps = [Complex32::new(0.02, -0.01); NUM_RANGE_BINS];
    taps[10] = Complex32::new(12.0, -4.0); // Static clutter

    let dummy_handle = ZevrikSlotHandle {
        slot_idx: 0,
        generation: 1,
        len_bytes: 16_384,
        payload_kind: 4,
        flags: 0,
    };

    ARMED_ON_THREAD.with(|c| c.set(false));
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED_ON_THREAD.with(|c| c.set(true));

    for cpi in 0..50u32 {
        for sym in 0..NUM_DOPPLER_BINS {
            let phase = (sym as f32) * 0.45;
            let (s, c) = phase.sin_cos();
            taps[24] = Complex32::new(2.5 * c, 2.5 * s);

            for cell in 0..4usize {
                let echo = SensingCirEcho {
                    frame_seq: u64::from(cpi) * 128 + (sym as u64) * 4 + (cell as u64),
                    t_ingress_ns: tai_now_ns(),
                    cpi_idx: cpi,
                    cell_id: cell as u16,
                    symbol_idx: sym as u16,
                    cir_taps: taps,
                };
                splitter.ingest(&KovaraIngressFrame::SensingEcho(echo));
                if let Some(rx_echo) = splitter.try_pop_sensing() {
                    let _ = dsps[cell].ingest_echo(&rx_echo, &mut maps[cell]);
                }
            }
        }

        // Route 4 interleaved zero-copy capability comm frames per CPI
        for k in 0..4u64 {
            splitter.ingest(&KovaraIngressFrame::Communication(CommFastFrame {
                frame_seq: u64::from(cpi) * 4 + k,
                t_ingress_ns: tai_now_ns(),
                handle: dummy_handle,
                cell_id: 0,
                slice_5qi: 82,
            }));
            let _ = splitter.try_pop_comm().unwrap();
        }

        let b0 = cfar.detect_multi_target(&maps[0], &classifier);
        let b1 = cfar.detect_multi_target(&maps[1], &classifier);
        let b2 = cfar.detect_multi_target(&maps[2], &classifier);
        let b3 = cfar.detect_multi_target(&maps[3], &classifier);
        let obs = [b0.as_slice(), b1.as_slice(), b2.as_slice(), b3.as_slice()];

        let fused = tracker.fuse_and_track_epoch(cpi, &obs);
        let forecast = predict_3d_fresnel_blockage(
            [0.0, 5.0, 4.0],
            [20.0, 5.0, 1.4],
            None,
            fused.as_slice(),
            &radio,
            0.250,
        );
        publish_kovara_spatial_to_zevrik(1, [20.0, 5.0, 1.4], 3.0, &radio, &forecast, &state_table)
            .unwrap();
    }

    ARMED_ON_THREAD.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations across 50 4-cell 3D ISAC CPIs, observed {allocs}"
    );
}
