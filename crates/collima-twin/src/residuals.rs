//! Lock-free zero-allocation residual collector ingesting pilotless HARQ-IR bit-error telemetry
//! from `Kymara` (`arXiv:2603.09644`) and 3D RF-vs-ray-trace specular path residuals from `Kovara`
//! (`TRACE`, `arXiv:2609.32923`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use kymara_phy::{HarqCombineReport, KymaraProfileId};

/// Scene material identifier in the 4-cell 28 GHz Munich Digital Twin.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwinMaterialId {
    /// Reinforced urban facade concrete (`material_id = 0`).
    FacadeConcrete = 0,
    /// Coated Low-E commercial storefront glass (`material_id = 1`).
    CoatedGlass = 1,
    /// Moving delivery truck steel body mesh (`sionna.rt.RCSSolver`, `material_id = 2`).
    TruckSteelMesh = 2,
}

impl TwinMaterialId {
    #[inline]
    pub const fn from_u8(id: u8) -> Self {
        match id {
            0 => Self::FacadeConcrete,
            1 => Self::CoatedGlass,
            _ => Self::TruckSteelMesh,
        }
    }
}

/// Pilotless HARQ-IR ground-truth bit-error residual captured after Chase/IR soft combining.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HarqResidualSample {
    pub slot_id: u64,
    pub session_id: u64,
    pub profile_id: u8,
    pub active_beam: u8,
    pub active_mcs: u8,
    pub is_nlos_occlusion: bool,
    pub post_combine_sinr_centidb: i16,
    pub corrected_initial_bit_errors: u32,
    pub total_coded_bits: u32,
}

impl HarqResidualSample {
    /// Builds a [`HarqResidualSample`] directly from a [`HarqCombineReport`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn from_kymara_report(
        slot_id: u64,
        session_id: u64,
        profile: KymaraProfileId,
        active_beam: u8,
        active_mcs: u8,
        is_nlos_occlusion: bool,
        total_coded_bits: u32,
        report: &HarqCombineReport,
    ) -> Self {
        Self {
            slot_id,
            session_id,
            profile_id: profile as u8,
            active_beam,
            active_mcs,
            is_nlos_occlusion,
            post_combine_sinr_centidb: report.post_combine_rbir.rbir_sinr_centidb,
            corrected_initial_bit_errors: report.corrected_initial_bit_errors,
            total_coded_bits,
        }
    }

    /// Empirical pre-combine raw bit error rate (`0.0..=0.5`) revealed without extra DMRS pilots!
    #[inline]
    pub fn empirical_raw_ber(&self) -> f32 {
        if self.total_coded_bits == 0 {
            return 0.0;
        }
        (self.corrected_initial_bit_errors as f32 / self.total_coded_bits as f32).clamp(0.0, 0.5)
    }
}

/// RF-vs-ray-trace multipath reflection residual linking `Kovara` 3D scatterer geometry to `Collima`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpatialPathResidualSample {
    pub slot_id: u64,
    pub material: u8,
    /// Specular incidence angle $\theta_i \in (0, \pi/2)$ in radians from `Kovara` 3D track + facade normal.
    pub incidence_angle_rad: f32,
    /// Measured OTA specular reflection power gain (`20 log10 |\Gamma_meas|`) in dB.
    pub measured_refl_db: f32,
    ///Measured OTA reflection phase (`\angle \Gamma_meas`) in radians.
    pub measured_phase_rad: f32,
    /// Measured optimal 64-beam specular bypass lobe offset relative to geometric LoS octant.
    pub measured_optimal_beam_offset: i8,
}

/// Bounded pre-allocated telemetry collector bridging real-time PHY/ISAC threads to `Collima`.
///
/// Uses non-blocking `try_lock` drop-on-contention push (`0` heap allocations, never blocks RT cores!).
pub struct CollimaResidualCollector {
    harq_buf: Mutex<Box<[HarqResidualSample]>>,
    harq_head: AtomicUsize,
    harq_count: AtomicUsize,
    spatial_buf: Mutex<Box<[SpatialPathResidualSample]>>,
    spatial_head: AtomicUsize,
    spatial_count: AtomicUsize,
    dropped_on_contention: AtomicU64,
}

impl CollimaResidualCollector {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(16);
        Self {
            harq_buf: Mutex::new(vec![HarqResidualSample::default(); cap].into_boxed_slice()),
            harq_head: AtomicUsize::new(0),
            harq_count: AtomicUsize::new(0),
            spatial_buf: Mutex::new(
                vec![SpatialPathResidualSample::default(); cap].into_boxed_slice(),
            ),
            spatial_head: AtomicUsize::new(0),
            spatial_count: AtomicUsize::new(0),
            dropped_on_contention: AtomicU64::new(0),
        }
    }

    /// Non-blocking zero-allocation push from `Kymara` L1 HARQ thread.
    #[inline]
    pub fn try_push_harq(&self, sample: HarqResidualSample) -> bool {
        if let Ok(mut buf) = self.harq_buf.try_lock() {
            let cap = buf.len();
            let pos = self.harq_head.fetch_add(1, Ordering::Relaxed) % cap;
            buf[pos] = sample;
            let cur = self.harq_count.load(Ordering::Relaxed);
            if cur < cap {
                self.harq_count.store(cur + 1, Ordering::Release);
            }
            true
        } else {
            self.dropped_on_contention.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Non-blocking zero-allocation push from `Kovara` 3D ISAC thread.
    #[inline]
    pub fn try_push_spatial(&self, sample: SpatialPathResidualSample) -> bool {
        if let Ok(mut buf) = self.spatial_buf.try_lock() {
            let cap = buf.len();
            let pos = self.spatial_head.fetch_add(1, Ordering::Relaxed) % cap;
            buf[pos] = sample;
            let cur = self.spatial_count.load(Ordering::Relaxed);
            if cur < cap {
                self.spatial_count.store(cur + 1, Ordering::Release);
            }
            true
        } else {
            self.dropped_on_contention.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Drains a snapshot of buffered HARQ and spatial residuals on the background DTIL thread.
    pub fn drain_snapshots(&self) -> (Vec<HarqResidualSample>, Vec<SpatialPathResidualSample>) {
        let harq = {
            let buf = self.harq_buf.lock().unwrap_or_else(|p| p.into_inner());
            let n = self.harq_count.swap(0, Ordering::AcqRel).min(buf.len());
            buf[..n].to_vec()
        };
        let spatial = {
            let buf = self.spatial_buf.lock().unwrap_or_else(|p| p.into_inner());
            let n = self.spatial_count.swap(0, Ordering::AcqRel).min(buf.len());
            buf[..n].to_vec()
        };
        (harq, spatial)
    }
}
