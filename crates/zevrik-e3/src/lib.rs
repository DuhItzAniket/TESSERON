//! # `zevrik-e3`
//!
//! Zero-copy O-RAN E3 shared-memory data-plane adapter aligned with **NVIDIA AI Aerial (`ACAR 26-2` /
//! `e3agent-standalone` / `aerial-sample-apps v1.2.1`, `SharedMemoryHeader v1.1.0`)**.
//!
//! In NVIDIA's E3 dApp architecture, control/indication metadata arrives as compact slot descriptors
//! `(row_index, byte_lengths, UE/cell KPIs)` while bulk baseband arrays (`pusch_iq`, `dmrs_hest`,
//! `srs_iq`, `pdu_data`) reside in `/dev/shm/e3_ran_buffers`. `zevrik-e3` maps those ring rows
//! safely (in-memory for deterministic CI or over POSIX `mmap` for live `e3agent-standalone` /
//! Colab L4/A100 OTA replay), guards against ring wrap-around races via per-row sequence counters,
//! and ingests live PUSCH + ISAC echo slices into [`ZevrikArena`] and [`ZevrikStateTable`] with
//! **zero heap allocations**.

use std::cell::UnsafeCell;
use std::io;
use std::path::Path;
use std::sync::atomic::{fence, AtomicU64, Ordering};

#[cfg(unix)]
use zevrik_fabric::shm::ShmRegion;
use zevrik_fabric::{
    tai_now_ns, ArenaError, PayloadKind, SeqlockError, ZevrikArena, ZevrikLinkState,
    ZevrikSlotHandle, ZevrikStateTable, TTA_CLEAR_LOS_MS,
};

/// Magic signature at offset `0..8` of an E3 shared-memory buffer pool.
pub const E3_SHM_MAGIC: [u8; 8] = *b"NVE3SHM1";
/// Packed semantic version `v1.1.0` (`major=1, minor=1, patch=0`).
pub const E3_SHM_VERSION_V1_1_0: u32 = 0x0001_0100;

/// Configuration describing row strides for an E3 RAN shared-memory buffer ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct E3PoolConfig {
    /// Power-of-two number of slot rows in the circular E3 buffer (`e.g. 16` or `32`).
    pub ring_rows: u32,
    /// Number of active DU cells multiplexed (`1..=16`).
    pub num_cells: u16,
    /// Maximum uplink BWP PRB stride (`273` in standard 100 MHz Aerial E3 layout).
    pub max_prb_ul_bwp: u16,
    /// Fixed byte stride per row for post-FFT PUSCH I/Q (`e.g. 8,192` compact .. `751,104` 273 RB FP16).
    pub pusch_iq_row_bytes: u32,
    /// Fixed byte stride per row for DMRS / channel H-estimates.
    pub dmrs_hest_row_bytes: u32,
    /// Fixed byte stride per row for SRS / ISAC CIR sensing echoes.
    pub srs_iq_row_bytes: u32,
    /// Fixed byte stride per row for decoded MAC/PUSCH PDU bytes.
    pub pdu_row_bytes: u32,
}

impl E3PoolConfig {
    /// Compact 6 RB FP16 + 64-tap complex32 ISAC profile suitable for fast CI & $\mu=2$ (`250 µs`) loops.
    pub const fn compact_mu2() -> Self {
        Self {
            ring_rows: 16,
            num_cells: 4,
            max_prb_ul_bwp: 6,
            pusch_iq_row_bytes: 8_192,
            dmrs_hest_row_bytes: 2_048,
            srs_iq_row_bytes: 512,
            pdu_row_bytes: 4_096,
        }
    }

    /// Wideband 51 RB (20 MHz, 4 RX FP16) profile for $\mu=1$ (`500 µs`) 5G/6G evaluation.
    pub const fn wideband_51rb_mu1() -> Self {
        Self {
            ring_rows: 16,
            num_cells: 4,
            max_prb_ul_bwp: 51,
            pusch_iq_row_bytes: 139_264,
            dmrs_hest_row_bytes: 19_872,
            srs_iq_row_bytes: 2_048,
            pdu_row_bytes: 32_768,
        }
    }

    /// Total payload bytes inside a single ring row (rounded up to a 64-byte cache-line multiple).
    #[inline]
    pub const fn row_payload_stride(&self) -> usize {
        let raw = (self.pusch_iq_row_bytes as usize)
            + (self.dmrs_hest_row_bytes as usize)
            + (self.srs_iq_row_bytes as usize)
            + (self.pdu_row_bytes as usize);
        raw.div_ceil(64) * 64
    }

    /// Total byte footprint of the entire shared-memory segment (64B header + per-row 64B seq headers + payloads).
    #[inline]
    pub const fn total_region_bytes(&self) -> usize {
        64 + (self.ring_rows as usize) * (64 + self.row_payload_stride())
    }
}

/// 64-byte cache-aligned header placed at byte `0..64` of `/dev/shm/e3_ran_buffers`.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct E3SharedMemoryHeader {
    pub magic: [u8; 8],
    pub version_packed: u32,
    pub ring_rows: u32,
    pub num_cells: u16,
    pub max_prb_ul_bwp: u16,
    pub pusch_iq_row_bytes: u32,
    pub dmrs_hest_row_bytes: u32,
    pub srs_iq_row_bytes: u32,
    pub pdu_row_bytes: u32,
    pub _reserved: u32,
    pub write_cursor: AtomicU64,
    pub tai_epoch_ns: u64,
    pub overwrites_or_drops: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<E3SharedMemoryHeader>() == 64);
const _: () = assert!(core::mem::align_of::<E3SharedMemoryHeader>() == 64);

#[repr(C, align(64))]
struct RowGuardHeader {
    /// Odd while E3 producer writes this row; committed to `(cursor + 1) * 2` (even) on completion.
    row_seq: AtomicU64,
    _pad: [u64; 7],
}

const _: () = assert!(core::mem::size_of::<RowGuardHeader>() == 64);

/// Compact 56-byte E3 KPM Service Model (`RAN Function ID 2`) slot indication message.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct E3SlotIndication {
    /// Monotonic 5G/6G TTI slot index.
    pub slot_id: u64,
    /// Mapped UE / 6G Semantic PDU session ID (`non-zero`).
    pub session_id: u64,
    /// TAI timestamp (`ns`) when DU-Low captured this slot.
    pub tai_ns: u64,
    /// Expected committed `row_seq` (even) inside `RowGuardHeader` to detect ring wrap-around overwrites.
    pub expected_row_seq: u64,
    /// Ring row index `0..ring_rows`.
    pub row_index: u32,
    /// Populated PUSCH I/Q bytes in this row.
    pub pusch_len: u32,
    /// Populated DMRS H-estimate bytes in this row.
    pub dmrs_len: u32,
    /// Populated SRS / ISAC CIR sensing echo bytes in this row (`0` if non-sensing slot).
    pub srs_len: u32,
    /// Populated decoded PDU bytes in this row (`0` if raw L1 tap).
    pub pdu_len: u32,
    /// DU cell identifier.
    pub cell_id: u16,
    /// Active UE RNTI.
    pub ue_rnti: u16,
    /// Allocated uplink BWP PRB count (`1..=273`).
    pub n_prb_ul_bwp: u16,
    /// Reported per-UE post-FFT RB SNR in `0.01 dB` units.
    pub rb_snr_centidb: i16,
    /// Estimated Doppler / carrier frequency offset magnitude (`Hz`).
    pub doppler_hz_u16: u16,
    /// HARQ redundancy version & ACK flag.
    pub harq_rv_ack: u8,
    /// 3GPP MCS index active on this uplink grant.
    pub active_mcs: u8,
}

/// Errors produced by [`E3RanBufferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum E3Error {
    InvalidConfig,
    BadHeaderMagicOrVersion,
    PayloadExceedsRowStride,
    RowIndexOutOfBounds,
    /// Producer lapped the ring row while consumer was reading (`Producer Rule` drop-oldest protection).
    RowOverwrittenDuringRead,
    /// Downstream [`ZevrikArena`] had insufficient free slabs to stage the zero-copy handles.
    ArenaSaturated,
    Arena(ArenaError),
    Seqlock(SeqlockError),
}

/// Handles emitted into TESSERON after ingesting one E3 slot indication (`0` heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct E3IngestOutcome {
    /// Capability handle to PUSCH I/Q grid ready for `Kymara` GPU neural reception.
    pub pusch_iq_handle: ZevrikSlotHandle,
    /// Optional capability handle to SRS/CIR sensing echo ready for `Kovara` 3D ISAC DSP.
    pub isac_echo_handle: Option<ZevrikSlotHandle>,
    /// Committed generation in `ZevrikStateTable`.
    pub state_generation: u64,
}

#[repr(C, align(64))]
struct Aligned64([u8; 64]);

enum PoolBacking {
    InMemory(UnsafeCell<Box<[Aligned64]>>),
    #[cfg(unix)]
    Shm(ShmRegion),
}

/// Shared-memory or in-memory E3 RAN ring buffer compatible with `SharedMemoryHeader v1.1.0`.
pub struct E3RanBufferPool {
    backing: PoolBacking,
    cfg: E3PoolConfig,
}

// SAFETY: Concurrent producer/consumer access to ring rows is synchronized by `E3SharedMemoryHeader::write_cursor`
// and per-row `RowGuardHeader::row_seq` odd/even sequence barriers.
unsafe impl Send for E3RanBufferPool {}
// SAFETY: See `Send` safety comment above.
unsafe impl Sync for E3RanBufferPool {}

impl E3RanBufferPool {
    /// Creates an in-memory 64B-aligned E3 RAN buffer pool (zero filesystem I/O for deterministic CI).
    pub fn new_in_memory(cfg: E3PoolConfig) -> Result<Self, E3Error> {
        Self::validate_cfg(&cfg)?;
        let total = cfg.total_region_bytes();
        let blocks = total.div_ceil(64);
        let mut mem = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            mem.push(Aligned64([0u8; 64]));
        }
        let pool = Self {
            backing: PoolBacking::InMemory(UnsafeCell::new(mem.into_boxed_slice())),
            cfg,
        };
        pool.init_header();
        Ok(pool)
    }

    /// Creates or attaches to a POSIX `/dev/shm` E3 RAN buffer file (`initialize = true` for producer).
    #[cfg(unix)]
    pub fn open_or_create_shm(
        path: impl AsRef<Path>,
        cfg: E3PoolConfig,
        initialize: bool,
    ) -> io::Result<Self> {
        if Self::validate_cfg(&cfg).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid E3PoolConfig (ring_rows must be power of two)",
            ));
        }
        let region = ShmRegion::open_or_create(path, cfg.total_region_bytes(), initialize)?;
        let pool = Self {
            backing: PoolBacking::Shm(region),
            cfg,
        };
        if initialize {
            pool.init_header();
        } else if pool.verify_header().is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "E3 SharedMemoryHeader magic or v1.1.0 mismatch",
            ));
        }
        Ok(pool)
    }

    fn validate_cfg(cfg: &E3PoolConfig) -> Result<(), E3Error> {
        if cfg.ring_rows == 0
            || !cfg.ring_rows.is_power_of_two()
            || cfg.num_cells == 0
            || cfg.pusch_iq_row_bytes == 0
        {
            return Err(E3Error::InvalidConfig);
        }
        Ok(())
    }

    #[inline]
    fn base_ptr(&self) -> *mut u8 {
        match &self.backing {
            PoolBacking::InMemory(cell) => {
                // SAFETY: Backing `Box<[Aligned64]>` lives for the entire lifetime of `self` and never reallocates.
                unsafe { (*cell.get()).as_mut_ptr().cast::<u8>() }
            }
            #[cfg(unix)]
            PoolBacking::Shm(region) => region.as_ptr(),
        }
    }

    #[inline]
    pub fn header(&self) -> &E3SharedMemoryHeader {
        // SAFETY: Byte `0..64` of `base_ptr()` is 64-byte aligned and sized >= `total_region_bytes()`.
        unsafe { &*self.base_ptr().cast::<E3SharedMemoryHeader>() }
    }

    fn init_header(&self) {
        // SAFETY: Exclusive initialization prior to sharing `self`.
        let hdr = unsafe { &mut *self.base_ptr().cast::<E3SharedMemoryHeader>() };
        hdr.magic = E3_SHM_MAGIC;
        hdr.version_packed = E3_SHM_VERSION_V1_1_0;
        hdr.ring_rows = self.cfg.ring_rows;
        hdr.num_cells = self.cfg.num_cells;
        hdr.max_prb_ul_bwp = self.cfg.max_prb_ul_bwp;
        hdr.pusch_iq_row_bytes = self.cfg.pusch_iq_row_bytes;
        hdr.dmrs_hest_row_bytes = self.cfg.dmrs_hest_row_bytes;
        hdr.srs_iq_row_bytes = self.cfg.srs_iq_row_bytes;
        hdr.pdu_row_bytes = self.cfg.pdu_row_bytes;
        hdr._reserved = 0;
        hdr.write_cursor.store(0, Ordering::Relaxed);
        hdr.tai_epoch_ns = tai_now_ns();
        hdr.overwrites_or_drops.store(0, Ordering::Relaxed);
    }

    pub fn verify_header(&self) -> Result<(), E3Error> {
        let hdr = self.header();
        if hdr.magic != E3_SHM_MAGIC || hdr.version_packed != E3_SHM_VERSION_V1_1_0 {
            return Err(E3Error::BadHeaderMagicOrVersion);
        }
        Ok(())
    }

    #[inline]
    fn row_offsets(&self, row_index: u32) -> Result<(*const RowGuardHeader, *mut u8), E3Error> {
        if row_index >= self.cfg.ring_rows {
            return Err(E3Error::RowIndexOutOfBounds);
        }
        let stride = 64 + self.cfg.row_payload_stride();
        let offset = 64 + (row_index as usize) * stride;
        // SAFETY: `row_index < ring_rows`, so `offset + 64 + row_payload_stride <= total_region_bytes()`.
        unsafe {
            let guard_ptr = self.base_ptr().add(offset).cast::<RowGuardHeader>();
            let data_ptr = self.base_ptr().add(offset + 64);
            Ok((guard_ptr, data_ptr))
        }
    }

    /// Publishes a slot frame into the next circular E3 ring row (`e3agent-standalone` producer role, `0` allocs).
    #[allow(clippy::too_many_arguments)]
    pub fn publish_slot(
        &self,
        slot_id: u64,
        session_id: u64,
        cell_id: u16,
        ue_rnti: u16,
        n_prb_ul_bwp: u16,
        rb_snr_centidb: i16,
        doppler_hz_u16: u16,
        harq_rv_ack: u8,
        active_mcs: u8,
        pusch_iq: &[u8],
        dmrs_hest: &[u8],
        srs_iq: &[u8],
    ) -> Result<E3SlotIndication, E3Error> {
        if pusch_iq.len() > (self.cfg.pusch_iq_row_bytes as usize)
            || dmrs_hest.len() > (self.cfg.dmrs_hest_row_bytes as usize)
            || srs_iq.len() > (self.cfg.srs_iq_row_bytes as usize)
        {
            return Err(E3Error::PayloadExceedsRowStride);
        }

        let cursor = self.header().write_cursor.fetch_add(1, Ordering::Relaxed);
        let row_index = (cursor as u32) & (self.cfg.ring_rows - 1);
        let (guard_ptr, data_ptr) = self.row_offsets(row_index)?;
        // SAFETY: `guard_ptr` points to a valid 64B-aligned `RowGuardHeader` within the mapped pool.
        let guard = unsafe { &*guard_ptr };

        let odd_seq = cursor.wrapping_mul(2).wrapping_add(1);
        let even_seq = odd_seq.wrapping_add(1);
        guard.row_seq.store(odd_seq, Ordering::Relaxed);
        fence(Ordering::AcqRel);

        let dmrs_off = self.cfg.pusch_iq_row_bytes as usize;
        let srs_off = dmrs_off + (self.cfg.dmrs_hest_row_bytes as usize);

        // SAFETY: Single producer for `row_index` inside odd `row_seq` window; bounds verified above.
        unsafe {
            core::ptr::copy_nonoverlapping(pusch_iq.as_ptr(), data_ptr, pusch_iq.len());
            if !dmrs_hest.is_empty() {
                core::ptr::copy_nonoverlapping(
                    dmrs_hest.as_ptr(),
                    data_ptr.add(dmrs_off),
                    dmrs_hest.len(),
                );
            }
            if !srs_iq.is_empty() {
                core::ptr::copy_nonoverlapping(
                    srs_iq.as_ptr(),
                    data_ptr.add(srs_off),
                    srs_iq.len(),
                );
            }
        }

        guard.row_seq.store(even_seq, Ordering::Release);

        Ok(E3SlotIndication {
            slot_id,
            session_id,
            tai_ns: tai_now_ns(),
            expected_row_seq: even_seq,
            row_index,
            pusch_len: pusch_iq.len() as u32,
            dmrs_len: dmrs_hest.len() as u32,
            srs_len: srs_iq.len() as u32,
            pdu_len: 0,
            cell_id,
            ue_rnti,
            n_prb_ul_bwp,
            rb_snr_centidb,
            doppler_hz_u16,
            harq_rv_ack,
            active_mcs,
        })
    }

    /// Ingests an [`E3SlotIndication`] into [`ZevrikArena`] and [`ZevrikStateTable`] (`0` heap allocations).
    ///
    /// Verifies `row_seq == expected_row_seq` both before and after staging to uphold OCUDU's
    /// Class-C *Producer Rule* (never block producer, detect and discard lapped rows cleanly).
    pub fn ingest_into_zevrik(
        &self,
        ind: &E3SlotIndication,
        state_table: &ZevrikStateTable,
        arena: &ZevrikArena,
    ) -> Result<E3IngestOutcome, E3Error> {
        if ind.pusch_len > self.cfg.pusch_iq_row_bytes || ind.srs_len > self.cfg.srs_iq_row_bytes {
            return Err(E3Error::PayloadExceedsRowStride);
        }

        let (guard_ptr, data_ptr) = self.row_offsets(ind.row_index)?;
        // SAFETY: `guard_ptr` points to the 64B-aligned `RowGuardHeader` of `ind.row_index`.
        let guard = unsafe { &*guard_ptr };

        let seq_before = guard.row_seq.load(Ordering::Acquire);
        if seq_before != ind.expected_row_seq || (seq_before & 1) != 0 {
            self.header()
                .overwrites_or_drops
                .fetch_add(1, Ordering::Relaxed);
            return Err(E3Error::RowOverwrittenDuringRead);
        }

        let mut pusch_lease = arena.try_acquire().ok_or(E3Error::ArenaSaturated)?;
        let pusch_len = ind.pusch_len as usize;
        if pusch_len > pusch_lease.as_mut_slice().len() {
            return Err(E3Error::Arena(ArenaError::LengthExceedsCapacity));
        }

        // Copy PUSCH I/Q bytes into pinned/aligned `ZevrikArena` slab using volatile/atomic-safe byte reads
        // validated afterward by `seq_after == seq_before`.
        // SAFETY: `pusch_len <= pusch_iq_row_bytes`; if producer races mid-copy, `seq_after` check below
        // aborts and drops `pusch_lease` before any consumer ever sees the bytes.
        unsafe {
            let src = data_ptr as *const u8;
            let dst = pusch_lease.as_mut_slice().as_mut_ptr();
            for i in 0..pusch_len {
                dst.add(i).write(src.add(i).read_volatile());
            }
        }

        let isac_lease_opt = if ind.srs_len > 0 {
            let mut srs_lease = arena.try_acquire().ok_or(E3Error::ArenaSaturated)?;
            let srs_len = ind.srs_len as usize;
            if srs_len > srs_lease.as_mut_slice().len() {
                return Err(E3Error::Arena(ArenaError::LengthExceedsCapacity));
            }
            let srs_off =
                (self.cfg.pusch_iq_row_bytes as usize) + (self.cfg.dmrs_hest_row_bytes as usize);
            // SAFETY: `srs_off + srs_len <= row_payload_stride`; post-read `seq_after` fence validates consistency.
            unsafe {
                let src = data_ptr.add(srs_off) as *const u8;
                let dst = srs_lease.as_mut_slice().as_mut_ptr();
                for i in 0..srs_len {
                    dst.add(i).write(src.add(i).read_volatile());
                }
            }
            Some((srs_lease, srs_len))
        } else {
            None
        };

        fence(Ordering::Acquire);
        let seq_after = guard.row_seq.load(Ordering::Relaxed);
        if seq_after != seq_before {
            self.header()
                .overwrites_or_drops
                .fetch_add(1, Ordering::Relaxed);
            // `pusch_lease` and `isac_lease_opt` automatically recycle via RAII `Drop`!
            return Err(E3Error::RowOverwrittenDuringRead);
        }

        let pusch_iq_handle = pusch_lease
            .freeze(pusch_len, PayloadKind::OfdmIqGrid, ind.cell_id)
            .map_err(E3Error::Arena)?;

        let isac_echo_handle = match isac_lease_opt {
            Some((lease, len)) => Some(
                lease
                    .freeze(len, PayloadKind::IsacCirEcho, ind.cell_id)
                    .map_err(E3Error::Arena)?,
            ),
            None => None,
        };

        // Atomically merge L1 E3 telemetry into `ZevrikStateTable`, preserving `Kovara` 3D track & blockage fields!
        let (_, state_generation) = state_table
            .upsert_with(ind.session_id, |prev| {
                let mut st = prev.unwrap_or(ZevrikLinkState {
                    session_id: ind.session_id,
                    tta_blockage_ms: TTA_CLEAR_LOS_MS,
                    next_tbs_bytes: 16_384,
                    ..ZevrikLinkState::default()
                });
                st.slot_id = ind.slot_id;
                st.rbir_sinr_centidb = ind.rb_snr_centidb;
                st.sinr_ewma_centidb = if prev.is_some() {
                    ((i32::from(st.sinr_ewma_centidb) * 7 + i32::from(ind.rb_snr_centidb)) / 8)
                        as i16
                } else {
                    ind.rb_snr_centidb
                };
                if ind.doppler_hz_u16 > 0 {
                    st.doppler_hz_u16 = ind.doppler_hz_u16;
                }
                st.harq_rv_ack = ind.harq_rv_ack;
                st.active_mcs = ind.active_mcs;
                st.tai_timestamp_ns = ind.tai_ns;
                st
            })
            .map_err(E3Error::Seqlock)?;

        Ok(E3IngestOutcome {
            pusch_iq_handle,
            isac_echo_handle,
            state_generation,
        })
    }
}
