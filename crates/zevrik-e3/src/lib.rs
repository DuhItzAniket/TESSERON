//! # `zevrik-e3`
//!
//! Zero-copy, formally UB-free O-RAN E3 shared-memory data-plane adapter aligned with **NVIDIA AI
//! Aerial (`ACAR 26-2` / `e3agent-standalone` / `SharedMemoryHeader v1.1.0`)**.
//!
//! ## Rust & C++20 Memory-Model Guarantees (v2.0)
//! - **Zero Data-Race Undefined Behavior:** Every byte of the shared-memory segment—both the 64-byte
//!   [`E3SharedMemoryHeader`] and all circular ring payload rows—is read and written exclusively via
//!   hardware lock-free atomic operations (`AtomicU64` / `AtomicU32` / `AtomicU16`), eliminating the
//!   C++20/LLVM data-race UB inherent to `memcpy`/`read_volatile` seqlock buffers when a real-time L1
//!   producer laps a delayed consumer.
//! - **Atomic Cross-Process Initialization Handshake:** `E3SharedMemoryHeader::init_state` publishes
//!   [`E3_SHM_STATE_READY`] with `Ordering::Release` only after all geometry fields are written;
//!   attaching consumers validate readiness with `Ordering::Acquire` without ever forming `&mut`
//!   references over shared pages.
//! - **Binary `.e3trace` OTA File Ingestion:** Includes deterministic binary trace serialization and
//!   ingestion ([`E3OtaTraceFrame`], [`write_e3_ota_trace`], [`read_e3_ota_trace`]) for replaying
//!   recorded complex baseband PUSCH/DMRS/SRS captures alongside live `/dev/shm` streaming.

#[cfg(not(target_has_atomic = "64"))]
compile_error!(
    "zevrik-e3 requires hardware lock-free 64-bit atomics (target_has_atomic = \"64\") for cross-process /dev/shm IPC"
);

use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{fence, AtomicU16, AtomicU32, AtomicU64, Ordering};

#[cfg(unix)]
use zevrik_fabric::shm::ShmRegion;
use zevrik_fabric::{
    tai_now_ns, ArenaError, PayloadKind, SeqlockError, ZevrikArena, ZevrikLinkState,
    ZevrikSlotHandle, ZevrikStateTable, TTA_CLEAR_LOS_MS,
};

/// Magic signature at offset `0..8` of an E3 shared-memory buffer pool (`"NVE3SHM1"`).
pub const E3_SHM_MAGIC: [u8; 8] = *b"NVE3SHM1";
/// Little-endian 64-bit integer representation of [`E3_SHM_MAGIC`].
pub const E3_SHM_MAGIC_U64: u64 = u64::from_le_bytes(E3_SHM_MAGIC);
/// Packed semantic version `v1.1.0` (`major=1, minor=1, patch=0`).
pub const E3_SHM_VERSION_V1_1_0: u32 = 0x0001_0100;
/// Atomic cross-process header initialization states.
pub const E3_SHM_STATE_UNINIT: u32 = 0;
pub const E3_SHM_STATE_INITING: u32 = 1;
pub const E3_SHM_STATE_READY: u32 = 0x5244_5931; // "RDY1"

/// Magic header for on-disk `.e3trace` binary Over-the-Air replay files.
pub const E3_TRACE_FILE_MAGIC: [u8; 8] = *b"TESSE3T2";

/// Configuration describing row strides for an E3 RAN shared-memory buffer ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct E3PoolConfig {
    /// Power-of-two number of slot rows in the circular E3 buffer (`e.g. 16` or `32`).
    pub ring_rows: u32,
    /// Number of active DU cells multiplexed (`1..=16`).
    pub num_cells: u16,
    /// Maximum uplink BWP PRB stride (3GPP TS 38.101-2 FR2: `66`, `132`, or `264` RB).
    pub max_prb_ul_bwp: u16,
    /// Fixed byte stride per row for post-FFT PUSCH I/Q.
    pub pusch_iq_row_bytes: u32,
    /// Fixed byte stride per row for DMRS / channel H-estimates.
    pub dmrs_hest_row_bytes: u32,
    /// Fixed byte stride per row for SRS / ISAC CIR sensing echoes.
    pub srs_iq_row_bytes: u32,
    /// Fixed byte stride per row for decoded MAC/PUSCH PDU bytes.
    pub pdu_row_bytes: u32,
}

impl E3PoolConfig {
    /// Compact 6 RB sub-band FP16 + 64-tap `Complex32` ISAC profile for fast CI & Miri verification.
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

    /// 3GPP TS 38.101-2 FR2 (28 GHz, n257/n258) `50 MHz` BWP (`66 RB`, $\mu=2$, `60 kHz` SCS, `250 µs` slot).
    pub const fn fr2_mu2_66rb_50mhz() -> Self {
        Self {
            ring_rows: 16,
            num_cells: 4,
            max_prb_ul_bwp: 66,
            pusch_iq_row_bytes: 177_408, // 14 * 792 * 8 * 2 B (4 RX FP16)
            dmrs_hest_row_bytes: 25_344,
            srs_iq_row_bytes: 1_024, // 128-tap Complex32 CIR
            pdu_row_bytes: 32_768,
        }
    }

    /// 3GPP TS 38.101-2 FR2 (28 GHz, n257/n258) `100 MHz` BWP (`132 RB`, $\mu=2$, `60 kHz` SCS, `250 µs` slot).
    pub const fn fr2_mu2_132rb_100mhz() -> Self {
        Self {
            ring_rows: 16,
            num_cells: 4,
            max_prb_ul_bwp: 132,
            pusch_iq_row_bytes: 354_816, // 14 * 1584 * 8 * 2 B (4 RX FP16)
            dmrs_hest_row_bytes: 50_688,
            srs_iq_row_bytes: 1_024,
            pdu_row_bytes: 65_536,
        }
    }

    /// Legacy FR1 midband 20 MHz 51 RB ($\mu=1$, `30 kHz` SCS, `500 µs` slot) compatibility profile.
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

    /// Number of 64-byte cache lines per ring row (`1` guard line + `row_payload_stride / 64`).
    #[inline]
    pub const fn cache_lines_per_row(&self) -> usize {
        1 + (self.row_payload_stride() / 64)
    }

    /// Total 64-byte cache lines in the shared-memory region (`1` header line + all ring rows).
    #[inline]
    pub const fn total_cache_lines(&self) -> usize {
        1 + (self.ring_rows as usize) * self.cache_lines_per_row()
    }

    /// Total byte footprint of the entire shared-memory segment.
    #[inline]
    pub const fn total_region_bytes(&self) -> usize {
        self.total_cache_lines() * 64
    }
}

/// 64-byte cache-aligned all-atomic header placed at byte `0..64` of `/dev/shm/e3_ran_buffers`.
///
/// Matches the exact byte offsets of `SharedMemoryHeader v1.1.0` while representing every field via
/// lock-free hardware atomics so cross-process producers and consumers never create `&mut` references
/// or non-atomic data races over `MAP_SHARED` memory.
#[repr(C, align(64))]
#[derive(Debug)]
pub struct E3SharedMemoryHeader {
    pub magic_u64: AtomicU64,
    pub version_packed: AtomicU32,
    pub ring_rows: AtomicU32,
    pub num_cells: AtomicU16,
    pub max_prb_ul_bwp: AtomicU16,
    pub pusch_iq_row_bytes: AtomicU32,
    pub dmrs_hest_row_bytes: AtomicU32,
    pub srs_iq_row_bytes: AtomicU32,
    pub pdu_row_bytes: AtomicU32,
    pub init_state: AtomicU32,
    pub write_cursor: AtomicU64,
    pub tai_epoch_ns: AtomicU64,
    pub overwrites_or_drops: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<E3SharedMemoryHeader>() == 64);
const _: () = assert!(core::mem::align_of::<E3SharedMemoryHeader>() == 64);

impl E3SharedMemoryHeader {
    /// Reads the 8-byte header magic atomically.
    #[inline]
    pub fn magic_bytes(&self) -> [u8; 8] {
        self.magic_u64.load(Ordering::Acquire).to_le_bytes()
    }

    /// Reads the packed semantic version atomically.
    #[inline]
    pub fn version(&self) -> u32 {
        self.version_packed.load(Ordering::Acquire)
    }

    /// Returns `true` iff the producer finished initializing all header fields (`Acquire`).
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.init_state.load(Ordering::Acquire) == E3_SHM_STATE_READY
    }
}

#[repr(C, align(64))]
struct AtomicCacheLine([AtomicU64; 8]);

const _: () = assert!(core::mem::size_of::<AtomicCacheLine>() == 64);
const _: () = assert!(core::mem::align_of::<AtomicCacheLine>() == 64);

impl AtomicCacheLine {
    const fn zeroed() -> Self {
        Self([
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ])
    }
}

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
    /// Expected committed `row_seq` (even) inside row guard line to detect ring wrap-around overwrites.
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
    HeaderNotInitialized,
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

enum PoolBacking {
    InMemory(Box<[AtomicCacheLine]>),
    #[cfg(unix)]
    Shm {
        region: ShmRegion,
        total_lines: usize,
    },
}

/// Shared-memory or in-memory E3 RAN ring buffer compatible with `SharedMemoryHeader v1.1.0`.
pub struct E3RanBufferPool {
    backing: PoolBacking,
    cfg: E3PoolConfig,
}

// SAFETY: Every memory access across `PoolBacking` uses shared `&` references to hardware lock-free
// atomic types (`E3SharedMemoryHeader` and `[AtomicU64]`) synchronized by `Release`/`Acquire` barriers.
unsafe impl Send for E3RanBufferPool {}
// SAFETY: See `Send` safety comment above.
unsafe impl Sync for E3RanBufferPool {}

#[inline]
fn atomic_store_bytes(dst_words: &[AtomicU64], byte_offset: usize, src: &[u8]) {
    if src.is_empty() {
        return;
    }
    debug_assert_eq!(
        byte_offset & 7,
        0,
        "E3 row segment offsets must be 8-byte aligned"
    );
    let start_word = byte_offset >> 3;
    let chunks = src.chunks_exact(8);
    let rem = chunks.remainder();
    let mut w_idx = start_word;
    for c in chunks {
        let word = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        dst_words[w_idx].store(word, Ordering::Relaxed);
        w_idx += 1;
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        dst_words[w_idx].store(u64::from_le_bytes(tail), Ordering::Relaxed);
    }
}

#[inline]
fn atomic_load_bytes(src_words: &[AtomicU64], byte_offset: usize, dst: &mut [u8]) {
    if dst.is_empty() {
        return;
    }
    debug_assert_eq!(
        byte_offset & 7,
        0,
        "E3 row segment offsets must be 8-byte aligned"
    );
    let start_word = byte_offset >> 3;
    let mut w_idx = start_word;
    let mut chunks = dst.chunks_exact_mut(8);
    for out_chunk in &mut chunks {
        let word = src_words[w_idx].load(Ordering::Relaxed).to_le_bytes();
        out_chunk.copy_from_slice(&word);
        w_idx += 1;
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let word = src_words[w_idx].load(Ordering::Relaxed).to_le_bytes();
        rem.copy_from_slice(&word[..rem.len()]);
    }
}

impl E3RanBufferPool {
    /// Creates an in-memory 64B-aligned all-atomic E3 RAN buffer pool (zero filesystem I/O for CI & Miri).
    pub fn new_in_memory(cfg: E3PoolConfig) -> Result<Self, E3Error> {
        Self::validate_cfg(&cfg)?;
        let lines = cfg.total_cache_lines();
        let mut mem = Vec::with_capacity(lines);
        for _ in 0..lines {
            mem.push(AtomicCacheLine::zeroed());
        }
        let pool = Self {
            backing: PoolBacking::InMemory(mem.into_boxed_slice()),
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
                "invalid E3PoolConfig (ring_rows must be power of two and segment strides 8B-aligned)",
            ));
        }
        let region = ShmRegion::open_or_create(path, cfg.total_region_bytes(), initialize)?;
        let pool = Self {
            backing: PoolBacking::Shm {
                region,
                total_lines: cfg.total_cache_lines(),
            },
            cfg,
        };
        if initialize {
            pool.init_header();
        } else if let Err(e) = pool.verify_header() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("E3 SharedMemoryHeader v1.1.0 validation failed: {e:?}"),
            ));
        }
        Ok(pool)
    }

    fn validate_cfg(cfg: &E3PoolConfig) -> Result<(), E3Error> {
        if cfg.ring_rows == 0
            || !cfg.ring_rows.is_power_of_two()
            || cfg.num_cells == 0
            || cfg.pusch_iq_row_bytes == 0
            || (cfg.pusch_iq_row_bytes & 7) != 0
            || (cfg.dmrs_hest_row_bytes & 7) != 0
            || (cfg.srs_iq_row_bytes & 7) != 0
            || (cfg.pdu_row_bytes & 7) != 0
        {
            return Err(E3Error::InvalidConfig);
        }
        Ok(())
    }

    #[inline]
    fn cache_lines(&self) -> &[AtomicCacheLine] {
        match &self.backing {
            PoolBacking::InMemory(lines) => lines,
            #[cfg(unix)]
            PoolBacking::Shm {
                region,
                total_lines,
            } => {
                // SAFETY: `region` is OS page-aligned (`>= 4096`, satisfying `align(64)`), mapped for
                // `total_lines * 64` bytes, and `AtomicCacheLine` consists solely of `[AtomicU64; 8]`
                // for which all bit patterns are valid atomic representations.
                unsafe {
                    core::slice::from_raw_parts(
                        region.as_ptr().cast::<AtomicCacheLine>(),
                        *total_lines,
                    )
                }
            }
        }
    }

    /// Returns a shared reference to the 64-byte all-atomic [`E3SharedMemoryHeader`].
    #[inline]
    pub fn header(&self) -> &E3SharedMemoryHeader {
        let first_line_ptr = self.cache_lines().as_ptr().cast::<E3SharedMemoryHeader>();
        // SAFETY: `cache_lines()` has length >= 1, 64-byte alignment, and `E3SharedMemoryHeader` is
        // 64 bytes of lock-free atomic integers (`SharedReadWrite` interior mutability, no `&mut` ever formed).
        unsafe { &*first_line_ptr }
    }

    fn init_header(&self) {
        let hdr = self.header();
        hdr.init_state
            .store(E3_SHM_STATE_INITING, Ordering::Relaxed);
        fence(Ordering::Release);
        hdr.magic_u64.store(E3_SHM_MAGIC_U64, Ordering::Relaxed);
        hdr.version_packed
            .store(E3_SHM_VERSION_V1_1_0, Ordering::Relaxed);
        hdr.ring_rows.store(self.cfg.ring_rows, Ordering::Relaxed);
        hdr.num_cells.store(self.cfg.num_cells, Ordering::Relaxed);
        hdr.max_prb_ul_bwp
            .store(self.cfg.max_prb_ul_bwp, Ordering::Relaxed);
        hdr.pusch_iq_row_bytes
            .store(self.cfg.pusch_iq_row_bytes, Ordering::Relaxed);
        hdr.dmrs_hest_row_bytes
            .store(self.cfg.dmrs_hest_row_bytes, Ordering::Relaxed);
        hdr.srs_iq_row_bytes
            .store(self.cfg.srs_iq_row_bytes, Ordering::Relaxed);
        hdr.pdu_row_bytes
            .store(self.cfg.pdu_row_bytes, Ordering::Relaxed);
        hdr.write_cursor.store(0, Ordering::Relaxed);
        hdr.tai_epoch_ns.store(tai_now_ns(), Ordering::Relaxed);
        hdr.overwrites_or_drops.store(0, Ordering::Relaxed);
        // Publish header initialization across processes with `Release` ordering.
        hdr.init_state.store(E3_SHM_STATE_READY, Ordering::Release);
    }

    /// Verifies that the producer completed atomic initialization and matches `NVE3SHM1 v1.1.0`.
    pub fn verify_header(&self) -> Result<(), E3Error> {
        let hdr = self.header();
        if !hdr.is_ready() {
            return Err(E3Error::HeaderNotInitialized);
        }
        if hdr.magic_bytes() != E3_SHM_MAGIC || hdr.version() != E3_SHM_VERSION_V1_1_0 {
            return Err(E3Error::BadHeaderMagicOrVersion);
        }
        Ok(())
    }

    #[inline]
    fn row_guard_and_words(&self, row_index: u32) -> Result<(&AtomicU64, &[AtomicU64]), E3Error> {
        if row_index >= self.cfg.ring_rows {
            return Err(E3Error::RowIndexOutOfBounds);
        }
        let lines_per_row = self.cfg.cache_lines_per_row();
        let start_line = 1 + (row_index as usize) * lines_per_row;
        let row_lines = &self.cache_lines()[start_line..start_line + lines_per_row];
        let guard_seq = &row_lines[0].0[0];
        let payload_lines = &row_lines[1..];
        // SAFETY: `AtomicCacheLine` is `#[repr(C, align(64))]` over `[AtomicU64; 8]` with zero padding,
        // so `payload_lines` is layout-identical to `[AtomicU64; payload_lines.len() * 8]`.
        let payload_words = unsafe {
            core::slice::from_raw_parts(
                payload_lines.as_ptr().cast::<AtomicU64>(),
                payload_lines.len() * 8,
            )
        };
        Ok((guard_seq, payload_words))
    }

    /// Publishes a slot frame into the next circular E3 ring row (`0` heap allocations, `0` data-race UB).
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
        let (row_seq, payload_words) = self.row_guard_and_words(row_index)?;

        let odd_seq = cursor.wrapping_mul(2).wrapping_add(1);
        let even_seq = odd_seq.wrapping_add(1);
        row_seq.store(odd_seq, Ordering::Relaxed);
        // Boehm MSPC 2012 Fence A: orders `row_seq = odd_seq` before all subsequent `Relaxed` payload stores.
        fence(Ordering::Release);

        let dmrs_off = self.cfg.pusch_iq_row_bytes as usize;
        let srs_off = dmrs_off + (self.cfg.dmrs_hest_row_bytes as usize);

        atomic_store_bytes(payload_words, 0, pusch_iq);
        atomic_store_bytes(payload_words, dmrs_off, dmrs_hest);
        atomic_store_bytes(payload_words, srs_off, srs_iq);

        row_seq.store(even_seq, Ordering::Release);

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

    /// Ingests an [`E3SlotIndication`] into [`ZevrikArena`] and [`ZevrikStateTable`] (`0` heap allocations,
    /// `0` data-race UB even if lapped concurrently by the producer).
    pub fn ingest_into_zevrik(
        &self,
        ind: &E3SlotIndication,
        state_table: &ZevrikStateTable,
        arena: &ZevrikArena,
    ) -> Result<E3IngestOutcome, E3Error> {
        if ind.pusch_len > self.cfg.pusch_iq_row_bytes || ind.srs_len > self.cfg.srs_iq_row_bytes {
            return Err(E3Error::PayloadExceedsRowStride);
        }

        let (row_seq, payload_words) = self.row_guard_and_words(ind.row_index)?;

        let seq_before = row_seq.load(Ordering::Acquire);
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

        atomic_load_bytes(
            payload_words,
            0,
            &mut pusch_lease.as_mut_slice()[..pusch_len],
        );

        let isac_lease_opt = if ind.srs_len > 0 {
            let mut srs_lease = arena.try_acquire().ok_or(E3Error::ArenaSaturated)?;
            let srs_len = ind.srs_len as usize;
            if srs_len > srs_lease.as_mut_slice().len() {
                return Err(E3Error::Arena(ArenaError::LengthExceedsCapacity));
            }
            let srs_off =
                (self.cfg.pusch_iq_row_bytes as usize) + (self.cfg.dmrs_hest_row_bytes as usize);
            atomic_load_bytes(
                payload_words,
                srs_off,
                &mut srs_lease.as_mut_slice()[..srs_len],
            );
            Some((srs_lease, srs_len))
        } else {
            None
        };

        // Boehm MSPC 2012 Fence B: synchronizes with producer's `fence(Release)` if any word observed
        // a concurrent lap write, guaranteeing `seq_after != seq_before`.
        fence(Ordering::Acquire);
        let seq_after = row_seq.load(Ordering::Relaxed);
        if seq_after != seq_before {
            self.header()
                .overwrites_or_drops
                .fetch_add(1, Ordering::Relaxed);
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

/// Recorded baseband PUSCH + DMRS + SRS slot frame for deterministic `.e3trace` file replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct E3OtaTraceFrame {
    pub slot_id: u64,
    pub session_id: u64,
    pub cell_id: u16,
    pub ue_rnti: u16,
    pub n_prb_ul_bwp: u16,
    pub rb_snr_centidb: i16,
    pub doppler_hz_u16: u16,
    pub harq_rv_ack: u8,
    pub active_mcs: u8,
    pub pusch_iq: Vec<u8>,
    pub dmrs_hest: Vec<u8>,
    pub srs_iq: Vec<u8>,
}

/// Writes a sequence of recorded [`E3OtaTraceFrame`]s into a binary `.e3trace` stream.
pub fn write_e3_ota_trace<W: Write>(mut writer: W, frames: &[E3OtaTraceFrame]) -> io::Result<()> {
    writer.write_all(&E3_TRACE_FILE_MAGIC)?;
    writer.write_all(&(frames.len() as u32).to_le_bytes())?;
    for f in frames {
        writer.write_all(&f.slot_id.to_le_bytes())?;
        writer.write_all(&f.session_id.to_le_bytes())?;
        writer.write_all(&f.cell_id.to_le_bytes())?;
        writer.write_all(&f.ue_rnti.to_le_bytes())?;
        writer.write_all(&f.n_prb_ul_bwp.to_le_bytes())?;
        writer.write_all(&f.rb_snr_centidb.to_le_bytes())?;
        writer.write_all(&f.doppler_hz_u16.to_le_bytes())?;
        writer.write_all(&[f.harq_rv_ack, f.active_mcs])?;
        writer.write_all(&(f.pusch_iq.len() as u32).to_le_bytes())?;
        writer.write_all(&(f.dmrs_hest.len() as u32).to_le_bytes())?;
        writer.write_all(&(f.srs_iq.len() as u32).to_le_bytes())?;
        writer.write_all(&f.pusch_iq)?;
        writer.write_all(&f.dmrs_hest)?;
        writer.write_all(&f.srs_iq)?;
    }
    Ok(())
}

/// Reads a binary `.e3trace` stream back into [`E3OtaTraceFrame`]s for `E3RanBufferPool` replay.
pub fn read_e3_ota_trace<R: Read>(mut reader: R) -> io::Result<Vec<E3OtaTraceFrame>> {
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if magic != E3_TRACE_FILE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad .e3trace file magic",
        ));
    }
    let mut count_buf = [0u8; 4];
    reader.read_exact(&mut count_buf)?;
    let count = u32::from_le_bytes(count_buf) as usize;
    let mut out = Vec::with_capacity(count.min(65_536));

    for _ in 0..count {
        let mut hdr = [0u8; 40];
        reader.read_exact(&mut hdr)?;
        let slot_id = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let session_id = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let cell_id = u16::from_le_bytes(hdr[16..18].try_into().unwrap());
        let ue_rnti = u16::from_le_bytes(hdr[18..20].try_into().unwrap());
        let n_prb_ul_bwp = u16::from_le_bytes(hdr[20..22].try_into().unwrap());
        let rb_snr_centidb = i16::from_le_bytes(hdr[22..24].try_into().unwrap());
        let doppler_hz_u16 = u16::from_le_bytes(hdr[24..26].try_into().unwrap());
        let harq_rv_ack = hdr[26];
        let active_mcs = hdr[27];
        let pusch_len = u32::from_le_bytes(hdr[28..32].try_into().unwrap()) as usize;
        let dmrs_len = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
        let srs_len = u32::from_le_bytes(hdr[36..40].try_into().unwrap()) as usize;

        let mut pusch_iq = vec![0u8; pusch_len];
        let mut dmrs_hest = vec![0u8; dmrs_len];
        let mut srs_iq = vec![0u8; srs_len];
        reader.read_exact(&mut pusch_iq)?;
        reader.read_exact(&mut dmrs_hest)?;
        reader.read_exact(&mut srs_iq)?;

        out.push(E3OtaTraceFrame {
            slot_id,
            session_id,
            cell_id,
            ue_rnti,
            n_prb_ul_bwp,
            rb_snr_centidb,
            doppler_hz_u16,
            harq_rv_ack,
            active_mcs,
            pusch_iq,
            dmrs_hest,
            srs_iq,
        });
    }
    Ok(out)
}
