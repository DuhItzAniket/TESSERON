//! 64-byte cache-line-aligned multi-writer / wait-free-reader atomic seqlock table (`ZevrikStateTable`).
//!
//! Resolves three critical cross-layer bugs identified in standalone 6G prototypes:
//! 1. Eliminates Rust data-race UB and torn reads on cross-process `/dev/shm` CSI slots by executing
//!    all reads and writes exclusively over `AtomicU64` words with odd/even seqlock fences.
//! 2. Eliminates `session_id % num_slots` hash-collision corruption via bounded linear probing and
//!    atomic compare-and-swap session ownership registration.
//! 3. Allows `Kymara` (Core A L1 PHY) and `Kovara` (Core C 3D ISAC) to update disjoint telemetry fields
//!    of the same UE session concurrently without clobbering each other (`upsert_with`).

#[cfg(not(loom))]
#[cfg(unix)]
use std::io;
#[cfg(not(loom))]
#[cfg(unix)]
use std::path::Path;

#[cfg(all(unix, not(loom)))]
use crate::shm::ShmRegion;
use crate::sync::{fence, spin_loop_hint, AtomicU64, Ordering};

/// Maximum open-addressing linear probe distance before reporting table saturation.
pub const MAX_LINEAR_PROBES: usize = 16;

/// Sentinel value indicating clear Line-of-Sight (no impending Fresnel blockage detected).
pub const TTA_CLEAR_LOS_MS: u16 = u16::MAX;

/// Flags bitmask carried inside [`ZevrikLinkState::flags`].
pub const LINK_FLAG_HARQ_ACK: u8 = 1 << 0;
pub const LINK_FLAG_NLOS_WARNING: u8 = 1 << 1;
pub const LINK_FLAG_SAFE_FALLBACK: u8 = 1 << 2;
pub const LINK_FLAG_TWIN_CALIBRATED: u8 = 1 << 3;

/// Errors returned by [`ZevrikStateTable`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqlockError {
    /// `session_id` must be non-zero (`0` marks an unclaimed table slot).
    ZeroSessionId,
    /// Capacity must be a non-zero power of two.
    InvalidCapacity,
    /// Open-addressing probe window (`MAX_LINEAR_PROBES`) is full for this hash bucket.
    TableProbeExhausted,
    /// Session was not found in the table.
    SessionNotFound,
    /// Reader exceeded bounded spin budget while writers continuously mutated the slot.
    ReaderSpinExhausted,
}

/// Logical snapshot of a UE / 6G Semantic PDU session's cross-layer wireless & spatial state.
///
/// Packed deterministically into the 56-byte atomic payload of a 64-byte [`ZevrikAtomicSlot`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZevrikLinkState {
    /// Non-zero UE / 6G Semantic PDU session identifier (`8..16` in slot).
    pub session_id: u64,
    /// Monotonic 5G/6G TTI slot counter (`16..24` in slot).
    pub slot_id: u64,
    /// Instantaneous post-equalization `Kymara` RBIR soft-LLR SINR in `0.01 dB` units.
    pub rbir_sinr_centidb: i16,
    /// Exponentially weighted moving-average SINR in `0.01 dB` units.
    pub sinr_ewma_centidb: i16,
    /// Sub-bin Doppler shift magnitude in Hz (`0..65535`).
    pub doppler_hz_u16: u16,
    /// Predicted Fresnel Time-to-Blockage in milliseconds (`0xFFFF` = clear LoS).
    pub tta_blockage_ms: u16,
    /// Predictive NLoS occlusion probability in Q15 fixed-point (`0..=32767` -> `0.0..=1.0`).
    pub p_nlos_q15: u16,
    /// Exponentially weighted BLER in Q16 fixed-point (`0..=65535` -> `0.0..=1.0`).
    pub bler_ewma_q16: u16,
    /// Next-slot 3GPP Transport Block Size capacity in bytes (`Oktara` atomic budget).
    pub next_tbs_bytes: u32,
    /// `Kovara` 3D target/UE coordinates `(x, y, z)` in decimeters (`±3.27 km` range).
    pub pos_xyz_dm: [i16; 3],
    /// Active 3GPP TS 38.214 MCS index (`0..=28`).
    pub active_mcs: u8,
    /// Active 64-element mmWave/FR3 codebook beam index (`0..=63`).
    pub active_beam: u8,
    /// Encoded HARQ redundancy version (`bits 0..2`) and previous ACK bit (`bit 7`).
    pub harq_rv_ack: u8,
    /// `Kovara` semantic scatterer/target class (`0=Clutter, 1=Pedestrian, 2=Vehicle, 3=UAV`).
    pub target_class: u8,
    /// Active `Kymara` TensorRT neural receiver engine profile ID (`0=LoS, 1=NLoS, 2=HighDoppler`).
    pub engine_profile: u8,
    /// Bitwise status flags (`LINK_FLAG_*`).
    pub flags: u8,
    /// Cell PRB load in Q8 (`0..=255` -> `0.0..=1.0`).
    pub prb_load_q8: u8,
    /// 5QI / 6G network slice QoS identifier.
    pub slice_5qi: u8,
    /// Reserved alignment/extension field (e.g., application checksum or cell bitmap).
    pub app_tag_u16: u16,
    /// Monotonic TAI timestamp (`ns`) of most recent cross-layer update.
    pub tai_timestamp_ns: u64,
}

impl ZevrikLinkState {
    /// Instantaneous RBIR SINR in `dB`.
    #[inline]
    pub fn rbir_sinr_db(&self) -> f32 {
        f32::from(self.rbir_sinr_centidb) * 0.01
    }

    /// Filtered EWMA SINR in `dB`.
    #[inline]
    pub fn sinr_ewma_db(&self) -> f32 {
        f32::from(self.sinr_ewma_centidb) * 0.01
    }

    /// Predictive NLoS blockage probability in `[0.0, 1.0]`.
    #[inline]
    pub fn p_nlos(&self) -> f32 {
        (f32::from(self.p_nlos_q15) / 32767.0).clamp(0.0, 1.0)
    }

    /// Returns `true` when `Kovara` predicts Fresnel occlusion within `horizon_ms` above `min_prob_q15`.
    #[inline]
    pub const fn is_imminent_blockage(&self, horizon_ms: u16, min_prob_q15: u16) -> bool {
        self.tta_blockage_ms <= horizon_ms && self.p_nlos_q15 >= min_prob_q15
    }

    /// Converts 3D decimeter coordinates into meters `[x_m, y_m, z_m]`.
    #[inline]
    pub fn pos_meters(&self) -> [f32; 3] {
        [
            f32::from(self.pos_xyz_dm[0]) * 0.1,
            f32::from(self.pos_xyz_dm[1]) * 0.1,
            f32::from(self.pos_xyz_dm[2]) * 0.1,
        ]
    }

    /// Packs the logical state deterministically into 7 little-endian 64-bit words (`56 bytes`).
    #[inline]
    pub const fn pack_words(&self) -> [u64; 7] {
        let w0 = self.session_id;
        let w1 = self.slot_id;

        let w2 = (self.rbir_sinr_centidb as u16 as u64)
            | ((self.sinr_ewma_centidb as u16 as u64) << 16)
            | ((self.doppler_hz_u16 as u64) << 32)
            | ((self.tta_blockage_ms as u64) << 48);

        let w3 = (self.p_nlos_q15 as u64)
            | ((self.bler_ewma_q16 as u64) << 16)
            | ((self.next_tbs_bytes as u64) << 32);

        let w4 = (self.pos_xyz_dm[0] as u16 as u64)
            | ((self.pos_xyz_dm[1] as u16 as u64) << 16)
            | ((self.pos_xyz_dm[2] as u16 as u64) << 32)
            | ((self.active_mcs as u64) << 48)
            | ((self.active_beam as u64) << 56);

        let w5 = (self.harq_rv_ack as u64)
            | ((self.target_class as u64) << 8)
            | ((self.engine_profile as u64) << 16)
            | ((self.flags as u64) << 24)
            | ((self.prb_load_q8 as u64) << 32)
            | ((self.slice_5qi as u64) << 40)
            | ((self.app_tag_u16 as u64) << 48);

        let w6 = self.tai_timestamp_ns;

        [w0, w1, w2, w3, w4, w5, w6]
    }

    /// Unpacks 7 little-endian 64-bit words back into [`ZevrikLinkState`].
    #[inline]
    pub const fn unpack_words(w: [u64; 7]) -> Self {
        Self {
            session_id: w[0],
            slot_id: w[1],
            rbir_sinr_centidb: (w[2] & 0xFFFF) as u16 as i16,
            sinr_ewma_centidb: ((w[2] >> 16) & 0xFFFF) as u16 as i16,
            doppler_hz_u16: ((w[2] >> 32) & 0xFFFF) as u16,
            tta_blockage_ms: ((w[2] >> 48) & 0xFFFF) as u16,
            p_nlos_q15: (w[3] & 0xFFFF) as u16,
            bler_ewma_q16: ((w[3] >> 16) & 0xFFFF) as u16,
            next_tbs_bytes: ((w[3] >> 32) & 0xFFFF_FFFF) as u32,
            pos_xyz_dm: [
                (w[4] & 0xFFFF) as u16 as i16,
                ((w[4] >> 16) & 0xFFFF) as u16 as i16,
                ((w[4] >> 32) & 0xFFFF) as u16 as i16,
            ],
            active_mcs: ((w[4] >> 48) & 0xFF) as u8,
            active_beam: ((w[4] >> 56) & 0xFF) as u8,
            harq_rv_ack: (w[5] & 0xFF) as u8,
            target_class: ((w[5] >> 8) & 0xFF) as u8,
            engine_profile: ((w[5] >> 16) & 0xFF) as u8,
            flags: ((w[5] >> 24) & 0xFF) as u8,
            prb_load_q8: ((w[5] >> 32) & 0xFF) as u8,
            slice_5qi: ((w[5] >> 40) & 0xFF) as u8,
            app_tag_u16: ((w[5] >> 48) & 0xFFFF) as u16,
            tai_timestamp_ns: w[6],
        }
    }
}

/// Physical 64-byte cache-line-aligned atomic seqlock slot.
///
/// Layout:
/// - `0..8`: `seq_gen` (`0` = empty; odd = writer active; non-zero even = committed snapshot).
/// - `8..16` (`words[0]`): `owner_session_id` (claimed atomically via CAS once per session).
/// - `16..64` (`words[1..7]`): remaining 48 bytes of packed [`ZevrikLinkState`].
#[repr(C, align(64))]
#[derive(Debug)]
pub struct ZevrikAtomicSlot {
    seq_gen: AtomicU64,
    words: [AtomicU64; 7],
}

#[cfg(not(loom))]
const _: () = assert!(core::mem::size_of::<ZevrikAtomicSlot>() == 64);
#[cfg(not(loom))]
const _: () = assert!(core::mem::align_of::<ZevrikAtomicSlot>() == 64);

impl Default for ZevrikAtomicSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl ZevrikAtomicSlot {
    /// Creates a zeroed unoccupied 64-byte atomic slot.
    #[cfg(not(loom))]
    pub const fn new() -> Self {
        Self {
            seq_gen: AtomicU64::new(0),
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    /// Creates a zeroed unoccupied atomic slot instrumented by Loom.
    #[cfg(loom)]
    pub fn new() -> Self {
        Self {
            seq_gen: AtomicU64::new(0),
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    /// Current committed sequence generation (`even` when quiescent, `odd` during write).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.seq_gen.load(Ordering::Acquire)
    }

    /// Owner `session_id` (`0` if unclaimed). Write-once (`0 -> session_id`) over the table lifetime.
    #[inline]
    pub fn owner_session_id(&self) -> u64 {
        self.words[0].load(Ordering::Acquire)
    }

    /// Attempts to claim an unoccupied slot for `session_id` (`true` if owned by `session_id`).
    #[inline]
    fn try_claim_session(&self, session_id: u64) -> bool {
        let current = self.words[0].load(Ordering::Acquire);
        if current == session_id {
            return true;
        }
        if current != 0 {
            return false;
        }
        match self.words[0].compare_exchange(0, session_id, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => true,
            Err(actual) => actual == session_id,
        }
    }

    /// Multi-writer C++11/ARMv8-sound atomic seqlock update (`0` heap allocations).
    ///
    /// Weak-memory synchronization (Boehm, MSPC 2012 §4 "Fence-based Seqlock"):
    /// 1. `CAS(g -> g + 1, AcqRel)` acquires the previous writer's `Release` commit on `seq_gen`
    ///    so reading `words[1..7]` sees all prior writer mutations.
    /// 2. `fence(Ordering::Release)` sequenced *after* `seq_gen = g + 1` and *before* `words[1..7].store(Relaxed)`
    ///    synchronizes with the reader's `fence(Ordering::Acquire)` (sequenced *after* `words[1..7].load(Relaxed)`
    ///    and *before* `g2 = seq_gen.load(Relaxed)`). Under C++20/Rust `[atomics.fences]`, if a reader observes
    ///    any new `words[i]` written here, its `g2` load is guaranteed to observe `seq_gen >= g + 1 != g`,
    ///    preventing store-store / load-load tearing on weakly-ordered ARM64 (NVIDIA Grace) and RISC-V.
    /// 3. `words[0]` (`owner_session_id`) is write-once during `try_claim_session` and never rewritten here.
    /// 4. `seq_gen.store(g + 2, Ordering::Release)` publishes all `words[1..7]` before `g + 2` becomes visible
    ///    to the reader's initial `g1 = seq_gen.load(Ordering::Acquire)`.
    #[inline]
    pub fn write_with<F>(&self, session_id: u64, f: F) -> (ZevrikLinkState, u64)
    where
        F: FnOnce(Option<ZevrikLinkState>) -> ZevrikLinkState,
    {
        let g = loop {
            let cur = self.seq_gen.load(Ordering::Relaxed);
            if (cur & 1) != 0 {
                spin_loop_hint();
                continue;
            }
            if self
                .seq_gen
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break cur;
            }
            spin_loop_hint();
        };

        // Boehm MSPC 2012 Fence A: orders `seq_gen = g + 1` before all subsequent `words[1..7]` stores.
        fence(Ordering::Release);

        let prev = if g == 0 {
            None
        } else {
            let prev_words = [
                session_id,
                self.words[1].load(Ordering::Relaxed),
                self.words[2].load(Ordering::Relaxed),
                self.words[3].load(Ordering::Relaxed),
                self.words[4].load(Ordering::Relaxed),
                self.words[5].load(Ordering::Relaxed),
                self.words[6].load(Ordering::Relaxed),
            ];
            Some(ZevrikLinkState::unpack_words(prev_words))
        };

        let mut next = f(prev);
        next.session_id = session_id;
        let packed = next.pack_words();

        // `words[0]` is write-once (`session_id` established by `try_claim_session`); mutate only `words[1..7]`.
        self.words[1].store(packed[1], Ordering::Relaxed);
        self.words[2].store(packed[2], Ordering::Relaxed);
        self.words[3].store(packed[3], Ordering::Relaxed);
        self.words[4].store(packed[4], Ordering::Relaxed);
        self.words[5].store(packed[5], Ordering::Relaxed);
        self.words[6].store(packed[6], Ordering::Relaxed);

        let committed_gen = g + 2;
        self.seq_gen.store(committed_gen, Ordering::Release);
        (next, committed_gen)
    }

    /// Wait-free / lock-free optimistic seqlock read (`0` memory writes, `0` data-race UB, `< 50 ns` typical).
    #[inline]
    pub fn read_consistent(
        &self,
        max_spins: usize,
    ) -> Result<Option<(ZevrikLinkState, u64)>, SeqlockError> {
        for _ in 0..max_spins {
            let g1 = self.seq_gen.load(Ordering::Acquire);
            if g1 == 0 {
                return Ok(None);
            }
            if (g1 & 1) != 0 {
                spin_loop_hint();
                continue;
            }

            let words = [
                self.words[0].load(Ordering::Relaxed),
                self.words[1].load(Ordering::Relaxed),
                self.words[2].load(Ordering::Relaxed),
                self.words[3].load(Ordering::Relaxed),
                self.words[4].load(Ordering::Relaxed),
                self.words[5].load(Ordering::Relaxed),
                self.words[6].load(Ordering::Relaxed),
            ];

            // Boehm MSPC 2012 Fence B: synchronizes with writer's `fence(Release)` if any `words[i]`
            // observed a concurrent writer's store, forcing `g2` to observe `seq_gen >= g1 + 1`.
            fence(Ordering::Acquire);
            let g2 = self.seq_gen.load(Ordering::Relaxed);
            if g1 == g2 {
                return Ok(Some((ZevrikLinkState::unpack_words(words), g1)));
            }
            spin_loop_hint();
        }
        Err(SeqlockError::ReaderSpinExhausted)
    }
}

enum TableBacking {
    Heap(Box<[ZevrikAtomicSlot]>),
    #[cfg(all(unix, not(loom)))]
    Shm {
        region: ShmRegion,
        capacity: usize,
    },
}

/// Lock-free open-addressed table of 64-byte [`ZevrikAtomicSlot`]s.
///
/// Can reside in process heap memory (`ZevrikStateTable::new`) or in a POSIX shared-memory file
/// (`ZevrikStateTable::open_or_create_shm`) for zero-GIL cross-process sharing with Python Sionna 2.2.
pub struct ZevrikStateTable {
    backing: TableBacking,
    mask: usize,
}

impl core::fmt::Debug for ZevrikStateTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZevrikStateTable")
            .field("capacity", &self.capacity())
            .finish()
    }
}

impl ZevrikStateTable {
    /// Allocates an in-process cache-aligned seqlock table with `capacity` slots (power of two).
    pub fn new(capacity: usize) -> Result<Self, SeqlockError> {
        if capacity == 0 || !capacity.is_power_of_two() {
            return Err(SeqlockError::InvalidCapacity);
        }
        let mut vec = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            vec.push(ZevrikAtomicSlot::new());
        }
        Ok(Self {
            backing: TableBacking::Heap(vec.into_boxed_slice()),
            mask: capacity - 1,
        })
    }

    /// Maps a cross-process POSIX shared-memory seqlock table of `capacity` 64-byte slots.
    #[cfg(all(unix, not(loom)))]
    pub fn open_or_create_shm(
        path: impl AsRef<Path>,
        capacity: usize,
        reset_zero: bool,
    ) -> io::Result<Self> {
        if capacity == 0 || !capacity.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ZevrikStateTable capacity must be a non-zero power of two",
            ));
        }
        let byte_len = capacity * core::mem::size_of::<ZevrikAtomicSlot>();
        let region = ShmRegion::open_or_create(path, byte_len, reset_zero)?;
        Ok(Self {
            backing: TableBacking::Shm { region, capacity },
            mask: capacity - 1,
        })
    }

    /// Total slot capacity of the table (always a power of two).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots().len()
    }

    #[inline]
    fn slots(&self) -> &[ZevrikAtomicSlot] {
        match &self.backing {
            TableBacking::Heap(slots) => slots,
            #[cfg(all(unix, not(loom)))]
            TableBacking::Shm { region, capacity } => {
                // SAFETY: `region` is OS page-aligned (`>= 4096`, satisfying `align(64)`), mapped for
                // `capacity * 64` bytes, and `ZevrikAtomicSlot` contains solely `[AtomicU64; 8]` for
                // which all bit patterns (including zeroed kernel pages) are valid atomic representations.
                unsafe {
                    core::slice::from_raw_parts(
                        region.as_ptr().cast::<ZevrikAtomicSlot>(),
                        *capacity,
                    )
                }
            }
        }
    }

    /// SplitMix64 Fibonacci/Avalanche hash mixer preventing stride collisions across consecutive session IDs.
    #[inline]
    const fn hash_session(mut x: u64) -> usize {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) as usize
    }

    /// Publishes a complete [`ZevrikLinkState`] snapshot for `state.session_id` (`0` heap allocations).
    #[inline]
    pub fn publish(&self, state: ZevrikLinkState) -> Result<u64, SeqlockError> {
        let (_, gen) = self.upsert_with(state.session_id, |_| state)?;
        Ok(gen)
    }

    /// Atomically inserts or updates `session_id` via a partial-update closure (`0` heap allocations).
    ///
    /// Safe for concurrent multi-core updates (e.g., `Kymara` PHY on Core A + `Kovara` ISAC on Core C).
    #[inline]
    pub fn upsert_with<F>(
        &self,
        session_id: u64,
        f: F,
    ) -> Result<(ZevrikLinkState, u64), SeqlockError>
    where
        F: FnOnce(Option<ZevrikLinkState>) -> ZevrikLinkState,
    {
        if session_id == 0 {
            return Err(SeqlockError::ZeroSessionId);
        }
        let slots = self.slots();
        let base = Self::hash_session(session_id);
        let probes = MAX_LINEAR_PROBES.min(slots.len());

        for step in 0..probes {
            let idx = (base + step) & self.mask;
            let slot = &slots[idx];
            if slot.try_claim_session(session_id) {
                return Ok(slot.write_with(session_id, f));
            }
        }
        Err(SeqlockError::TableProbeExhausted)
    }

    /// Reads a verified, tear-free [`ZevrikLinkState`] for `session_id` (`0` memory writes, `0` allocs).
    #[inline]
    pub fn read_session(&self, session_id: u64) -> Result<(ZevrikLinkState, u64), SeqlockError> {
        self.read_session_bounded(session_id, 64)
    }

    /// Same as [`Self::read_session`] with a caller-configured spin cap.
    #[inline]
    pub fn read_session_bounded(
        &self,
        session_id: u64,
        max_spins_per_slot: usize,
    ) -> Result<(ZevrikLinkState, u64), SeqlockError> {
        if session_id == 0 {
            return Err(SeqlockError::ZeroSessionId);
        }
        let slots = self.slots();
        let base = Self::hash_session(session_id);
        let probes = MAX_LINEAR_PROBES.min(slots.len());

        for step in 0..probes {
            let idx = (base + step) & self.mask;
            let slot = &slots[idx];
            let owner = slot.owner_session_id();
            if owner == 0 {
                // Linear probe invariant: slots are never deleted once claimed, so `0` terminates search.
                return Err(SeqlockError::SessionNotFound);
            }
            if owner == session_id {
                return match slot.read_consistent(max_spins_per_slot)? {
                    Some(pair) => Ok(pair),
                    None => Err(SeqlockError::SessionNotFound),
                };
            }
        }
        Err(SeqlockError::SessionNotFound)
    }
}
