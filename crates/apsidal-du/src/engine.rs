//! Wasmtime Cranelift AOT engine configuration and `.cwasm` serialization for `Apsidal` Class-B DU dApps.

use std::fmt;

use wasmtime::{
    Config, Engine, InstanceAllocationStrategy, Module, OptLevel, PoolingAllocationConfig,
};

/// Embedded `#![no_std]` `wasm32-unknown-unknown` (`+simd128,+bulk-memory`) Joint Reflex dApp binary
/// compiled automatically from `crates/apsidal-sdk/src/lib.rs` during `build.rs`.
pub const EMBEDDED_REFLEX_DAPP_WASM: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/apsidal_reflex_guest.wasm"));

/// Errors returned by `Apsidal` Class-B DU sandbox engine and instance pool operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApsidalError {
    /// Invalid pool or memory configuration.
    InvalidConfiguration(&'static str),
    /// Wasmtime engine initialization or Cranelift compilation failure.
    WasmCompile(String),
    /// Precompiled `.cwasm` artifact deserialization failure.
    CwasmDeserialize(String),
    /// Guest module failed to instantiate inside the pooling allocator.
    Instantiation(String),
    /// Required guest export (`memory`, `apsidal_inbox_ptr`, `apsidal_outbox_ptr`, `infer_reflex_slot`) missing.
    MissingGuestExport(&'static str),
    /// Guest mailbox pointers overlap or fall outside bounded Wasm linear memory.
    InvalidMailboxBounds {
        inbox_offset: usize,
        outbox_offset: usize,
        memory_len: usize,
    },
    /// Requested active slot index exceeds `active_slots`.
    InvalidSlotIndex {
        slot_idx: usize,
        active_slots: usize,
    },
    /// Standby spare-instance ring is temporarily depleted (requires background replenishment).
    NoSparesAvailable,
    /// `ZevrikStateTable` lookup or update failed during cross-layer DU actuation.
    ZevrikSeqlock(zevrik_fabric::SeqlockError),
}

impl fmt::Display for ApsidalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(msg) => write!(f, "invalid Apsidal config: {msg}"),
            Self::WasmCompile(msg) => write!(f, "Apsidal Wasm compile error: {msg}"),
            Self::CwasmDeserialize(msg) => write!(f, "Apsidal .cwasm deserialize error: {msg}"),
            Self::Instantiation(msg) => write!(f, "Apsidal pool instantiation error: {msg}"),
            Self::MissingGuestExport(sym) => write!(f, "missing required dApp export `{sym}`"),
            Self::InvalidMailboxBounds {
                inbox_offset,
                outbox_offset,
                memory_len,
            } => write!(
                f,
                "invalid dApp mailbox bounds (inbox={inbox_offset}, outbox={outbox_offset}, mem_len={memory_len})"
            ),
            Self::InvalidSlotIndex {
                slot_idx,
                active_slots,
            } => write!(
                f,
                "slot_idx {slot_idx} out of range for active_slots={active_slots}"
            ),
            Self::NoSparesAvailable => {
                write!(f, "standby spare Wasm instance ring depleted before replenishment")
            }
            Self::ZevrikSeqlock(err) => write!(f, "Zevrik seqlock error: {err:?}"),
        }
    }
}

impl std::error::Error for ApsidalError {}

/// Real-time resource isolation parameters for an `Apsidal` Class-B O-RAN DU sandbox pool.
#[derive(Debug, Clone, Copy)]
pub struct ApsidalSandboxConfig {
    /// Number of active concurrent multi-tenant / slice dApp instances (`>= 1`).
    pub active_slots: usize,
    /// Number of pre-instantiated, page-warmed standby spare instances for `<200 ns` `0`-alloc swap on trap.
    pub spare_slots: usize,
    /// Deterministic Cranelift instruction fuel ceiling per 500 µs ($\mu=2$) TTI invocation.
    pub fuel_budget: u64,
    /// Hard linear memory ceiling per Wasm instance in bytes (default `256 KiB` = 4 Wasm pages).
    pub max_memory_bytes: usize,
    /// Enable Wasmtime's virtual-memory `PoolingAllocationConfig` slab arena (`true` in production).
    pub use_pooling_allocator: bool,
}

impl Default for ApsidalSandboxConfig {
    fn default() -> Self {
        Self {
            active_slots: 16,
            spare_slots: 64,
            fuel_budget: 50_000,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
        }
    }
}

/// Configured Wasmtime AOT engine enforcing SIMD128 determinism, instruction fuel preemption,
/// backtrace-free zero-overhead trap unwinding, and pre-allocated pooling memory slabs.
pub struct ApsidalEngine {
    engine: Engine,
    config: ApsidalSandboxConfig,
}

impl ApsidalEngine {
    /// Initializes a new [`ApsidalEngine`] sized for `config.active_slots + config.spare_slots`.
    pub fn new(config: ApsidalSandboxConfig) -> Result<Self, ApsidalError> {
        if config.active_slots == 0 {
            return Err(ApsidalError::InvalidConfiguration(
                "active_slots must be >= 1",
            ));
        }
        if config.fuel_budget == 0 {
            return Err(ApsidalError::InvalidConfiguration(
                "fuel_budget must be >= 1",
            ));
        }
        if config.max_memory_bytes < 128 * 1024 || config.max_memory_bytes % 65_536 != 0 {
            return Err(ApsidalError::InvalidConfiguration(
                "max_memory_bytes must be a multiple of 64 KiB Wasm pages and >= 128 KiB",
            ));
        }

        let mut wasm_cfg = Config::new();
        wasm_cfg.cranelift_opt_level(OptLevel::Speed);
        wasm_cfg.consume_fuel(true);
        wasm_cfg.wasm_simd(true);
        // Disable relaxed-SIMD so Wasm SIMD128 integer ops remain 100% deterministic across x86_64/ARM64.
        wasm_cfg.wasm_relaxed_simd(false);
        wasm_cfg.wasm_bulk_memory(true);
        wasm_cfg.wasm_multi_value(true);
        // Eliminate backtrace frame capture overhead and `Vec<Frame>` unwinding work on traps.
        wasm_cfg.wasm_backtrace_max_frames(None);
        wasm_cfg.max_wasm_stack(64 * 1024);
        wasm_cfg.parallel_compilation(true);

        if config.use_pooling_allocator {
            let total_slots = (config
                .active_slots
                .saturating_add(config.spare_slots)
                .saturating_add(8)) as u32;
            let mut pool = PoolingAllocationConfig::default();
            pool.total_core_instances(total_slots);
            pool.total_memories(total_slots);
            pool.total_tables(total_slots);
            pool.max_memory_size(config.max_memory_bytes);
            pool.max_memories_per_module(1);
            pool.max_tables_per_module(4);
            wasm_cfg.allocation_strategy(InstanceAllocationStrategy::Pooling(pool));
        }

        let engine =
            Engine::new(&wasm_cfg).map_err(|e| ApsidalError::WasmCompile(e.to_string()))?;
        Ok(Self { engine, config })
    }

    /// Underlying `wasmtime::Engine` reference.
    #[inline]
    pub fn raw_engine(&self) -> &Engine {
        &self.engine
    }

    /// Sandbox configuration parameters.
    #[inline]
    pub const fn config(&self) -> ApsidalSandboxConfig {
        self.config
    }

    /// JIT/AOT compiles raw `.wasm` bytes into an in-memory [`Module`].
    pub fn compile_wasm(&self, wasm_bytes: &[u8]) -> Result<Module, ApsidalError> {
        Module::new(&self.engine, wasm_bytes).map_err(|e| ApsidalError::WasmCompile(e.to_string()))
    }

    /// Precompiles `.wasm` bytes ahead-of-time into a serialized native Cranelift `.cwasm` image.
    ///
    /// Used by `Apsidal` SMO onboarding and `Collima` digital-twin RCU hot-swapping so real-time DU
    /// threads never invoke Cranelift compilation online.
    pub fn precompile_to_cwasm(&self, wasm_bytes: &[u8]) -> Result<Vec<u8>, ApsidalError> {
        self.engine
            .precompile_module(wasm_bytes)
            .map_err(|e| ApsidalError::WasmCompile(e.to_string()))
    }

    /// Precompiles the embedded `apsidal-sdk` Joint Reflex dApp into a native `.cwasm` image.
    pub fn precompile_embedded_reflex_cwasm(&self) -> Result<Vec<u8>, ApsidalError> {
        self.precompile_to_cwasm(EMBEDDED_REFLEX_DAPP_WASM)
    }

    /// Deserializes a verified Cranelift AOT `.cwasm` artifact in microsecond time without JIT compilation.
    ///
    /// # Safety
    ///
    /// `cwasm_bytes` must have been produced by [`Self::precompile_to_cwasm`] (or an identically
    /// configured [`ApsidalEngine`] on the same host ISA/version) and verified prior to loading.
    pub unsafe fn deserialize_cwasm(&self, cwasm_bytes: &[u8]) -> Result<Module, ApsidalError> {
        // SAFETY: Caller upholds that `cwasm_bytes` is a trusted Cranelift AOT image compiled for this `Engine`.
        unsafe { Module::deserialize(&self.engine, cwasm_bytes) }
            .map_err(|e| ApsidalError::CwasmDeserialize(e.to_string()))
    }
}
