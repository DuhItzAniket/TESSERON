//! Multi-profile TensorRT 10/11 engine bank (`LoS-Shallow`, `NLoS-DeepRx`, `HighDoppler-DeepRx`),
//! load-time tensor schema validator, per-stream execution contexts, and lifetime-bound CUDA Graphs.

#![forbid(unsafe_code)]

use core::cell::Cell;
use core::fmt;
use core::marker::PhantomData;
use std::fs;
use std::path::Path;

use zevrik_fabric::{
    KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX, KYMARA_ENGINE_LOS_SHALLOW, KYMARA_ENGINE_NLOS_DEEPRX,
};

use crate::ffi::{
    build_mock_plan, CudaError, RawCudaGraph, RawSlotBuffers, RawStream, RawTensorInfo,
    RawTrtContext, RawTrtEngine, TRT_DTYPE_F16, TRT_DTYPE_F32,
};
use crate::grid::{OfdmGridShape, SampleDtype};
use crate::slot::{CudaStream, InFlightSlot, KymaraSlotPool};

/// Maximum number of pre-loaded neural receiver profiles inside [`KymaraEngineBank`].
pub const NUM_KYMARA_PROFILES: usize = 3;

/// Strongly-typed neural receiver regime identifier matching `ApsidalReflexGrant::kymara_engine_id`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KymaraProfileId {
    /// Compact 2-ResBlock Shallow NRX for clear LoS (`~1/3` SM footprint; ETH/NVIDIA `arXiv:2603.09644`).
    LosShallow = KYMARA_ENGINE_LOS_SHALLOW,
    /// Site-specific 4-ResBlock dilated DeepRx for sudden Fresnel NLoS multipath (`arXiv:2611.13490`).
    NlosDeepRx = KYMARA_ENGINE_NLOS_DEEPRX,
    /// Pilot-correlation `[Y, H_raw]` DeepRx for high-Doppler (`30+ m/s`) vehicular/UAV channels.
    HighDopplerDeepRx = KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX,
}

impl KymaraProfileId {
    /// Maps raw `u8` (`ApsidalReflexGrant::kymara_engine_id`) safely to a valid profile (defaults to `NlosDeepRx` on unknown IDs).
    #[inline]
    pub const fn from_u8_lossy(id: u8) -> Self {
        match id {
            KYMARA_ENGINE_LOS_SHALLOW => Self::LosShallow,
            KYMARA_ENGINE_NLOS_DEEPRX => Self::NlosDeepRx,
            KYMARA_ENGINE_HIGH_DOPPLER_DEEPRX => Self::HighDopplerDeepRx,
            _ => Self::NlosDeepRx,
        }
    }

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// Expected input/output tensor schema validated strictly at engine deserialization time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSchema {
    pub iq_tensor_name: &'static str,
    pub llr_tensor_name: &'static str,
    pub shape: OfdmGridShape,
    pub dtype: SampleDtype,
}

impl EngineSchema {
    /// Standard TESSERON 5G/6G PUSCH contract (`iq_grid` -> `llrs`).
    #[inline]
    pub const fn for_pusch(shape: OfdmGridShape, dtype: SampleDtype) -> Self {
        Self {
            iq_tensor_name: "iq_grid",
            llr_tensor_name: "llrs",
            shape,
            dtype,
        }
    }
}

/// Errors produced during TensorRT engine load, schema validation, or enqueueing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    IoError(String),
    Cuda(CudaError),
    RankMismatch {
        tensor: &'static str,
        expected: i32,
        actual: i32,
    },
    DimensionMismatch {
        tensor: &'static str,
        expected: [i64; 4],
        actual: [i64; 4],
    },
    DirectionMismatch {
        tensor: &'static str,
        expected_input: bool,
    },
    DtypeMismatch {
        tensor: &'static str,
        expected: SampleDtype,
        actual_code: u8,
    },
    SlotCompatibilityMismatch,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for EngineError {}

/// Validated RAII TensorRT `ICudaEngine` bound to a verified [`EngineSchema`].
pub struct KymaraTrtEngine {
    raw: RawTrtEngine,
    schema: EngineSchema,
    profile: KymaraProfileId,
}

impl KymaraTrtEngine {
    /// Loads and validates a serialized TensorRT `.engine` file from disk.
    pub fn from_plan_file(
        path: impl AsRef<Path>,
        schema: EngineSchema,
        profile: KymaraProfileId,
    ) -> Result<Self, EngineError> {
        let bytes = fs::read(path.as_ref()).map_err(|e| EngineError::IoError(e.to_string()))?;
        Self::from_plan_bytes(&bytes, schema, profile)
    }

    /// Deserializes and validates a TensorRT `.engine` plan byte slice against `schema`.
    pub fn from_plan_bytes(
        plan_bytes: &[u8],
        schema: EngineSchema,
        profile: KymaraProfileId,
    ) -> Result<Self, EngineError> {
        let raw = RawTrtEngine::from_plan_bytes(plan_bytes).map_err(EngineError::Cuda)?;

        let iq_info = raw
            .tensor_info(schema.iq_tensor_name)
            .map_err(EngineError::Cuda)?;
        Self::validate_tensor(
            schema.iq_tensor_name,
            &iq_info,
            true,
            schema.shape.expected_iq_dims(),
            schema.dtype,
        )?;

        let llr_info = raw
            .tensor_info(schema.llr_tensor_name)
            .map_err(EngineError::Cuda)?;
        Self::validate_tensor(
            schema.llr_tensor_name,
            &llr_info,
            false,
            schema.shape.expected_llr_dims(),
            schema.dtype,
        )?;

        Ok(Self {
            raw,
            schema,
            profile,
        })
    }

    fn validate_tensor(
        name: &'static str,
        info: &RawTensorInfo,
        expect_input: bool,
        expected_dims: [i64; 4],
        expected_dtype: SampleDtype,
    ) -> Result<(), EngineError> {
        if (info.is_input != 0) != expect_input {
            return Err(EngineError::DirectionMismatch {
                tensor: name,
                expected_input: expect_input,
            });
        }
        if info.nb_dims != 4 {
            return Err(EngineError::RankMismatch {
                tensor: name,
                expected: 4,
                actual: info.nb_dims,
            });
        }
        let expected_code = match expected_dtype {
            SampleDtype::F32 => TRT_DTYPE_F32,
            SampleDtype::F16 => TRT_DTYPE_F16,
        };
        if info.dtype != expected_code {
            return Err(EngineError::DtypeMismatch {
                tensor: name,
                expected: expected_dtype,
                actual_code: info.dtype,
            });
        }
        let actual = [info.dims[0], info.dims[1], info.dims[2], info.dims[3]];
        // Accept dynamic batch `-1` at `dims[0]` when spatial dimensions `dims[1..4]` match!
        let batch_ok = actual[0] == expected_dims[0] || actual[0] == -1;
        if !batch_ok
            || actual[1] != expected_dims[1]
            || actual[2] != expected_dims[2]
            || actual[3] != expected_dims[3]
        {
            return Err(EngineError::DimensionMismatch {
                tensor: name,
                expected: expected_dims,
                actual,
            });
        }
        Ok(())
    }

    /// Creates a per-stream RAII [`TrtExecContext`] tied to `'engine` (statically preventing engine UAF).
    pub fn create_context(&self) -> Result<TrtExecContext<'_>, EngineError> {
        let raw = RawTrtContext::new(
            &self.raw,
            self.schema.iq_tensor_name,
            self.schema.llr_tensor_name,
        )
        .map_err(EngineError::Cuda)?;
        Ok(TrtExecContext {
            raw,
            engine: self,
            _not_sync: PhantomData,
        })
    }

    #[inline]
    pub const fn schema(&self) -> &EngineSchema {
        &self.schema
    }

    #[inline]
    pub const fn profile(&self) -> KymaraProfileId {
        self.profile
    }
}

/// Per-stream TensorRT `IExecutionContext` (`!Sync` so concurrent `enqueueV3` calls on one context cannot race).
pub struct TrtExecContext<'engine> {
    raw: RawTrtContext,
    engine: &'engine KymaraTrtEngine,
    _not_sync: PhantomData<Cell<()>>,
}

impl<'engine> TrtExecContext<'engine> {
    /// Zero-copy `setTensorAddress` + `enqueueV3` onto `stream` for an [`InFlightSlot`].
    #[inline]
    pub fn enqueue_slot(
        &mut self,
        slot: &mut InFlightSlot<'_>,
        stream: &CudaStream,
    ) -> Result<(), EngineError> {
        if slot.shape() != self.engine.schema.shape || slot.dtype() != self.engine.schema.dtype {
            return Err(EngineError::SlotCompatibilityMismatch);
        }
        slot.profile_id = self.engine.profile as u8;
        self.raw
            .enqueue_v3(&slot.pool.buffers[slot.slot_id], &stream.raw)
            .map_err(EngineError::Cuda)
    }

    /// Pre-captures `[H2D -> TensorRT enqueueV3 -> D2H]` for `slot_index` in `pool` onto an
    /// executable [`CapturedSlotGraph`], binding lifetimes `'engine` and `'pool` at compile time.
    pub fn capture_slot_graph<'pool>(
        &mut self,
        pool: &'pool KymaraSlotPool,
        slot_index: usize,
        stream: &CudaStream,
    ) -> Result<CapturedSlotGraph<'engine, 'pool>, EngineError> {
        if pool.shape() != self.engine.schema.shape
            || pool.dtype() != self.engine.schema.dtype
            || slot_index >= pool.capacity()
        {
            return Err(EngineError::SlotCompatibilityMismatch);
        }
        let raw = self
            .raw
            .capture_slot_graph(&pool.buffers[slot_index], &stream.raw)
            .map_err(EngineError::Cuda)?;
        Ok(CapturedSlotGraph {
            raw,
            engine: self.engine,
            pool,
            slot_index,
        })
    }
}

/// Executable CUDA Graph (`cudaGraphExec_t`) encapsulating `[H2D + TensorRT enqueueV3 + D2H]`
/// for one `(KymaraTrtEngine, KymaraSlotPool, slot_index)` tuple.
pub struct CapturedSlotGraph<'engine, 'pool> {
    raw: RawCudaGraph,
    engine: &'engine KymaraTrtEngine,
    pool: &'pool KymaraSlotPool,
    slot_index: usize,
}

impl<'engine, 'pool> CapturedSlotGraph<'engine, 'pool> {
    #[inline]
    pub const fn slot_index(&self) -> usize {
        self.slot_index
    }

    #[inline]
    pub const fn profile_id(&self) -> u8 {
        self.engine.profile as u8
    }

    #[inline]
    pub const fn pool(&self) -> &'pool KymaraSlotPool {
        self.pool
    }

    #[inline]
    pub(crate) fn raw_launch(
        &self,
        slot_buf: &RawSlotBuffers,
        stream: &RawStream,
    ) -> Result<(), CudaError> {
        self.raw.launch(slot_buf, stream)
    }
}

/// Zero-allocation multi-profile bank holding pre-validated `[LoS-Shallow, NLoS-DeepRx, HighDoppler-DeepRx]`
/// TensorRT engines for instantaneous per-slot switching driven by `ApsidalReflexGrant`.
pub struct KymaraEngineBank {
    engines: [KymaraTrtEngine; NUM_KYMARA_PROFILES],
}

impl KymaraEngineBank {
    /// Constructs a 3-profile engine bank verifying all three engines share identical OFDM grid shape & dtype.
    pub fn new(
        los_shallow: KymaraTrtEngine,
        nlos_deeprx: KymaraTrtEngine,
        high_doppler_deeprx: KymaraTrtEngine,
    ) -> Result<Self, EngineError> {
        let base_shape = los_shallow.schema.shape;
        let base_dtype = los_shallow.schema.dtype;
        if nlos_deeprx.schema.shape != base_shape
            || nlos_deeprx.schema.dtype != base_dtype
            || high_doppler_deeprx.schema.shape != base_shape
            || high_doppler_deeprx.schema.dtype != base_dtype
        {
            return Err(EngineError::SlotCompatibilityMismatch);
        }
        Ok(Self {
            engines: [los_shallow, nlos_deeprx, high_doppler_deeprx],
        })
    }

    /// Builds a deterministic 3-profile mock bank for CPU CI / unit verification (`LoS=1.8x`, `NLoS=3.4x`, `HighDoppler=3.9x` LLR scaling).
    pub fn build_mock_bank(shape: OfdmGridShape, dtype: SampleDtype) -> Result<Self, EngineError> {
        let schema = EngineSchema::for_pusch(shape, dtype);
        let los = KymaraTrtEngine::from_plan_bytes(
            &build_mock_plan(shape, dtype, 180),
            schema.clone(),
            KymaraProfileId::LosShallow,
        )?;
        let nlos = KymaraTrtEngine::from_plan_bytes(
            &build_mock_plan(shape, dtype, 340),
            schema.clone(),
            KymaraProfileId::NlosDeepRx,
        )?;
        let doppler = KymaraTrtEngine::from_plan_bytes(
            &build_mock_plan(shape, dtype, 390),
            schema,
            KymaraProfileId::HighDopplerDeepRx,
        )?;
        Self::new(los, nlos, doppler)
    }

    #[inline]
    pub fn engine(&self, profile: KymaraProfileId) -> &KymaraTrtEngine {
        &self.engines[profile.as_index()]
    }

    #[inline]
    pub const fn shape(&self) -> OfdmGridShape {
        self.engines[0].schema.shape
    }

    #[inline]
    pub const fn dtype(&self) -> SampleDtype {
        self.engines[0].schema.dtype
    }
}
