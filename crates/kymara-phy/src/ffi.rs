//! Audited hardware FFI boundary for CUDA Runtime DMA, CUDA Graphs, and TensorRT 10/11 (`enqueueV3`).
//!
//! ALL `unsafe` code inside `kymara-phy` is strictly isolated to this single module.
//! Every `unsafe` block carries an explicit `// SAFETY:` proof checked by Clippy.

#![allow(unsafe_code)]

use core::cell::UnsafeCell;
#[cfg(feature = "cuda-trt")]
use core::ffi::c_void;
use core::fmt;
#[cfg(feature = "cuda-trt")]
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::grid::{OfdmGridShape, SampleDtype, F16};

/// TensorRT C-ABI scalar dtype codes matching `cpp/kymara_trt_shim.h`.
pub const TRT_DTYPE_F32: u8 = 0;
pub const TRT_DTYPE_F16: u8 = 1;
pub const TRT_DTYPE_INT8: u8 = 2;

/// Mock serialized plan magic header (`*b"KYMMOCK1"`).
pub const MOCK_PLAN_MAGIC: [u8; 8] = *b"KYMMOCK1";

/// Error returned by CUDA Runtime, CUDA Graph capture/launch, or TensorRT C-ABI calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    pub code: i32,
    pub context: &'static str,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Kymara CUDA/TRT error {} in {}", self.code, self.context)
    }
}

impl std::error::Error for CudaError {}

/// Raw TensorRT tensor metadata queried at engine load time.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawTensorInfo {
    pub nb_dims: i32,
    pub dims: [i64; 8],
    pub dtype: u8,
    pub is_input: u8,
    pub _pad: [u8; 6],
}

// ============================================================================
// 1. Real NVIDIA CUDA Runtime + TensorRT 10/11 + CUDA Graph Backend
// ============================================================================

#[cfg(feature = "cuda-trt")]
mod imp {
    use super::*;
    use std::ffi::CString;

    const CUDA_SUCCESS: i32 = 0;
    const CUDA_ERROR_NOT_READY: i32 = 600;
    const CUDA_HOST_ALLOC_DEFAULT: u32 = 0x00;
    const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
    const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;
    const CUDA_MEMCPY_H2D: i32 = 1;
    const CUDA_MEMCPY_D2H: i32 = 2;

    #[repr(C)]
    struct KymaraTrtEngineHandle {
        _priv: [u8; 0],
    }
    #[repr(C)]
    struct KymaraTrtContextHandle {
        _priv: [u8; 0],
    }
    #[repr(C)]
    struct KymaraCudaGraphHandle {
        _priv: [u8; 0],
    }

    extern "C" {
        fn cudaHostAlloc(p_host: *mut *mut c_void, size: usize, flags: u32) -> i32;
        fn cudaFreeHost(ptr: *mut c_void) -> i32;
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        fn cudaStreamCreateWithFlags(p_stream: *mut *mut c_void, flags: u32) -> i32;
        fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        fn cudaEventDestroy(event: *mut c_void) -> i32;
        fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaEventSynchronize(event: *mut c_void) -> i32;
        fn cudaEventQuery(event: *mut c_void) -> i32;

        fn kymara_trt_engine_deserialize(
            plan_data: *const c_void,
            plan_size: usize,
            out_engine: *mut *mut KymaraTrtEngineHandle,
        ) -> i32;
        fn kymara_trt_engine_destroy(engine: *mut KymaraTrtEngineHandle);
        fn kymara_trt_engine_get_tensor_info(
            engine: *const KymaraTrtEngineHandle,
            tensor_name: *const i8,
            out_info: *mut RawTensorInfo,
        ) -> i32;
        fn kymara_trt_context_create(
            engine: *const KymaraTrtEngineHandle,
            out_ctx: *mut *mut KymaraTrtContextHandle,
        ) -> i32;
        fn kymara_trt_context_destroy(ctx: *mut KymaraTrtContextHandle);
        fn kymara_trt_context_enqueue_v3(
            ctx: *mut KymaraTrtContextHandle,
            iq_tensor_name: *const i8,
            iq_device_ptr: *mut c_void,
            llr_tensor_name: *const i8,
            llr_device_ptr: *mut c_void,
            cuda_stream: *mut c_void,
        ) -> i32;
        fn kymara_trt_capture_slot_graph(
            ctx: *mut KymaraTrtContextHandle,
            cuda_stream: *mut c_void,
            iq_tensor_name: *const i8,
            iq_host_pinned_ptr: *const c_void,
            iq_device_ptr: *mut c_void,
            iq_bytes: usize,
            llr_tensor_name: *const i8,
            llr_device_ptr: *mut c_void,
            llr_host_pinned_ptr: *mut c_void,
            llr_bytes: usize,
            out_graph: *mut *mut KymaraCudaGraphHandle,
        ) -> i32;
        fn kymara_trt_launch_slot_graph(
            graph: *mut KymaraCudaGraphHandle,
            cuda_stream: *mut c_void,
        ) -> i32;
        fn kymara_trt_graph_destroy(graph: *mut KymaraCudaGraphHandle);
    }

    #[inline]
    fn check(code: i32, context: &'static str) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError { code, context })
        }
    }

    pub(crate) struct RawStream {
        ptr: NonNull<c_void>,
    }

    // SAFETY: Non-blocking CUDA stream handles are thread-safe when enqueues are ordered per stream.
    unsafe impl Send for RawStream {}
    // SAFETY: Immutable stream handle sharing across threads is supported by CUDA 12+.
    unsafe impl Sync for RawStream {}

    impl RawStream {
        pub(crate) fn new() -> Result<Self, CudaError> {
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` is a valid stack output pointer for `cudaStreamCreateWithFlags`.
            let code = unsafe { cudaStreamCreateWithFlags(&mut raw, CUDA_STREAM_NON_BLOCKING) };
            check(code, "cudaStreamCreateWithFlags")?;
            let ptr = NonNull::new(raw).ok_or(CudaError {
                code: -1,
                context: "cudaStreamCreateWithFlags returned null",
            })?;
            Ok(Self { ptr })
        }

        #[inline]
        pub(crate) fn raw_addr(&self) -> usize {
            self.ptr.as_ptr() as usize
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is a live CUDA stream created in `RawStream::new`.
            let code = unsafe { cudaStreamSynchronize(self.ptr.as_ptr()) };
            check(code, "cudaStreamSynchronize")
        }
    }

    impl Drop for RawStream {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` is owned uniquely by `self` and destroyed once on drop.
            let _ = unsafe { cudaStreamDestroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawEvent {
        ptr: NonNull<c_void>,
    }

    // SAFETY: CUDA events are thread-safe runtime handles.
    unsafe impl Send for RawEvent {}
    // SAFETY: `cudaEventQuery` and `cudaEventSynchronize` are thread-safe on shared `&RawEvent`.
    unsafe impl Sync for RawEvent {}

    impl RawEvent {
        pub(crate) fn new() -> Result<Self, CudaError> {
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` is a valid stack output pointer.
            let code = unsafe { cudaEventCreateWithFlags(&mut raw, CUDA_EVENT_DISABLE_TIMING) };
            check(code, "cudaEventCreateWithFlags")?;
            let ptr = NonNull::new(raw).ok_or(CudaError {
                code: -1,
                context: "cudaEventCreateWithFlags returned null",
            })?;
            Ok(Self { ptr })
        }

        pub(crate) fn record(&self, stream: &RawStream) -> Result<(), CudaError> {
            // SAFETY: Both event and stream handles are live CUDA objects.
            let code = unsafe { cudaEventRecord(self.ptr.as_ptr(), stream.ptr.as_ptr()) };
            check(code, "cudaEventRecord")
        }

        pub(crate) fn query_ready(&self) -> Result<bool, CudaError> {
            // SAFETY: `self.ptr` is a live CUDA event handle.
            let code = unsafe { cudaEventQuery(self.ptr.as_ptr()) };
            if code == CUDA_SUCCESS {
                Ok(true)
            } else if code == CUDA_ERROR_NOT_READY {
                Ok(false)
            } else {
                Err(CudaError {
                    code,
                    context: "cudaEventQuery",
                })
            }
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is a live CUDA event handle.
            let code = unsafe { cudaEventSynchronize(self.ptr.as_ptr()) };
            check(code, "cudaEventSynchronize")
        }
    }

    impl Drop for RawEvent {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` is owned uniquely by `self`.
            let _ = unsafe { cudaEventDestroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawSlotBuffers {
        iq_host: NonNull<u8>,
        llr_host: NonNull<u8>,
        iq_dev: NonNull<c_void>,
        llr_dev: NonNull<c_void>,
        iq_elems: usize,
        llr_elems: usize,
        dtype: SampleDtype,
        done_event: RawEvent,
        leased: AtomicBool,
    }

    // SAFETY: Exclusive host/device buffer access is enforced by `KymaraSlot` typestates and `leased`.
    unsafe impl Send for RawSlotBuffers {}
    // SAFETY: See `Send` invariant above.
    unsafe impl Sync for RawSlotBuffers {}

    impl RawSlotBuffers {
        pub(crate) fn new(shape: OfdmGridShape, dtype: SampleDtype) -> Result<Self, CudaError> {
            let iq_bytes = shape.iq_bytes(dtype);
            let llr_bytes = shape.llr_bytes(dtype);
            let done_event = RawEvent::new()?;

            let mut iq_h: *mut c_void = core::ptr::null_mut();
            // SAFETY: Allocates page-locked host memory of `iq_bytes` bytes.
            check(
                unsafe { cudaHostAlloc(&mut iq_h, iq_bytes, CUDA_HOST_ALLOC_DEFAULT) },
                "cudaHostAlloc(iq)",
            )?;

            let mut llr_h: *mut c_void = core::ptr::null_mut();
            // SAFETY: Allocates page-locked host memory of `llr_bytes` bytes.
            if let Err(e) = check(
                unsafe { cudaHostAlloc(&mut llr_h, llr_bytes, CUDA_HOST_ALLOC_DEFAULT) },
                "cudaHostAlloc(llr)",
            ) {
                // SAFETY: `iq_h` succeeded above and must be freed on error unwind.
                let _ = unsafe { cudaFreeHost(iq_h) };
                return Err(e);
            }

            let mut iq_d: *mut c_void = core::ptr::null_mut();
            // SAFETY: Allocates GPU device memory of `iq_bytes` bytes.
            if let Err(e) = check(unsafe { cudaMalloc(&mut iq_d, iq_bytes) }, "cudaMalloc(iq)") {
                // SAFETY: Clean up prior pinned allocations.
                let _ = unsafe { cudaFreeHost(llr_h) };
                let _ = unsafe { cudaFreeHost(iq_h) };
                return Err(e);
            }

            let mut llr_d: *mut c_void = core::ptr::null_mut();
            // SAFETY: Allocates GPU device memory of `llr_bytes` bytes.
            if let Err(e) = check(
                unsafe { cudaMalloc(&mut llr_d, llr_bytes) },
                "cudaMalloc(llr)",
            ) {
                // SAFETY: Clean up prior allocations.
                let _ = unsafe { cudaFree(iq_d) };
                let _ = unsafe { cudaFreeHost(llr_h) };
                let _ = unsafe { cudaFreeHost(iq_h) };
                return Err(e);
            }

            // Zero-initialize page-locked buffers once at startup.
            // SAFETY: Pointers are freshly allocated for `iq_bytes` and `llr_bytes`.
            unsafe {
                core::ptr::write_bytes(iq_h.cast::<u8>(), 0, iq_bytes);
                core::ptr::write_bytes(llr_h.cast::<u8>(), 0, llr_bytes);
            }

            Ok(Self {
                iq_host: NonNull::new(iq_h.cast::<u8>()).unwrap(),
                llr_host: NonNull::new(llr_h.cast::<u8>()).unwrap(),
                iq_dev: NonNull::new(iq_d).unwrap(),
                llr_dev: NonNull::new(llr_d).unwrap(),
                iq_elems: shape.iq_element_count(),
                llr_elems: shape.llr_element_count(),
                dtype,
                done_event,
                leased: AtomicBool::new(false),
            })
        }

        #[inline]
        pub(crate) fn acquire_lease(&self) {
            let was_leased = self.leased.swap(true, Ordering::Acquire);
            assert!(!was_leased, "Kymara slot double-lease invariant violation");
        }

        #[inline]
        pub(crate) fn release_lease(&self) {
            self.leased.store(false, Ordering::Release);
        }

        #[inline]
        pub(crate) fn raw_iq_bytes(&self) -> &[u8] {
            // SAFETY: Called only in `HostPinned` typestate when no H2D DMA is active.
            unsafe {
                core::slice::from_raw_parts(
                    self.iq_host.as_ptr(),
                    self.iq_elems * self.dtype.byte_width(),
                )
            }
        }

        #[inline]
        pub(crate) fn iq_f32_slice(&self) -> &[f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot dtype is F16, not F32");
            // SAFETY: `cudaHostAlloc` returns page/cache-aligned memory; called in `HostPinned` state.
            unsafe {
                core::slice::from_raw_parts(self.iq_host.as_ptr().cast::<f32>(), self.iq_elems)
            }
        }

        #[inline]
        #[allow(clippy::mut_from_ref)]
        pub(crate) fn iq_f32_mut_slice(&self) -> &mut [f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot dtype is F16, not F32");
            // SAFETY: Caller (`PinnedSlot::as_iq_mut_slice(&mut self)`) holds the unique affine lease.
            unsafe {
                core::slice::from_raw_parts_mut(self.iq_host.as_ptr().cast::<f32>(), self.iq_elems)
            }
        }

        #[inline]
        pub(crate) fn iq_f16_slice(&self) -> &[F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot dtype is F32, not F16");
            // SAFETY: Called only in `HostPinned` state.
            unsafe {
                core::slice::from_raw_parts(self.iq_host.as_ptr().cast::<F16>(), self.iq_elems)
            }
        }

        #[inline]
        #[allow(clippy::mut_from_ref)]
        pub(crate) fn iq_f16_mut_slice(&self) -> &mut [F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot dtype is F32, not F16");
            // SAFETY: Caller (`PinnedSlot::as_iq_f16_mut_slice(&mut self)`) holds the unique affine lease.
            unsafe {
                core::slice::from_raw_parts_mut(self.iq_host.as_ptr().cast::<F16>(), self.iq_elems)
            }
        }

        #[inline]
        pub(crate) fn llr_f32_slice(&self) -> &[f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot dtype is F16, not F32");
            // SAFETY: Called only in `CompletedSlot` state after `done_event` synchronization.
            unsafe {
                core::slice::from_raw_parts(self.llr_host.as_ptr().cast::<f32>(), self.llr_elems)
            }
        }

        #[inline]
        pub(crate) fn llr_f16_slice(&self) -> &[F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot dtype is F32, not F16");
            // SAFETY: Called only in `CompletedSlot` state after `done_event` synchronization.
            unsafe {
                core::slice::from_raw_parts(self.llr_host.as_ptr().cast::<F16>(), self.llr_elems)
            }
        }

        pub(crate) fn submit_h2d(&self, stream: &RawStream) -> Result<(), CudaError> {
            let bytes = self.iq_elems * self.dtype.byte_width();
            // SAFETY: `iq_host` is page-locked and `iq_dev` is valid device memory of `bytes` length.
            let code = unsafe {
                cudaMemcpyAsync(
                    self.iq_dev.as_ptr(),
                    self.iq_host.as_ptr().cast::<c_void>(),
                    bytes,
                    CUDA_MEMCPY_H2D,
                    stream.ptr.as_ptr(),
                )
            };
            check(code, "cudaMemcpyAsync(H2D)")?;
            self.done_event.record(stream)
        }

        pub(crate) fn enqueue_d2h(&self, stream: &RawStream) -> Result<(), CudaError> {
            let bytes = self.llr_elems * self.dtype.byte_width();
            // SAFETY: `llr_host` is page-locked and `llr_dev` is valid device memory of `bytes` length.
            let code = unsafe {
                cudaMemcpyAsync(
                    self.llr_host.as_ptr().cast::<c_void>(),
                    self.llr_dev.as_ptr(),
                    bytes,
                    CUDA_MEMCPY_D2H,
                    stream.ptr.as_ptr(),
                )
            };
            check(code, "cudaMemcpyAsync(D2H)")?;
            self.done_event.record(stream)
        }

        #[inline]
        pub(crate) fn is_ready(&self) -> Result<bool, CudaError> {
            self.done_event.query_ready()
        }

        #[inline]
        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            self.done_event.synchronize()
        }
    }

    impl Drop for RawSlotBuffers {
        fn drop(&mut self) {
            // SAFETY: All four pointers were allocated in `RawSlotBuffers::new` and belong exclusively to `self`.
            unsafe {
                let _ = cudaFree(self.llr_dev.as_ptr());
                let _ = cudaFree(self.iq_dev.as_ptr());
                let _ = cudaFreeHost(self.llr_host.as_ptr().cast::<c_void>());
                let _ = cudaFreeHost(self.iq_host.as_ptr().cast::<c_void>());
            }
        }
    }

    pub(crate) struct RawTrtEngine {
        ptr: NonNull<KymaraTrtEngineHandle>,
    }

    // SAFETY: TensorRT `ICudaEngine` is immutable after deserialization and thread-safe across contexts.
    unsafe impl Send for RawTrtEngine {}
    // SAFETY: Concurrent `createExecutionContext` and tensor queries on `ICudaEngine` are thread-safe.
    unsafe impl Sync for RawTrtEngine {}

    impl RawTrtEngine {
        pub(crate) fn from_plan_bytes(bytes: &[u8]) -> Result<Self, CudaError> {
            if bytes.is_empty() {
                return Err(CudaError {
                    code: -1,
                    context: "empty TensorRT engine plan",
                });
            }
            let mut out: *mut KymaraTrtEngineHandle = core::ptr::null_mut();
            // SAFETY: `bytes` slice is valid for `bytes.len()` during deserialization.
            let rc = unsafe {
                kymara_trt_engine_deserialize(
                    bytes.as_ptr().cast::<c_void>(),
                    bytes.len(),
                    &mut out,
                )
            };
            if rc != 0 || out.is_null() {
                return Err(CudaError {
                    code: rc,
                    context: "kymara_trt_engine_deserialize",
                });
            }
            Ok(Self {
                ptr: NonNull::new(out).unwrap(),
            })
        }

        pub(crate) fn tensor_info(&self, name: &str) -> Result<RawTensorInfo, CudaError> {
            let cname = CString::new(name).map_err(|_| CudaError {
                code: -10,
                context: "invalid tensor CString",
            })?;
            let mut info = RawTensorInfo::default();
            // SAFETY: `self.ptr` and `cname` are valid non-null pointers.
            let rc = unsafe {
                kymara_trt_engine_get_tensor_info(self.ptr.as_ptr(), cname.as_ptr(), &mut info)
            };
            if rc != 0 {
                return Err(CudaError {
                    code: rc,
                    context: "kymara_trt_engine_get_tensor_info",
                });
            }
            Ok(info)
        }
    }

    impl Drop for RawTrtEngine {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was created by `kymara_trt_engine_deserialize`.
            unsafe { kymara_trt_engine_destroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawTrtContext {
        ptr: NonNull<KymaraTrtContextHandle>,
        iq_cname: CString,
        llr_cname: CString,
    }

    // SAFETY: A TensorRT `IExecutionContext` can move across threads when used by one stream at a time (`!Sync`).
    unsafe impl Send for RawTrtContext {}

    impl RawTrtContext {
        pub(crate) fn new(
            engine: &RawTrtEngine,
            iq_name: &str,
            llr_name: &str,
        ) -> Result<Self, CudaError> {
            let iq_cname = CString::new(iq_name).map_err(|_| CudaError {
                code: -10,
                context: "iq_name CString",
            })?;
            let llr_cname = CString::new(llr_name).map_err(|_| CudaError {
                code: -10,
                context: "llr_name CString",
            })?;
            let mut out: *mut KymaraTrtContextHandle = core::ptr::null_mut();
            // SAFETY: `engine.ptr` is a live `ICudaEngine`.
            let rc = unsafe { kymara_trt_context_create(engine.ptr.as_ptr(), &mut out) };
            if rc != 0 || out.is_null() {
                return Err(CudaError {
                    code: rc,
                    context: "kymara_trt_context_create",
                });
            }
            Ok(Self {
                ptr: NonNull::new(out).unwrap(),
                iq_cname,
                llr_cname,
            })
        }

        pub(crate) fn enqueue_v3(
            &mut self,
            slot: &RawSlotBuffers,
            stream: &RawStream,
        ) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` has exclusive `&mut` access; device buffers and stream are live.
            let rc = unsafe {
                kymara_trt_context_enqueue_v3(
                    self.ptr.as_ptr(),
                    self.iq_cname.as_ptr(),
                    slot.iq_dev.as_ptr(),
                    self.llr_cname.as_ptr(),
                    slot.llr_dev.as_ptr(),
                    stream.ptr.as_ptr(),
                )
            };
            if rc != 0 {
                return Err(CudaError {
                    code: rc,
                    context: "kymara_trt_context_enqueue_v3",
                });
            }
            Ok(())
        }

        pub(crate) fn capture_slot_graph(
            &mut self,
            slot: &RawSlotBuffers,
            stream: &RawStream,
        ) -> Result<RawCudaGraph, CudaError> {
            let iq_bytes = slot.iq_elems * slot.dtype.byte_width();
            let llr_bytes = slot.llr_elems * slot.dtype.byte_width();
            let mut out: *mut KymaraCudaGraphHandle = core::ptr::null_mut();
            // SAFETY: Captures `[H2D -> enqueueV3 -> D2H]` over page-locked and device buffers owned by `slot`.
            let rc = unsafe {
                kymara_trt_capture_slot_graph(
                    self.ptr.as_ptr(),
                    stream.ptr.as_ptr(),
                    self.iq_cname.as_ptr(),
                    slot.iq_host.as_ptr().cast::<c_void>(),
                    slot.iq_dev.as_ptr(),
                    iq_bytes,
                    self.llr_cname.as_ptr(),
                    slot.llr_dev.as_ptr(),
                    slot.llr_host.as_ptr().cast::<c_void>(),
                    llr_bytes,
                    &mut out,
                )
            };
            if rc != 0 || out.is_null() {
                return Err(CudaError {
                    code: rc,
                    context: "kymara_trt_capture_slot_graph",
                });
            }
            Ok(RawCudaGraph {
                ptr: NonNull::new(out).unwrap(),
            })
        }
    }

    impl Drop for RawTrtContext {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was created by `kymara_trt_context_create`.
            unsafe { kymara_trt_context_destroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawCudaGraph {
        ptr: NonNull<KymaraCudaGraphHandle>,
    }

    // SAFETY: An instantiated `cudaGraphExec_t` can move across threads when launched on one stream at a time.
    unsafe impl Send for RawCudaGraph {}
    // SAFETY: Lifetime bounds on `CapturedSlotGraph<'engine, 'pool>` ensure backing slot/engine stay alive.
    unsafe impl Sync for RawCudaGraph {}

    impl RawCudaGraph {
        pub(crate) fn launch(
            &self,
            slot: &RawSlotBuffers,
            stream: &RawStream,
        ) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is an instantiated `cudaGraphExec_t` bound to `slot`'s pinned/device addresses.
            let rc =
                unsafe { kymara_trt_launch_slot_graph(self.ptr.as_ptr(), stream.ptr.as_ptr()) };
            if rc != 0 {
                return Err(CudaError {
                    code: rc,
                    context: "kymara_trt_launch_slot_graph",
                });
            }
            slot.done_event.record(stream)
        }
    }

    impl Drop for RawCudaGraph {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by `kymara_trt_capture_slot_graph`.
            unsafe { kymara_trt_graph_destroy(self.ptr.as_ptr()) };
        }
    }
}

// ============================================================================
// 2. Deterministic CPU Mock Backend (`feature = "mock-hw"` without `cuda-trt`)
// ============================================================================

#[cfg(not(feature = "cuda-trt"))]
mod imp {
    use super::*;
    use core::sync::atomic::AtomicUsize;

    static NEXT_STREAM_ID: AtomicUsize = AtomicUsize::new(1);

    pub(crate) struct RawStream {
        id: usize,
    }

    impl RawStream {
        pub(crate) fn new() -> Result<Self, CudaError> {
            Ok(Self {
                id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
            })
        }

        #[inline]
        pub(crate) fn raw_addr(&self) -> usize {
            self.id
        }

        #[inline]
        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            Ok(())
        }
    }

    pub(crate) struct RawEvent {
        ready: AtomicBool,
    }

    impl RawEvent {
        pub(crate) const fn new_ready() -> Self {
            Self {
                ready: AtomicBool::new(true),
            }
        }
    }

    pub(crate) struct RawSlotBuffers {
        iq_f32: UnsafeCell<Box<[f32]>>,
        iq_f16: UnsafeCell<Box<[F16]>>,
        llr_f32: UnsafeCell<Box<[f32]>>,
        llr_f16: UnsafeCell<Box<[F16]>>,
        iq_elems: usize,
        llr_elems: usize,
        dtype: SampleDtype,
        done_event: RawEvent,
        leased: AtomicBool,
    }

    // SAFETY: Host/mock buffer access is strictly serialized by affine `KymaraSlot` typestates and `leased`.
    unsafe impl Send for RawSlotBuffers {}
    // SAFETY: See `Send` invariant above.
    unsafe impl Sync for RawSlotBuffers {}

    impl RawSlotBuffers {
        pub(crate) fn new(shape: OfdmGridShape, dtype: SampleDtype) -> Result<Self, CudaError> {
            let iq_elems = shape.iq_element_count();
            let llr_elems = shape.llr_element_count();
            let (iq_f32, iq_f16, llr_f32, llr_f16) = match dtype {
                SampleDtype::F32 => (
                    vec![0.0f32; iq_elems].into_boxed_slice(),
                    Box::new([]) as Box<[F16]>,
                    vec![0.0f32; llr_elems].into_boxed_slice(),
                    Box::new([]) as Box<[F16]>,
                ),
                SampleDtype::F16 => (
                    Box::new([]) as Box<[f32]>,
                    vec![F16::ZERO; iq_elems].into_boxed_slice(),
                    Box::new([]) as Box<[f32]>,
                    vec![F16::ZERO; llr_elems].into_boxed_slice(),
                ),
            };
            Ok(Self {
                iq_f32: UnsafeCell::new(iq_f32),
                iq_f16: UnsafeCell::new(iq_f16),
                llr_f32: UnsafeCell::new(llr_f32),
                llr_f16: UnsafeCell::new(llr_f16),
                iq_elems,
                llr_elems,
                dtype,
                done_event: RawEvent::new_ready(),
                leased: AtomicBool::new(false),
            })
        }

        #[inline]
        pub(crate) fn acquire_lease(&self) {
            let was_leased = self.leased.swap(true, Ordering::Acquire);
            assert!(!was_leased, "Kymara slot double-lease invariant violation");
        }

        #[inline]
        pub(crate) fn release_lease(&self) {
            self.leased.store(false, Ordering::Release);
        }

        #[inline]
        pub(crate) fn raw_iq_bytes(&self) -> &[u8] {
            match self.dtype {
                SampleDtype::F32 => {
                    let s = self.iq_f32_slice();
                    // SAFETY: `f32` slice has contiguous defined bytes of length `s.len() * 4`.
                    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4) }
                }
                SampleDtype::F16 => {
                    let s = self.iq_f16_slice();
                    // SAFETY: `#[repr(transparent)] F16(u16)` slice has contiguous bytes `s.len() * 2`.
                    unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 2) }
                }
            }
        }

        #[inline]
        pub(crate) fn iq_f32_slice(&self) -> &[f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot dtype is F16, not F32");
            // SAFETY: Accessed only in `HostPinned` typestate or deterministic mock kernel.
            unsafe {
                let buf: &[f32] = &*self.iq_f32.get();
                &buf[..self.iq_elems]
            }
        }

        #[inline]
        #[allow(clippy::mut_from_ref)]
        pub(crate) fn iq_f32_mut_slice(&self) -> &mut [f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot dtype is F16, not F32");
            // SAFETY: Caller (`PinnedSlot::as_iq_mut_slice(&mut self)`) holds the unique affine lease.
            unsafe {
                let buf: &mut [f32] = &mut *self.iq_f32.get();
                &mut buf[..self.iq_elems]
            }
        }

        #[inline]
        pub(crate) fn iq_f16_slice(&self) -> &[F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot dtype is F32, not F16");
            // SAFETY: Accessed only in `HostPinned` typestate or deterministic mock kernel.
            unsafe {
                let buf: &[F16] = &*self.iq_f16.get();
                &buf[..self.iq_elems]
            }
        }

        #[inline]
        #[allow(clippy::mut_from_ref)]
        pub(crate) fn iq_f16_mut_slice(&self) -> &mut [F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot dtype is F32, not F16");
            // SAFETY: Caller (`PinnedSlot::as_iq_f16_mut_slice(&mut self)`) holds the unique affine lease.
            unsafe {
                let buf: &mut [F16] = &mut *self.iq_f16.get();
                &mut buf[..self.iq_elems]
            }
        }

        #[inline]
        pub(crate) fn llr_f32_slice(&self) -> &[f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot dtype is F16, not F32");
            // SAFETY: Accessed only in `CompletedSlot` typestate after event completion.
            unsafe {
                let buf: &[f32] = &*self.llr_f32.get();
                &buf[..self.llr_elems]
            }
        }

        #[inline]
        pub(crate) fn llr_f16_slice(&self) -> &[F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot dtype is F32, not F16");
            // SAFETY: Accessed only in `CompletedSlot` typestate after event completion.
            unsafe {
                let buf: &[F16] = &*self.llr_f16.get();
                &buf[..self.llr_elems]
            }
        }

        #[inline]
        pub(crate) fn submit_h2d(&self, _stream: &RawStream) -> Result<(), CudaError> {
            self.done_event.ready.store(false, Ordering::Release);
            Ok(())
        }

        #[inline]
        pub(crate) fn enqueue_d2h(&self, _stream: &RawStream) -> Result<(), CudaError> {
            self.done_event.ready.store(true, Ordering::Release);
            Ok(())
        }

        #[inline]
        pub(crate) fn is_ready(&self) -> Result<bool, CudaError> {
            Ok(self.done_event.ready.load(Ordering::Acquire))
        }

        #[inline]
        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            self.done_event.ready.store(true, Ordering::Release);
            Ok(())
        }

        fn run_mock_kernel(&self, gain_x100: u16) {
            let gain = f32::from(gain_x100) * 0.01;
            match self.dtype {
                SampleDtype::F32 => {
                    // SAFETY: Exclusive in-flight execution on `self` before `CompletedSlot` transition.
                    let iq: &[f32] = unsafe {
                        let buf: &[f32] = &*self.iq_f32.get();
                        &buf[..self.iq_elems]
                    };
                    // SAFETY: Exclusive write to `llr_f32` while slot is in `DeviceInFlight` state.
                    let llr: &mut [f32] = unsafe {
                        let buf: &mut [f32] = &mut *self.llr_f32.get();
                        &mut buf[..self.llr_elems]
                    };
                    let n = llr.len().min(iq.len());
                    for i in 0..n {
                        llr[i] = iq[i] * gain;
                    }
                    for val in llr.iter_mut().skip(n) {
                        *val = iq[n.saturating_sub(1)] * gain;
                    }
                }
                SampleDtype::F16 => {
                    // SAFETY: Exclusive in-flight read of `iq_f16`.
                    let iq: &[F16] = unsafe {
                        let buf: &[F16] = &*self.iq_f16.get();
                        &buf[..self.iq_elems]
                    };
                    // SAFETY: Exclusive in-flight write to `llr_f16`.
                    let llr: &mut [F16] = unsafe {
                        let buf: &mut [F16] = &mut *self.llr_f16.get();
                        &mut buf[..self.llr_elems]
                    };
                    let n = llr.len().min(iq.len());
                    for i in 0..n {
                        llr[i] = F16::from_f32(iq[i].to_f32() * gain);
                    }
                    let tail = if n > 0 {
                        F16::from_f32(iq[n - 1].to_f32() * gain)
                    } else {
                        F16::ZERO
                    };
                    for val in llr.iter_mut().skip(n) {
                        *val = tail;
                    }
                }
            }
        }
    }

    pub(crate) struct RawTrtEngine {
        iq_dims: [i64; 4],
        llr_dims: [i64; 4],
        dtype_code: u8,
        gain_x100: u16,
    }

    impl RawTrtEngine {
        pub(crate) fn from_plan_bytes(bytes: &[u8]) -> Result<Self, CudaError> {
            // Mock binary layout (44 bytes):
            // [0..8]: b"KYMMOCK1"
            // [8]: dtype_code (0=F32, 1=F16)
            // [9..11]: gain_x100 (u16 LE)
            // [11]: reserved
            // [12..28]: 4x i32 LE iq_dims
            // [28..44]: 4x i32 LE llr_dims
            if bytes.len() < 44 || bytes[0..8] != MOCK_PLAN_MAGIC {
                return Err(CudaError {
                    code: -3,
                    context: "invalid mock TensorRT plan header",
                });
            }
            let dtype_code = bytes[8];
            let gain_x100 = u16::from_le_bytes([bytes[9], bytes[10]]);
            let mut iq_dims = [0i64; 4];
            let mut llr_dims = [0i64; 4];
            for k in 0..4 {
                let off_iq = 12 + k * 4;
                let off_llr = 28 + k * 4;
                iq_dims[k] = i64::from(i32::from_le_bytes([
                    bytes[off_iq],
                    bytes[off_iq + 1],
                    bytes[off_iq + 2],
                    bytes[off_iq + 3],
                ]));
                llr_dims[k] = i64::from(i32::from_le_bytes([
                    bytes[off_llr],
                    bytes[off_llr + 1],
                    bytes[off_llr + 2],
                    bytes[off_llr + 3],
                ]));
            }
            Ok(Self {
                iq_dims,
                llr_dims,
                dtype_code,
                gain_x100,
            })
        }

        pub(crate) fn tensor_info(&self, name: &str) -> Result<RawTensorInfo, CudaError> {
            match name {
                "iq_grid" => Ok(RawTensorInfo {
                    nb_dims: 4,
                    dims: [
                        self.iq_dims[0],
                        self.iq_dims[1],
                        self.iq_dims[2],
                        self.iq_dims[3],
                        0,
                        0,
                        0,
                        0,
                    ],
                    dtype: self.dtype_code,
                    is_input: 1,
                    _pad: [0; 6],
                }),
                "llrs" => Ok(RawTensorInfo {
                    nb_dims: 4,
                    dims: [
                        self.llr_dims[0],
                        self.llr_dims[1],
                        self.llr_dims[2],
                        self.llr_dims[3],
                        0,
                        0,
                        0,
                        0,
                    ],
                    dtype: self.dtype_code,
                    is_input: 0,
                    _pad: [0; 6],
                }),
                _ => Err(CudaError {
                    code: -2,
                    context: "tensor name not found in mock engine",
                }),
            }
        }
    }

    pub(crate) struct RawTrtContext {
        gain_x100: u16,
    }

    impl RawTrtContext {
        pub(crate) fn new(
            engine: &RawTrtEngine,
            _iq_name: &str,
            _llr_name: &str,
        ) -> Result<Self, CudaError> {
            Ok(Self {
                gain_x100: engine.gain_x100,
            })
        }

        #[inline]
        pub(crate) fn enqueue_v3(
            &mut self,
            slot: &RawSlotBuffers,
            _stream: &RawStream,
        ) -> Result<(), CudaError> {
            slot.run_mock_kernel(self.gain_x100);
            Ok(())
        }

        #[inline]
        pub(crate) fn capture_slot_graph(
            &mut self,
            _slot: &RawSlotBuffers,
            _stream: &RawStream,
        ) -> Result<RawCudaGraph, CudaError> {
            Ok(RawCudaGraph {
                gain_x100: self.gain_x100,
            })
        }
    }

    pub(crate) struct RawCudaGraph {
        gain_x100: u16,
    }

    impl RawCudaGraph {
        #[inline]
        pub(crate) fn launch(
            &self,
            slot: &RawSlotBuffers,
            _stream: &RawStream,
        ) -> Result<(), CudaError> {
            slot.run_mock_kernel(self.gain_x100);
            slot.done_event.ready.store(true, Ordering::Release);
            Ok(())
        }
    }
}

pub(crate) use imp::{RawCudaGraph, RawSlotBuffers, RawStream, RawTrtContext, RawTrtEngine};

/// Builds a deterministic 44-byte mock TensorRT serialized plan for CPU CI and unit testing.
pub fn build_mock_plan(shape: OfdmGridShape, dtype: SampleDtype, gain_x100: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(&MOCK_PLAN_MAGIC);
    out.push(match dtype {
        SampleDtype::F32 => TRT_DTYPE_F32,
        SampleDtype::F16 => TRT_DTYPE_F16,
    });
    out.extend_from_slice(&gain_x100.to_le_bytes());
    out.push(0);
    for d in shape.expected_iq_dims() {
        out.extend_from_slice(&(d as i32).to_le_bytes());
    }
    for d in shape.expected_llr_dims() {
        out.extend_from_slice(&(d as i32).to_le_bytes());
    }
    debug_assert_eq!(out.len(), 44);
    out
}
