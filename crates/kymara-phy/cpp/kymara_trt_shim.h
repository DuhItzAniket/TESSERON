#ifndef KYMARA_TRT_SHIM_H
#define KYMARA_TRT_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KymaraTrtEngineHandle KymaraTrtEngineHandle;
typedef struct KymaraTrtContextHandle KymaraTrtContextHandle;
typedef struct KymaraCudaGraphHandle KymaraCudaGraphHandle;

enum {
    KYMARA_TRT_DTYPE_F32 = 0,
    KYMARA_TRT_DTYPE_F16 = 1,
    KYMARA_TRT_DTYPE_INT8 = 2,
    KYMARA_TRT_DTYPE_UNKNOWN = 255
};

typedef struct {
    int32_t nb_dims;
    int64_t dims[8];
    uint8_t dtype;
    uint8_t is_input;
    uint8_t _pad[6];
} KymaraTrtTensorInfo;

int32_t kymara_trt_engine_deserialize(
    const void* plan_data,
    size_t plan_size,
    KymaraTrtEngineHandle** out_engine
);

void kymara_trt_engine_destroy(KymaraTrtEngineHandle* engine);

int32_t kymara_trt_engine_get_tensor_info(
    const KymaraTrtEngineHandle* engine,
    const char* tensor_name,
    KymaraTrtTensorInfo* out_info
);

int32_t kymara_trt_context_create(
    const KymaraTrtEngineHandle* engine,
    KymaraTrtContextHandle** out_ctx
);

void kymara_trt_context_destroy(KymaraTrtContextHandle* ctx);

int32_t kymara_trt_context_enqueue_v3(
    KymaraTrtContextHandle* ctx,
    const char* iq_tensor_name,
    void* iq_device_ptr,
    const char* llr_tensor_name,
    void* llr_device_ptr,
    void* cuda_stream
);

/* Captures an entire [H2D pinned->device + TensorRT enqueueV3 + D2H device->pinned] slot pipeline
 * into an executable CUDA Graph (`cudaGraphExec_t`), eliminating ~20-30 us of multi-kernel CPU launch jitter. */
int32_t kymara_trt_capture_slot_graph(
    KymaraTrtContextHandle* ctx,
    void* cuda_stream,
    const char* iq_tensor_name,
    const void* iq_host_pinned_ptr,
    void* iq_device_ptr,
    size_t iq_bytes,
    const char* llr_tensor_name,
    void* llr_device_ptr,
    void* llr_host_pinned_ptr,
    size_t llr_bytes,
    KymaraCudaGraphHandle** out_graph
);

int32_t kymara_trt_launch_slot_graph(
    KymaraCudaGraphHandle* graph,
    void* cuda_stream
);

void kymara_trt_graph_destroy(KymaraCudaGraphHandle* graph);

#ifdef __cplusplus
}
#endif

#endif /* KYMARA_TRT_SHIM_H */
