#include "kymara_trt_shim.h"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <memory>
#include <new>

namespace {

class KymaraTrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[Kymara/TRT] %s\n", msg);
        }
    }
};

KymaraTrtLogger& global_logger() noexcept {
    static KymaraTrtLogger logger;
    return logger;
}

uint8_t map_dtype(nvinfer1::DataType dt) noexcept {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT: return KYMARA_TRT_DTYPE_F32;
        case nvinfer1::DataType::kHALF:  return KYMARA_TRT_DTYPE_F16;
        case nvinfer1::DataType::kINT8:  return KYMARA_TRT_DTYPE_INT8;
        default:                         return KYMARA_TRT_DTYPE_UNKNOWN;
    }
}

} // namespace

struct KymaraTrtEngineHandle {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
};

struct KymaraTrtContextHandle {
    std::unique_ptr<nvinfer1::IExecutionContext> context;
};

struct KymaraCudaGraphHandle {
    cudaGraph_t graph{nullptr};
    cudaGraphExec_t exec{nullptr};
};

extern "C" {

int32_t kymara_trt_engine_deserialize(
    const void* plan_data,
    size_t plan_size,
    KymaraTrtEngineHandle** out_engine
) {
    if (!plan_data || plan_size == 0 || !out_engine) {
        return -1;
    }
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(global_logger()));
    if (!runtime) {
        return -2;
    }
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(plan_data, plan_size)
    );
    if (!engine) {
        return -3;
    }
    auto* handle = new (std::nothrow) KymaraTrtEngineHandle{
        std::move(runtime),
        std::move(engine),
    };
    if (!handle) {
        return -4;
    }
    *out_engine = handle;
    return 0;
}

void kymara_trt_engine_destroy(KymaraTrtEngineHandle* engine) {
    delete engine;
}

int32_t kymara_trt_engine_get_tensor_info(
    const KymaraTrtEngineHandle* engine,
    const char* tensor_name,
    KymaraTrtTensorInfo* out_info
) {
    if (!engine || !engine->engine || !tensor_name || !out_info) {
        return -1;
    }
    const auto mode = engine->engine->getTensorIOMode(tensor_name);
    if (mode == nvinfer1::TensorIOMode::kNONE) {
        return -2;
    }
    const auto dims = engine->engine->getTensorShape(tensor_name);
    if (dims.nbDims < 0 || dims.nbDims > 8) {
        return -3;
    }
    out_info->nb_dims = dims.nbDims;
    for (int32_t i = 0; i < dims.nbDims; ++i) {
        out_info->dims[i] = dims.d[i];
    }
    for (int32_t i = dims.nbDims; i < 8; ++i) {
        out_info->dims[i] = 0;
    }
    out_info->dtype = map_dtype(engine->engine->getTensorDataType(tensor_name));
    out_info->is_input = (mode == nvinfer1::TensorIOMode::kINPUT) ? 1 : 0;
    return 0;
}

int32_t kymara_trt_context_create(
    const KymaraTrtEngineHandle* engine,
    KymaraTrtContextHandle** out_ctx
) {
    if (!engine || !engine->engine || !out_ctx) {
        return -1;
    }
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->engine->createExecutionContext());
    if (!ctx) {
        return -2;
    }
    auto* handle = new (std::nothrow) KymaraTrtContextHandle{std::move(ctx)};
    if (!handle) {
        return -3;
    }
    *out_ctx = handle;
    return 0;
}

void kymara_trt_context_destroy(KymaraTrtContextHandle* ctx) {
    delete ctx;
}

int32_t kymara_trt_context_enqueue_v3(
    KymaraTrtContextHandle* ctx,
    const char* iq_tensor_name,
    void* iq_device_ptr,
    const char* llr_tensor_name,
    void* llr_device_ptr,
    void* cuda_stream
) {
    if (!ctx || !ctx->context || !iq_tensor_name || !llr_tensor_name || !iq_device_ptr || !llr_device_ptr) {
        return -1;
    }
    if (!ctx->context->setTensorAddress(iq_tensor_name, iq_device_ptr)) {
        return -2;
    }
    if (!ctx->context->setTensorAddress(llr_tensor_name, llr_device_ptr)) {
        return -3;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    if (!ctx->context->enqueueV3(stream)) {
        return -4;
    }
    return 0;
}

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
) {
    if (!ctx || !ctx->context || !out_graph || !iq_host_pinned_ptr || !iq_device_ptr || !llr_device_ptr || !llr_host_pinned_ptr) {
        return -1;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);

    if (!ctx->context->setTensorAddress(iq_tensor_name, iq_device_ptr)) {
        return -2;
    }
    if (!ctx->context->setTensorAddress(llr_tensor_name, llr_device_ptr)) {
        return -3;
    }

    // TensorRT 10/11 best practice: execute one uncaptured warmup pass before stream capture
    // so lazy internal allocations complete outside capture mode.
    if (!ctx->context->enqueueV3(stream)) {
        return -4;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return -5;
    }

    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return -6;
    }
    if (cudaMemcpyAsync(iq_device_ptr, iq_host_pinned_ptr, iq_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cudaGraph_t dummy = nullptr;
        (void)cudaStreamEndCapture(stream, &dummy);
        return -7;
    }
    if (!ctx->context->enqueueV3(stream)) {
        cudaGraph_t dummy = nullptr;
        (void)cudaStreamEndCapture(stream, &dummy);
        return -8;
    }
    if (cudaMemcpyAsync(llr_host_pinned_ptr, llr_device_ptr, llr_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        cudaGraph_t dummy = nullptr;
        (void)cudaStreamEndCapture(stream, &dummy);
        return -9;
    }

    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) {
        return -10;
    }

    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess || !exec) {
        (void)cudaGraphDestroy(graph);
        return -11;
    }

    auto* handle = new (std::nothrow) KymaraCudaGraphHandle{graph, exec};
    if (!handle) {
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGraphDestroy(graph);
        return -12;
    }
    *out_graph = handle;
    return 0;
}

int32_t kymara_trt_launch_slot_graph(
    KymaraCudaGraphHandle* graph,
    void* cuda_stream
) {
    if (!graph || !graph->exec) {
        return -1;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    return (cudaGraphLaunch(graph->exec, stream) == cudaSuccess) ? 0 : -2;
}

void kymara_trt_graph_destroy(KymaraCudaGraphHandle* graph) {
    if (!graph) {
        return;
    }
    if (graph->exec) {
        (void)cudaGraphExecDestroy(graph->exec);
    }
    if (graph->graph) {
        (void)cudaGraphDestroy(graph->graph);
    }
    delete graph;
}

} // extern "C"
