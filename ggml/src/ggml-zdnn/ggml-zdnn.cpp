#include "ggml-zdnn.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-zdnn/common.hpp"
#include "ggml-zdnn/fattn.hpp"
#include "ggml-zdnn/mmf.hpp"
#include "ggml-zdnn/mmq.hpp"
#include "ggml-zdnn/utils.hpp"
#include "ggml.h"

#include <vector>
#include <memory>
#include <cmath>
#include <csignal>  // raise(SIGTRAP)
#include <thread>
#include <unistd.h>

static void ggml_zdnn_compute_forward_mul_mat(
    ggml_backend_zdnn_context * ctx,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];  // weights
    const ggml_tensor * src1 = dst->src[1];  // inputs

    if (ggml_is_quantized(src0->type)) {
        ggml_zdnn_mul_mat_q(ctx, src0, src1, dst);
    } else {
        ggml_zdnn_mul_mat_f(ctx, src0, src1, dst);
    }
}

static constexpr uint32_t GGML_ZDNN_API_1_0 = 0x010000;
static constexpr uint32_t GGML_ZDNN_API_1_1 = 0x010100;

static bool ggml_zdnn_pointwise_is_binary(const ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return true;
        default:
            return false;
    }
}

static bool ggml_zdnn_pointwise_needs_tmp(const ggml_tensor * dst) {
    return dst->op == GGML_OP_UNARY && ggml_get_unary_op(dst) == GGML_UNARY_OP_SILU;
}

static zdnn_status ggml_zdnn_pointwise_call(
        const ggml_tensor * dst, const zdnn_ztensor * a, const zdnn_ztensor * b, zdnn_ztensor * tmp, zdnn_ztensor * y) {
    switch (dst->op) {
        case GGML_OP_ADD:        return zdnn_add(a, b, y);
        case GGML_OP_SUB:        return zdnn_sub(a, b, y);
        case GGML_OP_MUL:        return zdnn_mul(a, b, y);
        case GGML_OP_DIV:        return zdnn_div(a, b, y);
        case GGML_OP_SQR:        return zdnn_mul(a, a, y);
        case GGML_OP_SQRT:       return zdnn_sqrt(a, y);
        case GGML_OP_LOG:        return zdnn_log(a, y);
        case GGML_OP_LEAKY_RELU: return zdnn_leaky_relu(a, nullptr, ggml_get_op_params_f32(dst, 0), y);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_TANH:    return zdnn_tanh(a, y);
                case GGML_UNARY_OP_RELU:    return zdnn_relu(a, nullptr, y);
                case GGML_UNARY_OP_SIGMOID: return zdnn_sigmoid(a, y);
                case GGML_UNARY_OP_GELU:    return zdnn_gelu(a, y);
                case GGML_UNARY_OP_EXP:     return zdnn_exp(a, y);
                case GGML_UNARY_OP_SILU:
                    {
                        const zdnn_status status = zdnn_sigmoid(a, tmp);
                        if (status != ZDNN_OK) {
                            return status;
                        }
                        return zdnn_mul(a, tmp, y);
                    }
                default:
                    break;
            }
            break;
        default:
            break;
    }
    return ZDNN_UNAVAILABLE_FUNCTION;
}

static bool ggml_zdnn_supports_pointwise(
        const ggml_backend_zdnn_device_context * ctx_dev, const ggml_tensor * op,
        nnpa_function_code function, uint32_t api, int64_t min_elements) {
    if (!ctx_dev->has_parmblkformat_0 || !zdnn_is_version_runnable(api) || !zdnn_is_nnpa_function_installed(1, function)) {
        return false;
    }

    const int32_t n_src = ggml_zdnn_pointwise_is_binary(op) ? 2 : 1;
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    for (int32_t i = 0; i < n_src; i++) {
        const ggml_tensor * src = op->src[i];
        if (src == nullptr || src->type != op->type || !ggml_are_same_shape(src, op) || !ggml_is_contiguous(src)) {
            return false;
        }
    }

    // Conversion costs dominate small tensors.
    constexpr int64_t stick_elems = 64;
    const int64_t n = ggml_nelements(op);
    if (n < std::max<int64_t>(min_elements, 1024) || n % stick_elems != 0 || n / stick_elems > zdnn_get_max_for_dim(2)) {
        return false;
    }

    // Pack into full sticks to reduce page padding.
    zdnn_tensor_desc pre, tfm;
    zdnn_init_pre_transformed_desc(ZDNN_NHWC, FP32, &pre, 1u, 1u, (uint32_t)(n / stick_elems), (uint32_t)stick_elems);
    return zdnn_generate_transformed_desc(&pre, &tfm) == ZDNN_OK &&
           zdnn_getsize_ztensor(&tfm) <= zdnn_get_nnpa_max_tensor_size();
}

static bool ggml_zdnn_pointwise_input_in_range(const float * data, int64_t n) {
    constexpr float min_nonzero = 0x1.008p-31f;
    constexpr float max_finite  = 0x1.ffp32f;
    for (int64_t i = 0; i < n; i++) {
        const float x = std::abs(data[i]);
        if (!(x <= max_finite && (x == 0.0f || x >= min_nonzero))) {
            return false;
        }
    }
    return true;
}

static bool ggml_zdnn_pointwise_overlaps(const ggml_tensor * src, const ggml_tensor * dst, size_t size) {
    const uintptr_t a = (uintptr_t)src->data;
    const uintptr_t b = (uintptr_t)dst->data;
    return (a < b ? b - a : a - b) < size;
}

// Elements per thread below which thread startup costs more than the split saves.
static constexpr int64_t GGML_ZDNN_POINTWISE_CHUNK_MIN = 16384;

static zdnn_status ggml_zdnn_compute_pointwise(ggml_backend_zdnn_context * ctx, ggml_tensor * dst) {
    constexpr int64_t stick_elems = 64;
    const int32_t n_src  = ggml_zdnn_pointwise_is_binary(dst) ? 2 : 1;
    const bool    tmp    = ggml_zdnn_pointwise_needs_tmp(dst);
    const int64_t n      = ggml_nelements(dst);
    const int64_t sticks = n / stick_elems;
    const size_t  size   = ggml_nbytes(dst);

    const int32_t n_chunks = (int32_t)std::max<int64_t>(1, std::min<int64_t>(ctx->n_threads, n / GGML_ZDNN_POINTWISE_CHUNK_MIN));

    // Each chunk is a run of whole sticks with its own descriptors and buffers.
    std::vector<zdnn_tensor_desc> pre(n_chunks), tfm(n_chunks);
    std::vector<int64_t> stick0(n_chunks + 1);
    std::vector<uint64_t> offset(n_chunks + 1, 0);
    for (int32_t c = 0; c < n_chunks; c++) {
        stick0[c]     = c * sticks / n_chunks;
        stick0[c + 1] = (c + 1) * sticks / n_chunks;
        zdnn_init_pre_transformed_desc(ZDNN_NHWC, FP32, &pre[c], 1u, 1u, (uint32_t)(stick0[c + 1] - stick0[c]), (uint32_t)stick_elems);
        const zdnn_status status = zdnn_generate_transformed_desc(&pre[c], &tfm[c]);
        if (status != ZDNN_OK) {
            return status;
        }
        offset[c + 1] = offset[c] + zdnn_getsize_ztensor(&tfm[c]);
    }

    bool overlaps = false;
    for (int32_t i = 0; i < n_src; i++) {
        overlaps = overlaps || ggml_zdnn_pointwise_overlaps(dst->src[i], dst, size);
    }

    // Allocate everything here because the pool is not thread safe.
    const int32_t n_bufs = n_src + (tmp ? 1 : 0) + 1;
    ggml_zdnn_pool_alloc<uint8_t> alloc_bufs, alloc_host;
    uint8_t * bufs = alloc_bufs.alloc(ctx->pool, n_bufs * offset[n_chunks]);
    float * out = overlaps ? (float *)alloc_host.alloc(ctx->pool, size) : (float *)dst->data;

    std::vector<zdnn_status> statuses(n_chunks, ZDNN_OK);
    ggml_zdnn_parallel_for(n_chunks, n_chunks, [&](int64_t c_start, int64_t c_end) {
        for (int64_t c = c_start; c < c_end; c++) {
            const int64_t e0 = stick0[c] * stick_elems;
            const int64_t ne = (stick0[c + 1] - stick0[c]) * stick_elems;
            const uint64_t zsize = offset[c + 1] - offset[c];

            zdnn_ztensor z[4];
            for (int32_t i = 0; i < n_bufs; i++) {
                zdnn_init_ztensor(&pre[c], &tfm[c], &z[i]);
                z[i].buffer      = bufs + i * offset[n_chunks] + offset[c];
                z[i].buffer_size = zsize;
            }
            zdnn_ztensor * zdst = &z[n_bufs - 1];

            zdnn_status status = ZDNN_OK;
            for (int32_t i = 0; i < n_src && status == ZDNN_OK; i++) {
                const float * x = (const float *)dst->src[i]->data + e0;
                // Stickification can silently flush small nonzero inputs to zero.
                status = ggml_zdnn_pointwise_input_in_range(x, ne) ? zdnn_transform_ztensor(&z[i], x) : ZDNN_ELEMENT_RANGE_VIOLATION;
            }
            if (status == ZDNN_OK) {
                status = ggml_zdnn_pointwise_call(dst, &z[0], n_src > 1 ? &z[1] : nullptr, tmp ? &z[n_src] : nullptr, zdst);
            }
            if (status == ZDNN_OK) {
                status = zdnn_transform_origtensor(zdst, out + e0);
            }
            // NNPA can flush small results to zero without reporting a range violation.
            if (status == ZDNN_OK && dst->op == GGML_OP_UNARY &&
                (ggml_get_unary_op(dst) == GGML_UNARY_OP_EXP || ggml_get_unary_op(dst) == GGML_UNARY_OP_SIGMOID)) {
                if (std::find(out + e0, out + e0 + ne, 0.0f) != out + e0 + ne) {
                    status = ZDNN_ELEMENT_RANGE_VIOLATION;
                }
            }
            statuses[c] = status;
        }
    });

    // A hard error wins over a range violation, which only asks for a CPU retry.
    zdnn_status result = ZDNN_OK;
    for (const zdnn_status status : statuses) {
        if (status == ZDNN_OK) {
            continue;
        }
        if (result == ZDNN_OK || (status != ZDNN_ELEMENT_RANGE_VIOLATION && status != ZDNN_CONVERT_FAILURE)) {
            result = status;
        }
    }
    if (result != ZDNN_OK) {
        return result;
    }

    // Keep aliased inputs intact until the output conversion succeeds.
    if (out != dst->data) {
        memcpy(dst->data, out, size);
    }
    return ZDNN_OK;
}

static enum ggml_status ggml_zdnn_compute_cpu(ggml_backend_zdnn_context * ctx, ggml_tensor * dst) {
    if (ctx->cpu_fallback == nullptr) {
        ctx->cpu_fallback = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (ctx->cpu_fallback == nullptr) {
            return GGML_STATUS_FAILED;
        }
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->cpu_fallback));
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_n_threads != nullptr) {
        set_n_threads(ctx->cpu_fallback, ctx->n_threads);
    }

    ggml_context * graph_ctx = ggml_init({ ggml_graph_overhead_custom(1, false), nullptr, true });
    if (graph_ctx == nullptr) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    ggml_cgraph * graph = ggml_new_graph_custom(graph_ctx, 1, false);
    ggml_graph_add_node(graph, dst);
    const enum ggml_status status = ggml_backend_graph_compute(ctx->cpu_fallback, graph);
    ggml_free(graph_ctx);
    return status;
}

static bool ggml_zdnn_is_tensor_own(const ggml_tensor * tensor) {
    return tensor->buffer != nullptr && tensor->buffer->buft == ggml_backend_zdnn_buffer_type();
}

static void ggml_zdnn_reset_tensor(const ggml_tensor * tensor);

static bool ggml_zdnn_compute_forward_pointwise(ggml_backend_zdnn_context * ctx, ggml_tensor * dst) {
    const zdnn_status status = ggml_zdnn_compute_pointwise(ctx, dst);
    if (status == ZDNN_ELEMENT_RANGE_VIOLATION || status == ZDNN_CONVERT_FAILURE) {
        // The scheduler cannot move a node to another backend once the graph is running.
        if (ggml_zdnn_compute_cpu(ctx, dst) != GGML_STATUS_SUCCESS) {
            return false;
        }
    } else if (status != ZDNN_OK) {
        GGML_LOG_ERROR("%s: %s: %s\n", __func__, ggml_op_desc(dst), zdnn_get_status_message(status));
        return false;
    }

    const ggml_tensor * base = dst->view_src != nullptr ? dst->view_src : dst;
    if (ggml_zdnn_is_tensor_own(base)) {
        ggml_zdnn_reset_tensor(dst);
    }
    return true;
}

static bool ggml_zdnn_compute_forward(
    ggml_backend_zdnn_context * ctx,
    ggml_tensor * dst) {

    switch (dst->op) {
        case GGML_OP_MUL_MAT:
            {
                ggml_zdnn_compute_forward_mul_mat(ctx, dst);
            } break;

        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_zdnn_flash_attn_ext(ctx, dst);
            } break;

        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_UNARY:
            return ggml_zdnn_compute_forward_pointwise(ctx, dst);

        default:
            return false;
    }

    return true;
}

static enum ggml_status ggml_zdnn_graph_compute(ggml_backend_t backend, ggml_cgraph * gf) {
    ggml_backend_zdnn_context        * ctx     = (       ggml_backend_zdnn_context *)backend->context;
    ggml_backend_zdnn_device_context * ctx_dev = (ggml_backend_zdnn_device_context *)backend->device->context;

    ctx->gf = gf;
    for (int i = 0; i < gf->n_nodes; i++) {
        ggml_tensor * node = gf->nodes[i];

        if (ggml_is_empty(node)
            || node->op == GGML_OP_NONE
            || node->op == GGML_OP_RESHAPE
            || node->op == GGML_OP_VIEW
            || node->op == GGML_OP_PERMUTE
            || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        bool ok = ggml_zdnn_compute_forward(ctx, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: unsupported op %s (%s)\n",
                           __func__, node->name, ggml_op_name(node->op));
        }

        GGML_ASSERT(ok);
    }

    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(ctx_dev);
}

static int64_t ggml_zdnn_mul_mat_min_batch(ggml_type type, int32_t n_threads) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return std::max<int64_t>(1, n_threads - 2);
        default:
            return 1;
    }
}

static bool ggml_zdnn_supports_op(const ggml_backend_zdnn_device_context * ctx_dev, const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0)) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;

        case GGML_OP_MUL_MAT:
            {
                const ggml_tensor * weights = op->src[0];
                const ggml_tensor * inputs  = op->src[1];

                const int64_t ne10 = inputs->ne[0];
                const int64_t ne0  = op->ne[0];
                const int64_t ne1  = op->ne[1];

                const int64_t max_batch = ctx_dev->max_size;

                if (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
                    return false;
                }

                if (!ggml_is_matrix(weights) || !ggml_is_matrix(inputs) ||
                    !ggml_is_contiguous(weights) || !ggml_is_contiguous(inputs) ||
                    weights->view_src != nullptr ||
                    ne0 > max_batch || ne1 > max_batch || ne10 > max_batch) {
                        return false;
                }

                // offload smaller batches to the CPU
                if (ne1 < ggml_zdnn_mul_mat_min_batch(weights->type, ctx_dev->n_threads)) {
                    return false;
                }

                // tensors with no buffer yet get a zDNN buffer, computed or graph input weights and tensors in other buffers have no ztensor
                if (weights->op != GGML_OP_NONE || (weights->flags & GGML_TENSOR_FLAG_INPUT) ||
                    (weights->buffer != nullptr && !ggml_zdnn_is_tensor_own(weights)) ||
                    (op->buffer      != nullptr && !ggml_zdnn_is_tensor_own(op))) {
                    return false;
                }

                // training writes allocated weights through ->data, test-backend-ops sets PARAM before it allocates and uses set_tensor
                if ((weights->flags & GGML_TENSOR_FLAG_PARAM) && weights->buffer != nullptr) {
                    return false;
                }

                switch (weights->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                        return true;
                    case GGML_TYPE_Q8_0:
                        return ctx_dev->has_parmblkformat_1 && inputs->type == GGML_TYPE_F32;
                    default:
                        return false;
                }
            } break;

        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_zdnn_supports_flash_attn_ext(ctx_dev, op);

        case GGML_OP_SQRT:
            return ggml_zdnn_supports_pointwise(ctx_dev, op, NNPA_SQRT, GGML_ZDNN_API_1_1, 32768);

        case GGML_OP_LOG:
            return ggml_zdnn_supports_pointwise(ctx_dev, op, NNPA_LOG, GGML_ZDNN_API_1_0, 1024);

        // Tested but slow on zDNN, fallback to CPU.
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_LEAKY_RELU:
            return false;

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:
                    return ggml_zdnn_supports_pointwise(ctx_dev, op, NNPA_TANH, GGML_ZDNN_API_1_0, 1024);
                case GGML_UNARY_OP_SIGMOID:
                    return ggml_zdnn_supports_pointwise(ctx_dev, op, NNPA_SIGMOID, GGML_ZDNN_API_1_0, 1024);
                case GGML_UNARY_OP_EXP:
                    return ggml_zdnn_supports_pointwise(ctx_dev, op, NNPA_EXP, GGML_ZDNN_API_1_0, 1024);
                case GGML_UNARY_OP_GELU:
                    // CPU GELU uses more threads when it has more rows.
                    return ggml_is_vector(op->src[0]) &&
                           ggml_zdnn_supports_pointwise(ctx_dev, op, NNPA_GELU, GGML_ZDNN_API_1_1, 1024);
                // Tested but slow on zDNN, fallback to CPU.
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SILU:
                    return false;
                default:
                    return false;
            }

        default:
            return false;
    }
}

////////////////////////////////////////////////////////////////////////////////

//
// globals
//

// initialised in ggml_backend_zdnn_reg
static ggml_backend_reg    g_ggml_backend_zdnn_reg;
static ggml_backend_device g_ggml_backend_zdnn_device;

static ggml_backend_zdnn_device_context g_ggml_ctx_dev_main = {
    /* .zdnn_device           = */ 0,
    /* .zdnn_device_ref_count = */ 0,
    /* .has_parmblkformat_0   = */ false,
    /* .has_parmblkformat_1   = */ false,
    /* .max_size              = */ 0,
    /* .n_threads             = */ 1,
    /* .name                  = */ "",
};

static int ggml_backend_zdnn_device_acq(ggml_backend_zdnn_device_context * ctx) {
    assert(ctx != NULL);

    if (ctx->zdnn_device == 0) {
        ctx->zdnn_device = 1;
    }

    if (ctx->zdnn_device >= 1) {
        ctx->has_parmblkformat_0 = zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_0);
        ctx->has_parmblkformat_1 = zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_1);
        ctx->max_size = zdnn_get_nnpa_max_dim_idx_size();
        // llama.cpp uses every core by default, and splits the first graph before it sets the threads
        ctx->n_threads = std::max<int32_t>(1, (int32_t)std::thread::hardware_concurrency());
        strncpy(ctx->name, GGML_ZDNN_NAME, sizeof(ctx->name) - 1);
    }

    ctx->zdnn_device_ref_count++;
    return ctx->zdnn_device;
}

static void ggml_backend_zdnn_device_rel(ggml_backend_zdnn_device_context * ctx) {
    assert(ctx != NULL);
    assert(ctx->zdnn_device_ref_count > 0);

    ctx->zdnn_device_ref_count--;
    if (ctx->zdnn_device_ref_count == 0) {
        if (ctx->zdnn_device >= 0) {
            ctx->zdnn_device = 0;
        }
    }
}

static ggml_backend_zdnn_context * ggml_zdnn_init(ggml_backend_dev_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);
    GGML_LOG_INFO("%s: found 1 device\n", __func__);

    #ifdef STATIC_LIB
    zdnn_init();
    #endif

    ggml_backend_zdnn_context * ctx = new ggml_backend_zdnn_context();
    ggml_backend_zdnn_device_context * ctx_dev = (ggml_backend_zdnn_device_context *)dev->context;

    int device = 1;
    GGML_LOG_INFO("%s: picking default device: %s\n", __func__, ctx_dev->name);

    ctx->device = device;
    GGML_LOG_INFO("%s: NNPA name: %s\n", __func__, ctx_dev->name);
    GGML_LOG_INFO("%s: NNPA_PARMBLKFORMAT_0 = %s\n", __func__, ctx_dev->has_parmblkformat_0 ? "true" : "false");
    GGML_LOG_INFO("%s: NNPA_PARMBLKFORMAT_1 = %s\n", __func__, ctx_dev->has_parmblkformat_1 ? "true" : "false");

    ctx->n_threads = GGML_DEFAULT_N_THREADS;
    ctx->gf = nullptr;

    return ctx;
}

static void ggml_zdnn_free(ggml_backend_zdnn_context * ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (const auto & it : ctx->zero_bias) {
        ZDNN_CHECK(zdnn_free_ztensor_buffer(&it.second->ztensor));
    }

    ggml_backend_free(ctx->cpu_fallback);
    delete ctx;
}

//
// backend interface
//

static void ggml_backend_zdnn_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_zdnn_buffer_context * ctx = (ggml_backend_zdnn_buffer_context *)buffer->context;

    for (const auto & buf_ptr : ctx->buffers) {
        ggml_backend_zdnn_buffer * buf = buf_ptr.get();

        // Free any extra buffer allocated for the tensor. E.g., bias for GGML_OP_MUL_MAT
        if (buf->extra != nullptr) free(buf->extra->data);
        if (buf->ztensor.buffer_size > 0 && !buf->ztensor_in_buffer) {
            ZDNN_CHECK(zdnn_free_ztensor_buffer(&buf->ztensor));
        }
    }

    if (ctx->owned) {
        ggml_aligned_free(ctx->all_data, ctx->all_size);
    }

    delete ctx;
}

static void * ggml_backend_zdnn_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_zdnn_buffer_context * ctx = (ggml_backend_zdnn_buffer_context *)buffer->context;
    return ctx->all_data;
}

static enum ggml_status ggml_backend_zdnn_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    // reject empty tensors to avoid zDNN crash
    if (ggml_is_empty(tensor)) {
        return GGML_STATUS_SUCCESS;
    }

    // ops read other compute tensors through ->data
    if (tensor->op != GGML_OP_NONE && tensor->op != GGML_OP_MUL_MAT) {
        return GGML_STATUS_SUCCESS;
    }

    ggml_backend_zdnn_buffer_context * ctx = (ggml_backend_zdnn_buffer_context *)buffer->context;

    const int64_t tsize = ggml_nbytes(tensor);
    int buffer_idx = ctx->n_buffers;

    std::unique_ptr<ggml_backend_zdnn_buffer> zdnn_buffer = std::make_unique<ggml_backend_zdnn_buffer>();
    zdnn_buffer->data = tensor->data;
    zdnn_buffer->size = tsize;
    zdnn_buffer->extra = nullptr;
    snprintf(zdnn_buffer->name, GGML_MAX_NAME, "%s", tensor->name);

    ggml_zdnn_init_tensor(zdnn_buffer.get(), tensor);
    tensor->extra = zdnn_buffer.get();

    switch (tensor->op) {
        case GGML_OP_MUL_MAT:
            {
                std::unique_ptr<ggml_backend_zdnn_buffer> zdnn_bias_buffer = std::make_unique<ggml_backend_zdnn_buffer>();
                zdnn_bias_buffer->data = (void *)calloc(tensor->ne[0], ggml_element_size(tensor));
                zdnn_bias_buffer->size = ggml_element_size(tensor) * tensor->ne[0];
                snprintf(zdnn_bias_buffer->name, GGML_MAX_NAME, "%.*s (bias)",
                         GGML_MAX_NAME - (int)sizeof(" (bias)"), tensor->name);

                const int64_t bias_dim[GGML_MAX_DIMS] = { 1, 1, 1, tensor->ne[0] };
                ggml_zdnn_create_tensor(zdnn_bias_buffer->pre_tfm_desc,
                                        zdnn_bias_buffer->tfm_desc,
                                        zdnn_bias_buffer->ztensor,
                                        tensor, bias_dim, ZDNN_1D);

                ggml_zdnn_load_tensor(zdnn_bias_buffer->ztensor, zdnn_bias_buffer->data);
                zdnn_buffer->extra = zdnn_bias_buffer.get();

                ctx->buffers.push_back(std::move(zdnn_bias_buffer));
                ctx->n_buffers++;
            } break;
        default:
            break;
    }

    ctx->buffers.push_back(std::move(zdnn_buffer));
    ctx->n_buffers++;

    // GGML_LOG_INFO("%s: initialised tensor '%s' in buffer %d, size = %8.2f MiB\n",
    //               __func__, tensor->name, buffer_idx, tsize);

    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(buffer_idx);
}

static void ggml_zdnn_reset_tensor(const ggml_tensor * tensor) {
    const ggml_tensor * src = tensor->view_src != nullptr ? tensor->view_src : tensor;

    ggml_backend_zdnn_buffer * extra = (ggml_backend_zdnn_buffer *)src->extra;
    if (extra != nullptr) {
        zdnn_reset_ztensor(&extra->ztensor);
    }
}

static void ggml_backend_zdnn_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *)tensor->data + offset, value, size);

    ggml_zdnn_reset_tensor(tensor);

    GGML_UNUSED(buffer);
}

static void ggml_backend_zdnn_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *)tensor->data + offset, data, size);

    ggml_zdnn_reset_tensor(tensor);

    ggml_backend_zdnn_buffer * extra = (ggml_backend_zdnn_buffer *)tensor->extra;
    if (extra == nullptr) {
        return;
    }

    if (ggml_is_quantized(tensor->type)) {
        GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor));
        ggml_zdnn_load_tensor_q(extra, tensor);
        return;
    }

    // Fixes the LLAMA_SET_ROWS bug
    // see: https://github.com/ggml-org/llama.cpp/issues/15414
    // only complete writes to weights are transformed here, others on first use, as not every op reads the ztensor and some data (masks) is not finite
    if (tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && size == ggml_nbytes(tensor)) {
        ggml_zdnn_load_tensor(extra->ztensor, tensor->data);
    }

    GGML_UNUSED(buffer);
}

static void ggml_backend_zdnn_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_zdnn_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_zdnn_buffer_context * ctx = (ggml_backend_zdnn_buffer_context *)buffer->context;

    memset(ctx->all_data, value, ctx->all_size);

    for (const auto & buf_ptr : ctx->buffers) {
        zdnn_reset_ztensor(&buf_ptr->ztensor);
    }

    // the bias has its own data, and no op transforms it on first use
    for (const auto & buf_ptr : ctx->buffers) {
        if (buf_ptr->extra != nullptr) {
            ggml_zdnn_load_tensor(buf_ptr->extra->ztensor, buf_ptr->extra->data);
        }
    }
}

static void ggml_backend_zdnn_buffer_reset(ggml_backend_buffer_t buffer) {
    ggml_backend_zdnn_buffer_context * ctx = (ggml_backend_zdnn_buffer_context *)buffer->context;

    for (const auto & buf_ptr : ctx->buffers) {
        ggml_backend_zdnn_buffer * buf = buf_ptr.get();

        if (buf->extra != nullptr) {
            free(buf->extra->data);
        }

        if (buf->ztensor.buffer_size > 0 && !buf->ztensor_in_buffer) {
            ZDNN_CHECK(zdnn_free_ztensor_buffer(&buf->ztensor));
        }
    }

    if (ctx->buffers.size() > 1) {
        ctx->buffers.resize(1);
    }

    ctx->n_buffers = 1;
}

static ggml_backend_buffer_i ggml_backend_zdnn_buffer_i = {
    /* .free_buffer   = */ ggml_backend_zdnn_buffer_free_buffer,
    /* .get_base      = */ ggml_backend_zdnn_buffer_get_base,
    /* .init_tensor   = */ ggml_backend_zdnn_buffer_init_tensor,
    /* .memset_tensor = */ ggml_backend_zdnn_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_zdnn_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_zdnn_buffer_get_tensor,
    /* .set_tensor_2d = */ NULL,
    /* .get_tensor_2d = */ NULL,
    /* .cpy_tensor    = */ NULL,
    /* .clear         = */ ggml_backend_zdnn_buffer_clear,
    /* .reset         = */ ggml_backend_zdnn_buffer_reset,
    /* .set_tensor_n  = */ NULL,
    /* .get_tensor_n  = */ NULL,
    /* .cpy_tensor_n  = */ NULL,
};

//
// default buffer type
//

static const char * ggml_backend_zdnn_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return GGML_ZDNN_NAME;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_zdnn_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_zdnn_buffer_context * ctx = new ggml_backend_zdnn_buffer_context();

    const size_t size_page = sysconf(_SC_PAGESIZE);

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += size_page - (size_aligned % size_page);
    }

    ggml_backend_zdnn_device_context * ctx_dev = (ggml_backend_zdnn_device_context *)buft->device->context;

    GGML_ASSERT(ctx_dev->zdnn_device >= 0);
    int device = ctx_dev->zdnn_device; GGML_UNUSED(device);

    ctx->all_data  = ggml_aligned_malloc(size_aligned);
    ctx->all_size  = size_aligned;
    ctx->owned     = true;
    ctx->n_buffers = 1;

    if (ctx->all_data != NULL) {
        std::unique_ptr<ggml_backend_zdnn_buffer> zdnn_buffer = std::make_unique<ggml_backend_zdnn_buffer>();
        zdnn_buffer->data = ctx->all_data;
        zdnn_buffer->size = size_aligned;
        ctx->buffers.push_back(std::move(zdnn_buffer));
    }

    if (size_aligned > 0 && (ctx->all_data == NULL)) {
        GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f\n",
                       __func__, size_aligned / 1024.0 / 1024.0);
        delete ctx;
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_zdnn_buffer_i, ctx, size);
}

static size_t ggml_backend_zdnn_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 256;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_zdnn_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // views share the ztensor of their source, empty tensors have none, and the rest cannot grow
    if (tensor->view_src != nullptr || ggml_is_empty(tensor) || !ggml_zdnn_ztensor_in_alloc(tensor)) {
        return ggml_nbytes(tensor);
    }

    zdnn_tensor_desc pre_tfm_desc;
    zdnn_tensor_desc tfm_desc;
    ggml_zdnn_init_tensor_desc(pre_tfm_desc, tfm_desc, tensor);

    // room for the ztensor after the tensor data, at the next 4K boundary
    return ggml_nbytes(tensor) + GGML_ZDNN_ZTENSOR_ALIGN - 1 + zdnn_getsize_ztensor(&tfm_desc);

    GGML_UNUSED(buft);
}

static bool ggml_backend_zdnn_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_zdnn_buffer_type(void) {
    static ggml_backend_buffer_type ggml_backend_buffer_type_zdnn = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_zdnn_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_zdnn_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_zdnn_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL,
            /* .get_alloc_size      = */ ggml_backend_zdnn_buffer_type_get_alloc_size,  // used with autofitting
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_zdnn_buffer_type_is_host,
        },
        /* .device  = */ &g_ggml_backend_zdnn_device,
        /* .context = */ NULL,
    };

    return &ggml_backend_buffer_type_zdnn;
}

//
// backend
//

static const char * ggml_backend_zdnn_name(ggml_backend_t backend) {
    return GGML_ZDNN_NAME;

    GGML_UNUSED(backend);
}

static void ggml_backend_zdnn_free(ggml_backend_t backend) {
    ggml_backend_zdnn_context * ctx = (ggml_backend_zdnn_context *)backend->context;

    ggml_zdnn_free(ctx);
    free(backend);
}

static enum ggml_status ggml_backend_zdnn_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    return ggml_zdnn_graph_compute(backend, cgraph);
}

static ggml_backend_i ggml_backend_zdnn_i = {
    /* .get_name               = */ ggml_backend_zdnn_name,
    /* .free                   = */ ggml_backend_zdnn_free,
    /* .set_tensor_async       = */ NULL,
    /* .get_tensor_async       = */ NULL,
    /* .set_tensor_2d_async    = */ NULL,
    /* .get_tensor_2d_async    = */ NULL,
    /* .cpy_tensor_async       = */ NULL,
    /* .synchronize            = */ NULL,
    /* .graph_plan_create      = */ NULL,
    /* .graph_plan_free        = */ NULL,
    /* .graph_plan_update      = */ NULL,
    /* .graph_plan_compute     = */ NULL,
    /* .graph_compute          = */ ggml_backend_zdnn_graph_compute,
    /* .event_record           = */ NULL,
    /* .event_wait             = */ NULL,
    /* .graph_optimize         = */ NULL,
};

static ggml_guid_t ggml_backend_zdnn_guid(void) {
    static char guid_str[] = "IBM-ZDNN-ACCELER";
    return reinterpret_cast<ggml_guid_t>(guid_str);
}

bool ggml_backend_is_zdnn(ggml_backend_t backend) {
    return backend != NULL &&
           ggml_guid_matches(backend->guid, ggml_backend_zdnn_guid());
}

//
// backend device
//

static const char * ggml_backend_zdnn_device_get_name(ggml_backend_dev_t dev) {
    return GGML_ZDNN_NAME;

    GGML_UNUSED(dev);
}

static const char * ggml_backend_zdnn_device_get_description(ggml_backend_dev_t dev) {
    return "IBM Z Neural Network Processing Assist (NNPA)";

    GGML_UNUSED(dev);
}

static void ggml_backend_zdnn_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_zdnn_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;

    GGML_UNUSED(dev);
}

static void ggml_backend_zdnn_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_zdnn_device_get_name(dev);
    props->description = ggml_backend_zdnn_device_get_description(dev);
    props->type        = ggml_backend_zdnn_device_get_type(dev);
    ggml_backend_zdnn_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_zdnn_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_zdnn_context * ctx = ggml_zdnn_init(dev);
    if (ctx == NULL) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return NULL;
    }

    ggml_backend_t backend = (ggml_backend *)malloc(sizeof(ggml_backend));
    *backend = {
        /* .guid       = */ ggml_backend_zdnn_guid(),
        /* .iface      = */ ggml_backend_zdnn_i,
        /* .device     = */ dev,
        /* .context    = */ ctx
    };

    return backend;

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_zdnn_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_zdnn_buffer_type();

    GGML_UNUSED(dev);
}

static bool ggml_backend_zdnn_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_zdnn_device_context * ctx_dev = (ggml_backend_zdnn_device_context *) dev->context;

    return ggml_zdnn_supports_op(ctx_dev, op);
}

static bool ggml_backend_zdnn_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);

    GGML_UNUSED(dev);
}

static ggml_backend_device_i ggml_backend_zdnn_device_i = {
    /* .get_name             = */ ggml_backend_zdnn_device_get_name,
    /* .get_description      = */ ggml_backend_zdnn_device_get_description,
    /* .get_memory           = */ ggml_backend_zdnn_device_get_memory,
    /* .get_type             = */ ggml_backend_zdnn_device_get_type,
    /* .get_props            = */ ggml_backend_zdnn_device_get_props,
    /* .init_backend         = */ ggml_backend_zdnn_device_init,
    /* .get_buffer_type      = */ ggml_backend_zdnn_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_zdnn_device_supports_op,
    /* .supports_buft        = */ ggml_backend_zdnn_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//
// backend registry
//

static const char * ggml_backend_zdnn_reg_get_name(ggml_backend_reg_t reg) {
    return GGML_ZDNN_NAME;

    GGML_UNUSED(reg);
}

static size_t ggml_backend_zdnn_reg_device_count(ggml_backend_reg_t reg) {
    if (!zdnn_is_nnpa_installed()) {
        return 0;
    }
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_zdnn_reg_device_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    return &g_ggml_backend_zdnn_device;

    GGML_UNUSED(reg);
    GGML_UNUSED(index);
}

static ggml_backend_feature g_ggml_backend_zdnn_features[] = {
    { "NNPA", zdnn_is_nnpa_installed() ? "1" : "0" },
    { "NNPA_PARMBLKFORMAT_0", zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_0) ? "1" : "0" },
    { "NNPA_PARMBLKFORMAT_1", zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_1) ? "1" : "0" },
    { NULL, NULL },
};

static ggml_backend_feature * ggml_backend_zdnn_get_features(ggml_backend_reg_t reg) {
    return g_ggml_backend_zdnn_features;

    GGML_UNUSED(reg);
}

static void ggml_backend_zdnn_set_n_threads(ggml_backend_t backend, int n_threads) {
    GGML_ASSERT(ggml_backend_is_zdnn(backend));

    ggml_backend_zdnn_context * ctx = (ggml_backend_zdnn_context *)backend->context;
    ctx->n_threads = n_threads;

    ggml_backend_zdnn_device_context * ctx_dev = (ggml_backend_zdnn_device_context *)backend->device->context;
    ctx_dev->n_threads = n_threads;
}

static void * ggml_backend_zdnn_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *) ggml_backend_zdnn_get_features;
    }
    if (strcmp(name, "ggml_backend_set_n_threads") == 0) {
        return (void *) ggml_backend_zdnn_set_n_threads;
    }

    return NULL;

    GGML_UNUSED(reg);
}

static ggml_backend_reg_i ggml_backend_zdnn_reg_i = {
    /* .get_name         = */ ggml_backend_zdnn_reg_get_name,
    /* .get_device_count = */ ggml_backend_zdnn_reg_device_count,
    /* .get_device       = */ ggml_backend_zdnn_reg_device_get,
    /* .get_proc_address = */ ggml_backend_zdnn_get_proc_address
};

static void ggml_zdnn_cleanup(void) {
    ggml_backend_zdnn_device_rel(&g_ggml_ctx_dev_main);
}

// TODO: make thread-safe
ggml_backend_reg_t ggml_backend_zdnn_reg(void) {
    ggml_backend_zdnn_device_acq(&g_ggml_ctx_dev_main);

    // register cleanup callback
    atexit(ggml_zdnn_cleanup);

    {
        g_ggml_backend_zdnn_reg = {
            /* .api_version = */ GGML_BACKEND_API_VERSION,
            /* .iface       = */ ggml_backend_zdnn_reg_i,
            /* .context     = */ NULL
        };

        g_ggml_backend_zdnn_device = {
            /* .iface       = */ ggml_backend_zdnn_device_i,
            /* .reg         = */ &g_ggml_backend_zdnn_reg,
            /* .context     = */ &g_ggml_ctx_dev_main
        };

        return &g_ggml_backend_zdnn_reg;
    }
}

GGML_BACKEND_DL_IMPL(ggml_backend_zdnn_reg)
