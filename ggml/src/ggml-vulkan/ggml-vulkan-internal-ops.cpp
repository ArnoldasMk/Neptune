#include "ggml-vulkan-common.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

// the internal ops, see ggml_internal_op_id

// the MoE expert cache: ggml-cuda/internal-ops.cu describes the three ops and their tensors, tests/test-moe-cache-ops.cpp has a reference
// the shaders read and write all the tensors through buffer device addresses, the one binding is not used

#define VK_CACHE_MAX_EXPERT 1024 // see cache_assign.comp
#define VK_CACHE_MAX_IDS    256
#define VK_CACHE_MAX_CLASS  32
#define VK_CACHE_FILL_WG    2
#define VK_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share, see cache_assign.comp

static uint64_t ggml_vk_tensor_bda(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    const vk_subbuffer buf = ggml_vk_tensor_subbuffer(ctx, t, true);
    GGML_ASSERT(buf.buffer->bda_addr != 0);
    return buf.buffer->bda_addr + buf.offset + get_misalign_bytes(ctx, t);
}

// op: params layer, n_slots, n_class; map is NULL for book
static bool ggml_vk_cache_state_supported(
        const vk_device & device, const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    if (device->pipeline_cache_assign == nullptr) {
        return false;
    }
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= VK_CACHE_MAX_CLASS && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static bool ggml_vk_cache_assign_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !ggml_vk_cache_state_supported(device, op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const int64_t n_ids    = ggml_nelements(ids);
    const int64_t n_expert = op->src[3]->ne[0];
    const int64_t n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int64_t n_log    = (ggml_nelements(op->src[2]) - (4*n_slots + 2*n_class + 4))/2;

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != op->src[3]->ne[1] ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > VK_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min(n_ids, n_expert) <= std::min(n_slots, n_log) &&
        n_expert <= VK_CACHE_MAX_EXPERT && n_ids <= VK_CACHE_MAX_IDS;
}

static void ggml_vk_cache_assign(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * ids     = dst->src[0];
    const ggml_tensor * crf     = dst->src[3];
    const ggml_tensor * decay   = dst->src[6];
    const ggml_tensor * carry   = dst->src[7];
    const int32_t       n_class = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    const vk_op_cache_assign_push_constants pc = {
        ggml_vk_tensor_bda(ctx, ids), ggml_vk_tensor_bda(ctx, dst), ggml_vk_tensor_bda(ctx, dst->src[1]), ggml_vk_tensor_bda(ctx, dst->src[2]),
        ggml_vk_tensor_bda(ctx, crf), ggml_vk_tensor_bda(ctx, dst->src[4]), ggml_vk_tensor_bda(ctx, dst->src[5]), ggml_vk_tensor_bda(ctx, decay),
        carry != nullptr ? ggml_vk_tensor_bda(ctx, carry) : 0,
        dst->op_params[GGML_INTERNAL_OP_PARAMS + 0], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], (int32_t) crf->ne[0],
        n_class, (int32_t) (decay->ne[0] - n_class), (int32_t) ggml_nelements(ids), (int32_t) ggml_nrows(ids),
        carry != nullptr ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] : 0, carry != nullptr ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] : 0,
    };

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_assign, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_assign, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
}

static bool ggml_vk_cache_book_supported(const vk_device & device, const ggml_tensor * op) {
    return ggml_vk_cache_state_supported(device, op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// in place on lru
static void ggml_vk_cache_book(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * crf     = dst->src[2];
    const ggml_tensor * decay   = dst->src[5];
    const int32_t       n_class = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    const vk_op_cache_book_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst), ggml_vk_tensor_bda(ctx, crf), ggml_vk_tensor_bda(ctx, dst->src[3]), ggml_vk_tensor_bda(ctx, dst->src[4]),
        ggml_vk_tensor_bda(ctx, decay),
        dst->op_params[GGML_INTERNAL_OP_PARAMS + 0], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], (int32_t) crf->ne[0], (int32_t) crf->ne[1],
        n_class, (int32_t) (decay->ne[0] - n_class),
    };

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_book, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_book, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
}

static const void * ggml_vk_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const void *) (intptr_t) addr;
}

// the buffer device address of host memory of the device, 0 if the device cannot read it
static uint64_t ggml_vk_cache_fill_host_bda(const vk_device & device, const ggml_tensor * op) {
    vk_buffer buf    = nullptr;
    size_t    offset = 0;
    ggml_vk_host_get(device, ggml_vk_cache_fill_host(op), buf, offset);
    return buf != nullptr && buf->bda_addr != 0 ? buf->bda_addr + offset : 0;
}

static bool ggml_vk_cache_fill_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (device->pipeline_cache_fill_u32 == nullptr || fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }
    // the copy is in units of 4 bytes
    if (rows->view_offs % 4 != 0 || rows->nb[dim] % 4 != 0 || rows->nb[dim]/4 > UINT32_MAX) {
        return false;
    }

    // the device must be able to read the host memory, a graph that is only measured has none
    if (ggml_vk_cache_fill_host(op) == nullptr) {
        return true;
    }
    const uint64_t host = ggml_vk_cache_fill_host_bda(device, op);
    return host != 0 && host % 4 == 0;
}

// the result is the list, in place: no barrier until a node takes the result, see ggml_vk_build_graph
static void ggml_vk_cache_fill(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    const uint64_t host      = ggml_vk_cache_fill_host_bda(ctx->device, dst);
    const uint64_t rows_addr = ggml_vk_tensor_bda(ctx, rows);
    const uint64_t row_size  = rows->nb[dim];
    GGML_ASSERT(host != 0);

    const bool    v4       = ((host | rows_addr | row_size) & 15) == 0;
    vk_pipeline & pipeline = v4 ? ctx->device->pipeline_cache_fill_v4 : ctx->device->pipeline_cache_fill_u32;

    const vk_op_cache_fill_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst), host, rows_addr, row_size, (uint32_t) dst->ne[0], (uint32_t) (row_size/(v4 ? 16 : 4)),
    };

    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { VK_CACHE_FILL_WG, 1, 1 });
}

static bool ggml_vk_internal_op_is(const ggml_tensor * node, const char * id) {
    const char * node_id = ggml_internal_op_id(node);
    return node_id != nullptr && strcmp(node_id, id) == 0;
}

// a function of the host called from within the graph: ggml-cuda/internal-ops.cu describes the two ops
//
// ggml_internal_host_call: a shader copies the tensors to the host memory. The commands up to it are submitted, and a thread of
// the backend calls the function when they are done, while the thread of the application records and submits the nodes that follow.
// The commands from the first node that takes the result of the call on are submitted when the function has returned.
// The thread of the backend spins while a graph with calls is computed: an application is slowed down by it when its own
// threads or other programs use all the CPUs
#define VK_HOST_CALL_MAX_ARGS 4
#define VK_HOST_CALL_WAIT_MS  1000
#define VK_HOST_CALL_IDLE_US  2000 // the thread sleeps when no call came for this long

struct vk_host_caller {
    std::thread             thread;
    std::mutex              mutex;
    std::condition_variable cv;
    bool                    stop = false;

    std::atomic<int64_t> n_posted{0};
    std::atomic<int64_t> n_served{0};

    // of the call posted last
    void (*fn)(void *) = nullptr;
    void * user        = nullptr;

    // Neptune: GGML_VK_HOST_CALL_EVENTS=1: the shader of the call is followed by an event that the caller thread polls. That is a read of
    // memory, while the fence needs a submission of its own and an interrupt.
    // 2: also the device waits for the function, with a shader that polls a counter in memory that it does not cache (host_wait.comp).
    // All commands are submitted ahead, so the device is not idle between a call and the submission that follows it.
    // A wait has a limit of VK_HOST_CALL_WAIT_MS, far below the time after which the driver resets the device. An event of the driver has none.
    // The events are used in turn. A graph has fewer calls than half of them, and the graphs before the last one are finished.
    static constexpr int64_t N_CALLS = 256;
    struct call {
        vk::Event called;
        void (*fn)(void *) = nullptr;
        void * user        = nullptr;
    };
    int               events = 0;

    // see host_wait.comp
    struct sync_t {
        alignas(64) std::atomic<uint32_t> served;
        alignas(64) std::atomic<uint32_t> timeout;
        std::atomic<uint32_t> ticks;
    };
    sync_t *          sync = nullptr;
    std::vector<call> calls;

    vk::Device device;
    vk::Fence  fence; // signaled when the commands up to the call posted last are done

    // Neptune: GGML_VK_HOST_CALL_PROF=N logs the average times of N calls
    int     prof = 0;
    int64_t n_prof = 0;
    double  us_fence = 0; // from the post until the thread sees the fence: the device works on the commands up to the call
    double  us_fn    = 0; // the function
    double  us_join  = 0; // the application waits for the function
    std::chrono::steady_clock::time_point t_post;
};

static double vk_us_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
}

static void ggml_vk_host_caller_main(vk_host_caller * hc) {
    int64_t n_served = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(hc->mutex);
            hc->cv.wait(lock, [&] { return hc->stop || hc->n_posted.load() != n_served; });
            if (hc->stop) {
                return;
            }
        }
        // the calls of a graph follow each other closely: spin between them
        auto t_last = std::chrono::steady_clock::now();
        for (int64_t i = 1; ; ++i) {
            if (hc->n_posted.load() == n_served) {
                YIELD();
                if (i % 1024 == 0 && std::chrono::steady_clock::now() - t_last > std::chrono::microseconds(VK_HOST_CALL_IDLE_US)) {
                    break;
                }
                continue;
            }
            const vk_host_caller::call * call = hc->events > 0 ? &hc->calls[n_served % vk_host_caller::N_CALLS] : nullptr;
            for (;;) {
                const vk::Result result = call ? hc->device.getEventStatus(call->called) : hc->device.getFenceStatus(hc->fence);
                if (result == vk::Result::eSuccess || result == vk::Result::eEventSet) {
                    break;
                }
                GGML_ASSERT(result == vk::Result::eNotReady || result == vk::Result::eEventReset);
                for (int k = 0; k < (call ? 8 : 64); ++k) {
                    YIELD();
                }
            }
            if (call == nullptr) {
                hc->device.resetFences({ hc->fence });
            }
            ggml_vk_timeline_mark("called");
            void (*fn)(void *) = call ? call->fn   : hc->fn;
            void * user        = call ? call->user : hc->user;
            if (hc->prof > 0) {
                hc->us_fence += vk_us_since(hc->t_post);
                const auto t0 = std::chrono::steady_clock::now();
                fn(user);
                hc->us_fn += vk_us_since(t0);
                if (++hc->n_prof == hc->prof) {
                    const double k = 1.0/hc->n_prof;
                    GGML_LOG_INFO("host_call_prof: %lld calls, average: until the fence %.0f us, function %.0f us, the application waited %.0f us\n",
                        (long long) hc->n_prof, hc->us_fence*k, hc->us_fn*k, hc->us_join*k);
                    hc->n_prof = 0;
                    hc->us_fence = hc->us_fn = hc->us_join = 0;
                }
            } else {
                fn(user);
            }
            ggml_vk_timeline_mark("served");
            if (hc->events > 1) {
                hc->sync->served.store((uint32_t) (n_served + 1), std::memory_order_seq_cst);
            }
            hc->n_served.store(++n_served);
            t_last = std::chrono::steady_clock::now();
        }
    }
}

static void * ggml_vk_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

// the buffer device address of host memory of the device, 0 if the device cannot access it
static uint64_t ggml_vk_host_bda(const vk_device & device, const void * ptr) {
    vk_buffer buf    = nullptr;
    size_t    offset = 0;
    ggml_vk_host_get(device, ptr, buf, offset);
    return buf != nullptr && buf->bda_addr != 0 ? buf->bda_addr + offset : 0;
}

static bool ggml_vk_host_call_supported(const vk_device & device, const ggml_tensor * op) {
    if (device->pipeline_host_call == nullptr || device->serialize_submissions) {
        return false;
    }
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        const size_t size = ggml_nbytes(op->src[n_args]);
        if (!ggml_is_contiguous(op->src[n_args]) || size % 4 != 0 || size/4 > UINT32_MAX) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > VK_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_vk_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_vk_host_bda(device, host) != 0 && ggml_vk_internal_address(op, 1) != nullptr);
}

static vk_host_caller * ggml_vk_get_host_caller(ggml_backend_vk_context * ctx) {
    if (ctx->host_caller == nullptr) {
        ctx->host_caller = new vk_host_caller;
        ctx->host_caller->device = ctx->device->device;
        ctx->host_caller->fence  = ctx->device->device.createFence({});
        if (const char * e = getenv("GGML_VK_HOST_CALL_PROF")) {
            ctx->host_caller->prof = atoi(e);
        }
        if (const char * e = getenv("GGML_VK_HOST_CALL_EVENTS"); e != nullptr && getenv("GGML_VK_PERF_LOGGER") == nullptr) {
            ctx->host_caller->events = std::clamp(atoi(e), 0, 2);
        }
        if (ctx->host_caller->events > 1) {
            static_assert(sizeof(vk_host_caller::sync_t) == 128 && offsetof(vk_host_caller::sync_t, timeout) == 64 && offsetof(vk_host_caller::sync_t, ticks) == 68);
            void * mem = ctx->device->pipeline_host_wait ? ggml_vk_host_malloc(sizeof(vk_host_caller::sync_t), true) : nullptr;
            if (mem == nullptr) {
                GGML_LOG_WARN("ggml_vulkan: the device cannot wait for the host, GGML_VK_HOST_CALL_EVENTS=1 is used\n");
                ctx->host_caller->events = 1;
            } else {
                memset(mem, 0, sizeof(vk_host_caller::sync_t));
                ctx->host_caller->sync = (vk_host_caller::sync_t *) mem;
            }
        }
        if (ctx->host_caller->events > 0) {
            ctx->host_caller->calls.resize(vk_host_caller::N_CALLS);
            for (auto & c : ctx->host_caller->calls) {
                c.called = ctx->device->device.createEvent({});
            }
        }
        ctx->host_caller->thread = std::thread(ggml_vk_host_caller_main, ctx->host_caller);
    }
    return ctx->host_caller;
}

static void ggml_vk_host_call(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    vk_op_host_call_push_constants pc = {};
    while (pc.n_args < VK_HOST_CALL_MAX_ARGS && dst->src[pc.n_args] != nullptr) {
        pc.src[pc.n_args]    = ggml_vk_tensor_bda(ctx, dst->src[pc.n_args]);
        pc.n_unit[pc.n_args] = (uint32_t) (ggml_nbytes(dst->src[pc.n_args])/4);
        pc.n_args++;
    }
    pc.host = ggml_vk_host_bda(ctx->device, ggml_vk_internal_address(dst, 0));
    pc.dst  = ggml_vk_tensor_bda(ctx, dst);
    GGML_ASSERT(pc.host != 0);

    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_host_call, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_host_call, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });

    vk_host_caller * hc = ggml_vk_get_host_caller(ctx);
    if (hc->events > 0) {
        // signaled when the shader is done and its writes are visible to the host
        vk_host_caller::call & c = hc->calls[hc->n_posted.load() % vk_host_caller::N_CALLS];
        ctx->device->device.resetEvent(c.called);
        auto & buf = subctx->s->buffer->buf;
        buf.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eHost, {},
            { { vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eShaderRead } }, {}, {});
        buf.setEvent(c.called, vk::PipelineStageFlagBits::eComputeShader);
    }
}

bool ggml_vk_host_call_device_waits(ggml_backend_vk_context * ctx) {
    return ctx->host_caller != nullptr && ctx->host_caller->events > 1;
}

// the commands recorded after this wait for the function of the call posted last
void ggml_vk_host_call_wait(ggml_backend_vk_context * ctx, vk_context & subctx) {
    vk_host_caller * hc = ctx->host_caller;
    const vk_op_host_wait_push_constants pc = {
        ggml_vk_host_bda(ctx->device, hc->sync),
        (uint64_t) (VK_HOST_CALL_WAIT_MS*1e6/ctx->device->properties.limits.timestampPeriod),
        (uint32_t) hc->n_posted.load(),
        1500000, // a second limit: a read of the host memory takes about 1 us
    };
    vk_buffer sync_buf  = nullptr;
    size_t    sync_offs = 0;
    ggml_vk_host_get(ctx->device, hc->sync, sync_buf, sync_offs);
    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_host_wait, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_host_wait, { vk_subbuffer{ sync_buf, sync_offs, sizeof(vk_host_caller::sync_t) } }, pc, { 1, 1, 1 });
    ggml_vk_sync_buffers(ctx, subctx);
    ctx->host_call_pending = false;
}

// sum of the waits of the device since the start in ns, for GGML_VK_TIMELINE
uint64_t ggml_vk_host_call_wait_ns(ggml_backend_vk_context * ctx) {
    vk_host_caller * hc = ctx->host_caller;
    return hc != nullptr && hc->sync != nullptr ? (uint64_t) (hc->sync->ticks.load()*(double) ctx->device->properties.limits.timestampPeriod) : 0;
}

bool ggml_vk_host_call_timed_out(ggml_backend_vk_context * ctx) {
    vk_host_caller * hc = ctx->host_caller;
    if (hc == nullptr || hc->sync == nullptr || hc->sync->timeout.load() == 0) {
        return false;
    }
    ggml_vk_synchronize(ctx);
    hc->sync->timeout.store(0);
    GGML_LOG_ERROR("ggml_vulkan: the host took more than %d ms for its experts, the last result is wrong\n", VK_HOST_CALL_WAIT_MS);
    return true;
}

void ggml_vk_host_call_post(ggml_backend_vk_context * ctx, const ggml_tensor * node) {
    GGML_ASSERT(!ctx->host_call_pending);
    vk_host_caller * hc = ggml_vk_get_host_caller(ctx);

    void (*fn)(void *) = (void (*)(void *)) ggml_vk_internal_address(node, 1);
    void * user        = ggml_vk_internal_address(node, 2);
    if (hc->events > 0) {
        GGML_ASSERT(hc->n_posted.load() - hc->n_served.load() < vk_host_caller::N_CALLS/2);
        vk_host_caller::call & c = hc->calls[hc->n_posted.load() % vk_host_caller::N_CALLS];
        c.fn   = fn;
        c.user = user;
    } else {
        // signaled when all the commands submitted so far are done
        ctx->device->compute_queue->handle->submit({}, hc->fence);
        hc->fn   = fn;
        hc->user = user;
    }
    hc->t_post = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(hc->mutex);
        hc->n_posted.fetch_add(1);
    }
    hc->cv.notify_one();
    ctx->host_call_pending = true;
}

static void ggml_vk_host_call_wait_served(ggml_backend_vk_context * ctx, int64_t n) {
    vk_host_caller * hc = ctx->host_caller;
    const auto t0 = std::chrono::steady_clock::now();
    while (hc->n_served.load() < n) {
        YIELD();
    }
    if (hc->prof > 0) {
        hc->us_join += vk_us_since(t0);
    }
}

// all calls, their commands must be submitted
void ggml_vk_host_call_join(ggml_backend_vk_context * ctx) {
    if (ctx->host_call_pending || ctx->host_call_gated || ggml_vk_host_call_device_waits(ctx)) {
        ggml_vk_host_call_wait_served(ctx, ctx->host_caller->n_posted.load());
    }
    ctx->host_call_pending = false;
    ctx->host_call_gated   = false;
}

// the commands recorded from now on read the result of the call posted last
void ggml_vk_host_call_set_gate(ggml_backend_vk_context * ctx) {
    ctx->host_call_gate    = ctx->host_caller->n_posted.load();
    ctx->host_call_gated   = true;
    ctx->host_call_pending = false;
}

// before the submit of commands that read the result of a call: a later call can be part of the same commands
void ggml_vk_host_call_join_gate(ggml_backend_vk_context * ctx) {
    if (ctx->host_call_gated) {
        ggml_vk_host_call_wait_served(ctx, ctx->host_call_gate);
        ctx->host_call_gated = false;
    }
}

// the thread of the calls polls an event, so the commands after a call can be in the same submission
bool ggml_vk_host_call_in_submission(ggml_backend_vk_context * ctx) {
    static const bool enabled = getenv("GGML_VK_HOST_CALL_SPLIT") == nullptr;
    return enabled && ggml_vk_get_host_caller(ctx)->events > 0;
}

void ggml_vk_host_call_free(ggml_backend_vk_context * ctx) {
    vk_host_caller * hc = ctx->host_caller;
    if (hc == nullptr) {
        return;
    }
    ggml_vk_host_call_join(ctx);
    {
        std::lock_guard<std::mutex> lock(hc->mutex);
        hc->stop = true;
    }
    hc->cv.notify_one();
    hc->thread.join();
    ctx->device->device.destroyFence(hc->fence);
    for (auto & c : hc->calls) {
        ctx->device->device.destroyEvent(c.called);
    }
    ggml_vk_host_free(hc->sync);
    delete hc;
    ctx->host_caller = nullptr;
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
static bool ggml_vk_host_add_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (device->pipeline_host_add_f32 == nullptr ||
            x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x))) ||
            x->ne[0] > UINT32_MAX || ggml_nrows(x) > 65535 || ggml_nelements(x) > UINT32_MAX) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_vk_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_vk_host_bda(device, host) != 0);
}

static void ggml_vk_host_add(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];

    const uint64_t host     = ggml_vk_host_bda(ctx->device, ggml_vk_internal_address(dst, 0));
    const uint64_t dst_addr = ggml_vk_tensor_bda(ctx, dst);
    GGML_ASSERT(host != 0);

    const bool    v4       = dst->ne[0] % 4 == 0 && ((host | dst_addr) & 15) == 0;
    const int64_t n        = v4 ? dst->ne[0]/4 : dst->ne[0];
    vk_pipeline & pipeline = v4 ? ctx->device->pipeline_host_add_v4 : ctx->device->pipeline_host_add_f32;

    const vk_op_host_add_push_constants pc = {
        ggml_vk_tensor_bda(ctx, ticket), rows != nullptr ? ggml_vk_tensor_bda(ctx, rows) : 0, host, dst_addr, (uint32_t) n,
    };

    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { (uint32_t) ggml_nrows(dst), (uint32_t) ((n + 255)/256), 1 });
}

static bool ggml_vk_f32_contiguous(const ggml_tensor * t, int64_t n) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
}

// ggml_internal_gdp_step: src q, k, v, beta, decay, gate, conv, conv_s, state, norm. In place on conv_s and state
static bool ggml_vk_gdp_step_supported(const vk_device & device, const ggml_tensor * op) {
    if (device->pipeline_gdp_step == nullptr || op->src[4] == nullptr || op->src[9] == nullptr) {
        return false;
    }
    const int64_t H  = ggml_nelements(op->src[4]);
    const int64_t ch = H*(128*4 + 64*3);
    return ggml_vk_f32_contiguous(op, 64*H) &&
        ggml_vk_f32_contiguous(op->src[0], 128*H) && ggml_vk_f32_contiguous(op->src[1], 3*128*H) && ggml_vk_f32_contiguous(op->src[2], 3*64*H) &&
        ggml_vk_f32_contiguous(op->src[3], 3*H) && ggml_vk_f32_contiguous(op->src[4], H) && ggml_vk_f32_contiguous(op->src[5], 64*H) &&
        ggml_vk_f32_contiguous(op->src[6], 4*ch) && ggml_vk_f32_contiguous(op->src[7], 3*ch) && ggml_vk_f32_contiguous(op->src[8], 128*128*H) &&
        ggml_vk_f32_contiguous(op->src[9], 64*H);
}

static float ggml_vk_internal_op_param_f32(const ggml_tensor * op, int i) {
    float v;
    memcpy(&v, &op->op_params[GGML_INTERNAL_OP_PARAMS + i], sizeof(v));
    return v;
}

static void ggml_vk_gdp_step(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    vk_op_gdp_step_push_constants pc = {};
    for (int i = 0; i < 10; ++i) {
        pc.src[i] = ggml_vk_tensor_bda(ctx, dst->src[i]);
    }
    pc.dst   = ggml_vk_tensor_bda(ctx, dst);
    pc.H     = (uint32_t) ggml_nelements(dst->src[4]);
    pc.eps   = ggml_vk_internal_op_param_f32(dst, 0);
    pc.scale = 1.0f/sqrtf(128.0f); // as in ggml_gated_delta_net
    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_gdp_step, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_gdp_step, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { pc.H, 1, 1 });
}

// ggml_internal_cell_mask: src first [n_kv], or the cell of token 0 [1]
static bool ggml_vk_cell_mask_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * first = op->src[0];
    return device->pipeline_cell_mask != nullptr && op->type == GGML_TYPE_F16 && ggml_is_contiguous(op) && op->ne[0] % 2 == 0 && op->ne[1] <= 65535 && op->ne[0] <= 2*256*65535ll &&
        op->ne[2] == 1 && op->ne[3] == 1 && first != nullptr && first->type == GGML_TYPE_I32 && ggml_is_contiguous(first) && (ggml_nelements(first) == op->ne[0] || ggml_nelements(first) == 1);
}

static void ggml_vk_cell_mask(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const vk_op_cell_mask_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst->src[0]), ggml_vk_tensor_bda(ctx, dst), (uint32_t) dst->ne[0], dst->op_params[GGML_INTERNAL_OP_PARAMS],
    };
    vk_pipeline & pipeline = ggml_nelements(dst->src[0]) == 1 ? ctx->device->pipeline_cell_mask_prefix : ctx->device->pipeline_cell_mask;
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { CEIL_DIV(pc.n_kv, 512), (uint32_t) dst->ne[1], 1 });
}

// ggml_internal_hc_read: src streams [3, n_embd*n_tokens], weights [3], norm [n_embd]
static bool ggml_vk_hc_read_supported(const vk_device & device, const ggml_tensor * op) {
    const int64_t n_embd = op->ne[0];
    return device->pipeline_hc_read != nullptr && n_embd == 3072 && op->ne[2] == 1 && op->ne[3] == 1 && op->ne[1] <= 65535 && ggml_vk_f32_contiguous(op, ggml_nelements(op)) &&
        ggml_vk_f32_contiguous(op->src[0], 3*ggml_nelements(op)) && ggml_vk_f32_contiguous(op->src[1], 3) && ggml_vk_f32_contiguous(op->src[2], n_embd);
}

static void ggml_vk_hc_read(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const vk_op_hc_read_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst->src[0]), ggml_vk_tensor_bda(ctx, dst->src[1]), ggml_vk_tensor_bda(ctx, dst->src[2]), ggml_vk_tensor_bda(ctx, dst),
        (uint32_t) dst->ne[0], ggml_vk_internal_op_param_f32(dst, 0),
    };
    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_hc_read, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_hc_read, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { (uint32_t) dst->ne[1], 1, 1 });
}

// ggml_internal_hc_write: src streams [3, n], mix [3, 3], weights [3], update [n]
static bool ggml_vk_hc_write_supported(const vk_device & device, const ggml_tensor * op) {
    return device->pipeline_hc_write != nullptr && op->ne[0] == 3 && ggml_nelements(op) <= UINT32_MAX && ggml_vk_f32_contiguous(op, ggml_nelements(op)) &&
        ggml_vk_f32_contiguous(op->src[0], ggml_nelements(op)) && ggml_vk_f32_contiguous(op->src[1], 9) && ggml_vk_f32_contiguous(op->src[2], 3) &&
        ggml_vk_f32_contiguous(op->src[3], ggml_nelements(op)/3);
}

static void ggml_vk_hc_write(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const vk_op_hc_write_push_constants pc = {
        ggml_vk_tensor_bda(ctx, dst->src[0]), ggml_vk_tensor_bda(ctx, dst->src[1]), ggml_vk_tensor_bda(ctx, dst->src[2]), ggml_vk_tensor_bda(ctx, dst->src[3]),
        ggml_vk_tensor_bda(ctx, dst), (uint32_t) (ggml_nelements(dst)/3),
    };
    const uint32_t n_wg = CEIL_DIV(pc.n, 256);
    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_hc_write, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_hc_write, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { std::min(n_wg, 65535u), CEIL_DIV(n_wg, 65535u), 1 });
}

// ggml_internal_gdp_pair: src hist, state, pk, pv, pgb, n_rep, and for 1 or 2 new tokens q, k, v, beta, decay, gate, conv, norm
// without new tokens the result has no data
static uint32_t ggml_vk_gdp_pair_tokens(const ggml_tensor * op) {
    return op->src[6] == nullptr ? 0 : (uint32_t) op->ne[1];
}

static bool ggml_vk_gdp_pair_supported(const vk_device & device, const ggml_tensor * op) {
    const int64_t T = ggml_vk_gdp_pair_tokens(op);
    if (T > 2 || device->pipeline_gdp_pair[0] == nullptr || op->src[5] == nullptr || (T > 0 && op->src[13] == nullptr)) {
        return false;
    }
    const int64_t H      = ggml_nelements(op->src[1])/(128*128);
    const int64_t ch     = H*(128*4 + 64*3);
    const int64_t n_pend = H > 0 ? ggml_nelements(op->src[4])/(2*3*H) : 0;
    if (n_pend < 2 || !ggml_vk_f32_contiguous(op->src[0], ch*(3 + n_pend)) || !ggml_vk_f32_contiguous(op->src[1], 128*128*H) ||
            !ggml_vk_f32_contiguous(op->src[2], 128*H*3*n_pend) || !ggml_vk_f32_contiguous(op->src[3], 128*H*3*n_pend) || !ggml_vk_f32_contiguous(op->src[4], 2*3*H*n_pend) ||
            op->src[5]->type != GGML_TYPE_I32 || ggml_nelements(op->src[5]) != 1) {
        return false;
    }
    return T == 0 || (ggml_vk_f32_contiguous(op, 64*H*T) &&
        ggml_vk_f32_contiguous(op->src[6], 128*H*T) && ggml_vk_f32_contiguous(op->src[7], 3*128*H*T) && ggml_vk_f32_contiguous(op->src[8], 3*64*H*T) &&
        ggml_vk_f32_contiguous(op->src[9], 3*H*T) && ggml_vk_f32_contiguous(op->src[10], H*T) && ggml_vk_f32_contiguous(op->src[11], 64*H*T) &&
        ggml_vk_f32_contiguous(op->src[12], 4*ch) && ggml_vk_f32_contiguous(op->src[13], 64*H));
}

static void ggml_vk_gdp_pair(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const uint32_t T = ggml_vk_gdp_pair_tokens(dst);
    vk_op_gdp_pair_push_constants pc = {};
    for (int i = 0; i < 6; ++i) {
        pc.src[8 + i] = ggml_vk_tensor_bda(ctx, dst->src[i]);
    }
    for (int i = 0; i < 8 && T > 0; ++i) {
        pc.src[i] = ggml_vk_tensor_bda(ctx, dst->src[6 + i]);
    }
    pc.dst    = ggml_vk_tensor_bda(ctx, dst);
    pc.H      = (uint32_t) (ggml_nelements(dst->src[1])/(128*128));
    pc.n_pend = (uint32_t) (ggml_nelements(dst->src[4])/(2*3*pc.H));
    pc.eps    = ggml_vk_internal_op_param_f32(dst, 0);
    pc.scale  = 1.0f/sqrtf(128.0f); // as in ggml_gated_delta_net
    vk_pipeline & pipeline = ctx->device->pipeline_gdp_pair[T];
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { pc.H, 1, 1 });
}

// distance of two channels and of two tokens in the last 3 tokens of the channels: [3*ch], or [ch, 3] in a memory that can roll back
static void ggml_vk_gdp_conv_layout(const ggml_tensor * conv_s, uint32_t & s_ch, uint32_t & s_t) {
    const bool by_channel = conv_s->ne[1] == 1;
    s_ch = by_channel ? 3 : 1;
    s_t  = by_channel ? 1 : (uint32_t) conv_s->ne[0];
}

// ggml_internal_gdp_prep: src q [128*H, T], k [3*128*H, T], v [3*64*H, T], conv [4, ch], conv_s [3, ch], result [704, T, H]
static bool ggml_vk_gdp_prep_supported(const vk_device & device, const ggml_tensor * op) {
    if (device->pipeline_gdp_prep == nullptr || op->src[4] == nullptr || op->ne[0] != 704) {
        return false;
    }
    const int64_t T  = op->ne[1];
    const int64_t H  = op->ne[2];
    const int64_t ch = 704*H;
    return H % 2 == 0 && ggml_vk_f32_contiguous(op, ch*T) && ggml_vk_f32_contiguous(op->src[0], 128*H*T) && ggml_vk_f32_contiguous(op->src[1], 3*128*H*T) &&
        ggml_vk_f32_contiguous(op->src[2], 3*64*H*T) && ggml_vk_f32_contiguous(op->src[3], 4*ch) && ggml_vk_f32_contiguous(op->src[4], 3*ch);
}

static void ggml_vk_gdp_prep(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    vk_op_gdp_prep_push_constants pc = {};
    for (int i = 0; i < 5; ++i) {
        pc.src[i] = ggml_vk_tensor_bda(ctx, dst->src[i]);
    }
    pc.dst = ggml_vk_tensor_bda(ctx, dst);
    pc.T   = (uint32_t) dst->ne[1];
    pc.H   = (uint32_t) dst->ne[2];
    ggml_vk_gdp_conv_layout(dst->src[4], pc.s_ch, pc.s_t);
    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_gdp_prep, 1);
    // blocks of 128 channels, and of 8 tokens
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_gdp_prep, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { pc.H*704/128, CEIL_DIV(pc.T, 8u), 1 });
}

// ggml_internal_gdp_scan: src the result of gdp_prep, beta [3*H, T], decay [H, T], state [128, 128, H], q, k, v, conv_s, result [64*H, T]
static bool ggml_vk_gdp_scan_supported(const vk_device & device, const ggml_tensor * op) {
    if (device->pipeline_gdp_scan == nullptr || op->src[7] == nullptr || op->src[0]->ne[0] != 704) {
        return false;
    }
    const int64_t T  = op->src[0]->ne[1];
    const int64_t H  = op->src[0]->ne[2];
    const int64_t ch = 704*H;
    return ggml_vk_f32_contiguous(op, 64*H*T) && ggml_vk_f32_contiguous(op->src[0], ch*T) && ggml_vk_f32_contiguous(op->src[1], 3*H*T) && ggml_vk_f32_contiguous(op->src[2], H*T) &&
        ggml_vk_f32_contiguous(op->src[3], 128*128*H) && ggml_vk_f32_contiguous(op->src[4], 128*H*T) && ggml_vk_f32_contiguous(op->src[5], 3*128*H*T) &&
        ggml_vk_f32_contiguous(op->src[6], 3*64*H*T) && ggml_vk_f32_contiguous(op->src[7], 3*ch);
}

static void ggml_vk_gdp_scan(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    vk_op_gdp_scan_push_constants pc = {};
    for (int i = 0; i < 8; ++i) {
        pc.src[i] = ggml_vk_tensor_bda(ctx, dst->src[i]);
    }
    pc.dst   = ggml_vk_tensor_bda(ctx, dst);
    pc.T     = (uint32_t) dst->src[0]->ne[1];
    pc.H     = (uint32_t) dst->src[0]->ne[2];
    pc.scale = 1.0f/sqrtf(128.0f); // as in ggml_gated_delta_net
    ggml_vk_gdp_conv_layout(dst->src[7], pc.s_ch, pc.s_t);
    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_gdp_scan, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_gdp_scan, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { pc.H, 16, 1 });
}

// ggml_internal_expert_mul: MUL_MAT_ID of MXFP4 experts for many tokens, src experts, activations, ids. Params: scale_in, scale_out
//   scale_out > 0: F32 activations, the result is relu(scale_out*tanh(scale_in*x))^2 as F16
//   else:          F16 activations, F32 result
// Same values as the separate nodes: the shader converts the activations to f16 before the product in any case.
static vk_expert_mul ggml_vk_expert_mul_get(const vk_device & device, const ggml_tensor * op) {
    vk_expert_mul res{};
    memcpy(&res.scale_in,  &op->op_params[GGML_INTERNAL_OP_PARAMS + 0], sizeof(float));
    memcpy(&res.scale_out, &op->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    res.pipeline = res.scale_out > 0.0f ? device->pipeline_expert_up_act_wave : device->pipeline_expert_down_f16_wave;
    return res;
}

static bool ggml_vk_expert_mul_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const ggml_tensor * ids = op->src[2];
    const vk_expert_mul expert = ggml_vk_expert_mul_get(device, op);
    const bool act = expert.scale_out > 0.0f;
    return expert.pipeline != nullptr && w->type == GGML_TYPE_MXFP4 && ids->type == GGML_TYPE_I32 && x->type == (act ? GGML_TYPE_F32 : GGML_TYPE_F16) && op->type == (act ? GGML_TYPE_F16 : GGML_TYPE_F32) &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(op) && w->ne[0] % 128 == 0 && w->ne[1] % 4 == 0 && x->ne[0] == w->ne[0] && op->ne[0] == w->ne[1] &&
        op->ne[1] == ids->ne[0] && op->ne[2] == ids->ne[1] && op->ne[3] == 1 && ids->ne[0] <= UINT16_MAX && ids->ne[1] <= UINT16_MAX &&
        ggml_nbytes(w) <= device->properties.limits.maxStorageBufferRange && ggml_nbytes(op) <= device->properties.limits.maxStorageBufferRange && ggml_nbytes(x) <= device->properties.limits.maxStorageBufferRange;
}

static void ggml_vk_expert_mul(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const vk_expert_mul expert = ggml_vk_expert_mul_get(ctx->device, dst);
    // the params of a custom op are not those of a product
    ggml_tensor node = *dst;
    node.op = GGML_OP_MUL_MAT_ID;
    memset(node.op_params, 0, sizeof(node.op_params));
    ggml_vk_mul_mat_id_q_f16(ctx, subctx, dst->src[0], dst->src[1], dst->src[2], &node, &expert);
}

// ggml_internal_stream_acquire: the tensor holds a tensor of host memory from here on, in place. The copy runs on a second queue while
// the graph computes. ggml_internal_stream_release: the nodes before this one are the last that read it, the next copy to the same
// place can start. The acquires and the releases of a graph alternate.
//
// All copies of a graph are submitted before its nodes. Two timeline semaphores order them: copy k waits until the graph has released
// the tensor that was in its place before, and the nodes after acquire k wait for copy k.
struct vk_stream {
    vk::Semaphore copied;   // number of finished copies
    vk::Semaphore released; // number of releases
    uint64_t      n = 0;    // copies of all graphs so far
    uint64_t      i_acquire = 0;
    uint64_t      i_release = 0;

    vk::CommandPool pool;
    struct buffer { vk::CommandBuffer buf; uint64_t value; };
    std::vector<buffer> buffers; // free when `copied` reaches the value
};

static bool ggml_vk_stream_acquire_supported(const vk_device & device, const ggml_tensor * op) {
    if (device->single_queue || !device->transfer_queue || device->transfer_queue->handle == device->compute_queue->handle || op->view_src == nullptr) {
        return false;
    }
    int64_t size;
    memcpy(&size, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(size));
    vk_buffer buf    = nullptr;
    size_t    offset = 0;
    ggml_vk_host_get(device, ggml_vk_internal_address(op, 0), buf, offset);
    // a graph that is only measured has no host memory
    return (buf != nullptr || ggml_vk_internal_address(op, 0) == nullptr) && size > 0 && size % 4 == 0 && size <= (int64_t) ggml_nbytes(op);
}

static bool ggml_vk_stream_release_supported(const vk_device & device, const ggml_tensor * op) {
    return !device->single_queue && op->view_src != nullptr;
}

bool ggml_vk_stream_begin(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph) {
    struct copy { const ggml_tensor * node; vk_buffer dst; uint64_t dst_offset; int prev; };
    std::vector<copy> copies;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_vk_internal_op_is_stream_acquire(node)) {
            continue;
        }
        const vk_subbuffer dst = ggml_vk_tensor_subbuffer(ctx, node, true);
        copy c = { node, dst.buffer, vk_tensor_offset(node) + node->view_offs, -1 };
        for (size_t j = 0; j < copies.size(); ++j) {
            if (copies[j].dst == c.dst && copies[j].dst_offset == c.dst_offset) {
                c.prev = j;
            }
        }
        copies.push_back(c);
    }
    if (copies.empty()) {
        return false;
    }

    vk::Device dev = ctx->device->device;
    if (ctx->stream == nullptr) {
        ctx->stream = new vk_stream;
        vk::SemaphoreTypeCreateInfo type_info { vk::SemaphoreType::eTimeline, 0 };
        vk::SemaphoreCreateInfo info {};
        info.setPNext(&type_info);
        ctx->stream->copied   = dev.createSemaphore(info);
        ctx->stream->released = dev.createSemaphore(info);
        ctx->stream->pool     = dev.createCommandPool({ vk::CommandPoolCreateFlagBits::eResetCommandBuffer, ctx->device->transfer_queue->queue_family_index });
    }
    vk_stream & st = *ctx->stream;
    st.i_acquire = st.n;
    st.i_release = st.n;

    // the place of the first copies can be in use by a graph without copies
    ggml_vk_synchronize(ctx);

    const uint64_t n_done = dev.getSemaphoreCounterValue(st.copied);
    for (size_t k = 0; k < copies.size(); ++k) {
        const copy & c = copies[k];
        int64_t size;
        memcpy(&size, &c.node->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(size));
        vk_buffer src    = nullptr;
        size_t    offset = 0;
        ggml_vk_host_get(ctx->device, ggml_vk_internal_address(c.node, 0), src, offset);
        GGML_ASSERT(src != nullptr);

        const uint64_t value = st.n + k + 1;
        auto it = std::find_if(st.buffers.begin(), st.buffers.end(), [&](const vk_stream::buffer & b) { return b.value <= n_done; });
        if (it == st.buffers.end()) {
            st.buffers.push_back({ dev.allocateCommandBuffers({ st.pool, vk::CommandBufferLevel::ePrimary, 1 })[0], 0 });
            it = st.buffers.end() - 1;
        }
        it->value = value;
        it->buf.begin(vk::CommandBufferBeginInfo { vk::CommandBufferUsageFlagBits::eOneTimeSubmit });
        it->buf.copyBuffer(src->buffer, c.dst->buffer, vk::BufferCopy { offset, c.dst_offset, (vk::DeviceSize) size });
        it->buf.end();

        const uint64_t wait_value = c.prev >= 0 ? st.n + c.prev + 1 : st.n;
        vk::TimelineSemaphoreSubmitInfo tl_info { 1, &wait_value, 1, &value };
        const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eTransfer;
        vk::SubmitInfo info { 1, &st.released, &stage, 1, &it->buf, 1, &st.copied };
        info.setPNext(&tl_info);
        ctx->device->transfer_queue->handle->submit({ info }, {});
    }
    st.n += copies.size();
    return true;
}

static void ggml_vk_stream_acquire(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    GGML_UNUSED(dst);
    // ggml_backend_vk_graph_compute has started a new submission for this node
    subctx->s->wait_semaphores.push_back({ ctx->stream->copied, ++ctx->stream->i_acquire });
    if (ctx->active_capture_graph) {
        ctx->active_capture_graph->disabled = true;
    }
}

static void ggml_vk_stream_release(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    GGML_UNUSED(dst);
    // the submission ends with this node
    subctx->s->signal_semaphores.push_back({ ctx->stream->released, ++ctx->stream->i_release });
}

// Copies from pinned host memory on the second queue, while graphs run on the first one. The host waits for them before it submits the graph
// that reads the tensors. One start at a time.
struct vk_host_copies {
    vk::Semaphore     done; // number of finished starts
    uint64_t          n = 0;
    vk::CommandPool   pool;
    vk::CommandBuffer buf;
};

bool ggml_backend_vk_host_copies_start(ggml_backend_t backend, const ggml_internal_host_copy * copies, int n) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *) backend->context;
    const vk_device & device = ctx->device;
    if (device->single_queue || !device->transfer_queue || device->transfer_queue->handle == device->compute_queue->handle) {
        return false;
    }
    if (n == 0) {
        return true;
    }
    vk::Device dev = device->device;
    struct item { vk_buffer src; vk_buffer dst; vk::BufferCopy region; };
    std::vector<item> items;
    for (int i = 0; i < n; ++i) {
        item it;
        size_t offset = 0;
        ggml_vk_host_get(device, copies[i].src, it.src, offset);
        const vk_subbuffer dst = ggml_vk_tensor_subbuffer(ctx, copies[i].dst, true);
        if (it.src == nullptr || copies[i].offset + copies[i].size > ggml_nbytes(copies[i].dst) || copies[i].size % 4 != 0) {
            return false;
        }
        it.dst    = dst.buffer;
        it.region = vk::BufferCopy { offset, vk_tensor_offset(copies[i].dst) + copies[i].dst->view_offs + copies[i].offset, (vk::DeviceSize) copies[i].size };
        items.push_back(it);
    }
    if (ctx->host_copies == nullptr) {
        ctx->host_copies = new vk_host_copies;
        vk::SemaphoreTypeCreateInfo type_info { vk::SemaphoreType::eTimeline, 0 };
        vk::SemaphoreCreateInfo info {};
        info.setPNext(&type_info);
        ctx->host_copies->done = dev.createSemaphore(info);
        ctx->host_copies->pool = dev.createCommandPool({ vk::CommandPoolCreateFlagBits::eResetCommandBuffer, device->transfer_queue->queue_family_index });
        ctx->host_copies->buf  = dev.allocateCommandBuffers({ ctx->host_copies->pool, vk::CommandBufferLevel::ePrimary, 1 })[0];
    }
    vk_host_copies & hc = *ctx->host_copies;
    ggml_backend_vk_host_copies_wait(backend); // the command buffer is free after it
    hc.buf.begin(vk::CommandBufferBeginInfo { vk::CommandBufferUsageFlagBits::eOneTimeSubmit });
    for (size_t i = 0; i < items.size(); ) {
        std::vector<vk::BufferCopy> regions;
        const item & first = items[i];
        for (; i < items.size() && items[i].src == first.src && items[i].dst == first.dst; ++i) {
            regions.push_back(items[i].region);
        }
        hc.buf.copyBuffer(first.src->buffer, first.dst->buffer, regions);
    }
    hc.buf.end();
    const uint64_t value = ++hc.n;
    vk::TimelineSemaphoreSubmitInfo tl_info { 0, nullptr, 1, &value };
    vk::SubmitInfo info { 0, nullptr, nullptr, 1, &hc.buf, 1, &hc.done };
    info.setPNext(&tl_info);
    device->transfer_queue->handle->submit({ info }, {});
    return true;
}

void ggml_backend_vk_host_copies_wait(ggml_backend_t backend) {
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *) backend->context;
    if (ctx->host_copies == nullptr || ctx->host_copies->n == 0) {
        return;
    }
    const vk::SemaphoreWaitInfo info { vk::SemaphoreWaitFlags{}, 1, &ctx->host_copies->done, &ctx->host_copies->n };
    VK_CHECK(ctx->device->device.waitSemaphores(info, UINT64_MAX), "waitSemaphores", ctx->device);
}

void ggml_vk_stream_free(ggml_backend_vk_context * ctx) {
    if (ctx->host_copies != nullptr) {
        vk::Device dev = ctx->device->device;
        dev.destroyCommandPool(ctx->host_copies->pool);
        dev.destroySemaphore(ctx->host_copies->done);
        delete ctx->host_copies;
        ctx->host_copies = nullptr;
    }
    if (ctx->stream == nullptr) {
        return;
    }
    vk::Device dev = ctx->device->device;
    dev.destroyCommandPool(ctx->stream->pool);
    dev.destroySemaphore(ctx->stream->copied);
    dev.destroySemaphore(ctx->stream->released);
    delete ctx->stream;
    ctx->stream = nullptr;
}

bool ggml_vk_internal_op_is_stream_acquire(const ggml_tensor * node) {
    return ggml_vk_internal_op_is(node, "ggml_internal_stream_acquire");
}

bool ggml_vk_internal_op_is_stream_release(const ggml_tensor * node) {
    return ggml_vk_internal_op_is(node, "ggml_internal_stream_release");
}

bool ggml_vk_internal_op_is_host_call(const ggml_tensor * node) {
    return ggml_vk_internal_op_is(node, "ggml_internal_host_call");
}

bool ggml_vk_internal_op_reads_host_call(const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr;
                src = (src->op == GGML_OP_VIEW || src->op == GGML_OP_RESHAPE || src->op == GGML_OP_PERMUTE || src->op == GGML_OP_TRANSPOSE) ? src->src[0] : nullptr) {
            if (ggml_vk_internal_op_is_host_call(src)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_vk_internal_op_is_cache_fill(const ggml_tensor * node) {
    return ggml_vk_internal_op_is(node, "ggml_internal_cache_fill");
}

std::vector<const ggml_tensor *> ggml_vk_internal_op_writes(const ggml_tensor * node) {
    if (ggml_vk_internal_op_is(node, "ggml_internal_cache_assign")) {
        if (node->src[7] != nullptr) {
            return { node->src[1], node->src[2], node->src[3], node->src[4], node->src[7] }; // and carry
        }
        return { node->src[1], node->src[2], node->src[3], node->src[4] }; // map, lru, crf, last_use
    }
    if (ggml_vk_internal_op_is(node, "ggml_internal_gdp_step")) {
        return { node->src[7], node->src[8] }; // the states
    }
    if (ggml_vk_internal_op_is(node, "ggml_internal_gdp_pair")) {
        return { node->src[0], node->src[1], node->src[2], node->src[3], node->src[4] }; // the states and the pending tokens
    }
    if (ggml_vk_internal_op_is(node, "ggml_internal_gdp_scan")) {
        return { node->src[3], node->src[7] }; // the states
    }
    if (ggml_vk_internal_op_is(node, "ggml_internal_cache_book")) {
        return { node->src[2], node->src[3], node->src[4] }; // crf, last_use, clock
    }
    return {};
}

struct ggml_vk_internal_op {
    const char * id;
    bool (*supported)(const vk_device & device, const ggml_tensor * op);
    void (*forward)(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst);
};

static const ggml_vk_internal_op ggml_vk_internal_ops[] = {
    { "ggml_internal_cache_assign", ggml_vk_cache_assign_supported, ggml_vk_cache_assign },
    { "ggml_internal_cache_book",   ggml_vk_cache_book_supported,   ggml_vk_cache_book   },
    { "ggml_internal_cache_fill",   ggml_vk_cache_fill_supported,   ggml_vk_cache_fill   },
    { "ggml_internal_gdp_step",     ggml_vk_gdp_step_supported,     ggml_vk_gdp_step     },
    { "ggml_internal_gdp_pair",     ggml_vk_gdp_pair_supported,     ggml_vk_gdp_pair     },
    { "ggml_internal_gdp_prep",     ggml_vk_gdp_prep_supported,     ggml_vk_gdp_prep     },
    { "ggml_internal_gdp_scan",     ggml_vk_gdp_scan_supported,     ggml_vk_gdp_scan     },
    { "ggml_internal_cell_mask",    ggml_vk_cell_mask_supported,    ggml_vk_cell_mask    },
    { "ggml_internal_hc_read",      ggml_vk_hc_read_supported,      ggml_vk_hc_read      },
    { "ggml_internal_hc_write",     ggml_vk_hc_write_supported,     ggml_vk_hc_write     },
    { "ggml_internal_expert_mul",   ggml_vk_expert_mul_supported,   ggml_vk_expert_mul   },
    { "ggml_internal_stream_acquire", ggml_vk_stream_acquire_supported, ggml_vk_stream_acquire },
    { "ggml_internal_stream_release", ggml_vk_stream_release_supported, ggml_vk_stream_release },
    { "ggml_internal_host_call",    ggml_vk_host_call_supported,    ggml_vk_host_call    },
    { "ggml_internal_host_add",     ggml_vk_host_add_supported,     ggml_vk_host_add     },
};

static const ggml_vk_internal_op * ggml_vk_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_vk_internal_op & iop : ggml_vk_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_vk_internal_op_supported(const vk_device & device, const ggml_tensor * op) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(op);
    return iop != nullptr && iop->supported(device, op);
}

bool ggml_vk_op_internal(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, subctx, dst);
    return true;
}
