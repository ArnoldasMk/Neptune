#pragma once

#include "ggml.h"

// a copy from pinned host memory to a device tensor on a second queue of the device, see ggml_backend_vk_host_copies_start
struct ggml_internal_host_copy {
    const void         * src;
    struct ggml_tensor * dst;
    size_t               offset; // in dst
    size_t               size;
};
