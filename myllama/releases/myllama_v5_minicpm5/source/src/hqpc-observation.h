#pragma once

#include <cstddef>
#include <cstdint>

struct hqpc_gpu_observation {
    size_t block = 0;
    int64_t start = 0;
    int64_t end = 0;
};

struct ggml_rolling_session;
struct ggml_rolling_snapshot;
extern "C" size_t hqpc_observe(ggml_rolling_session *, ggml_rolling_snapshot *,
                               hqpc_gpu_observation *, size_t slots);
