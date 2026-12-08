// Read-only adapter over snapshots and GPU events the executor already observes.
// The caller supplies one fixed-size ring and performs no RPCs here.
#include "hqpc-observation.h"

extern "C" __attribute__((visibility("default")))
size_t hqpc_observe(ggml_rolling_session * s, ggml_rolling_snapshot * snapshot,
                    hqpc_gpu_observation * gpu, size_t slots) {
    if (!s || !s->unified || !slots) return 0;
    std::lock_guard<std::mutex> lock(s->wake.mutex);
    *snapshot=s->unified->observed;
    for (size_t i=0;i<slots;++i) gpu[i]={};
    const auto & jobs=s->unified->depth.jobs;
    const auto submitted=std::min(jobs.size(),snapshot->started[0]);
    const auto first=submitted>slots ? submitted-slots : 0;
    for (size_t i=first;i<submitted;++i) {
        const auto & j=jobs[i];
        gpu[i%slots]={i+1,j.gpu_start,j.gpu_end};
    }
    return s->water;
}
