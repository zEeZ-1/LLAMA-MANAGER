#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <tuple>

namespace dq {

constexpr double alpha = 0.2;
constexpr double margin = 1.2;
constexpr unsigned down_votes = 3;
constexpr unsigned minimum_samples = 2;
constexpr unsigned minimum_q = 1;
constexpr unsigned physical_q_max = 4;
constexpr int64_t idle_margin_us = 2500;

inline bool idle_with_available_slot(int64_t now,int64_t gpu_end,int64_t slot_open) {
    return now-std::max(gpu_end,slot_open)>=idle_margin_us;
}

struct shape {
    unsigned rows, kv_width, outputs;

    bool operator<(const shape & rhs) const {
        return std::tie(rows,kv_width,outputs)<std::tie(rhs.rows,rhs.kv_width,rhs.outputs);
    }
};

struct sample {
    double us=0;
    unsigned count=0;

    void add(double value) {
        if (value<=0) return;
        us=count ? alpha*value+(1-alpha)*us : value;
        ++count;
    }
};

struct status {
    double inflight_us=0;
    std::array<double,physical_q_max> extra_us{};
    unsigned cap=physical_q_max;
    bool slots_full=false, downstream=false, starvation=false, ending=false;
};

struct decision {
    unsigned desired, target;
    const char * reason;
};

struct policy {
    sample supply;
    std::map<shape,sample> gpu;
    unsigned gpu_samples=0;
    unsigned target=2, down=0;

    void measured(shape key,double us,double prior) {
        if (us<=0) return;
        auto & s=gpu[key];
        if (!s.count && prior>0) {
            s.us=prior;
            s.count=1;
        }
        s.add(us);
        ++gpu_samples;
    }

    double predict(shape key,double fallback) const {
        auto iter=gpu.find(key);
        return iter==gpu.end() ? fallback : iter->second.us;
    }

    decision update(const status & s,bool enabled) {
        const auto limit=std::clamp(s.cap,minimum_q,physical_q_max);
        unsigned desired=std::min(2u,limit);
        const bool calibrated=supply.count>=minimum_samples && gpu_samples>0;
        if (calibrated) {
            double coverage=s.inflight_us;
            desired=limit;
            for (unsigned i=0;i<limit;++i) {
                coverage+=s.extra_us[i];
                if (coverage>=margin*supply.us) {
                    desired=i+1;
                    break;
                }
            }
        }
        if (!enabled) return {desired,target,"fixed"};
        if (s.ending || s.slots_full || s.downstream || !calibrated) {
            return {desired,target,s.ending ? "drain" : s.slots_full ? "slots" :
                    s.downstream ? "backpressure" : "warmup"};
        }
        if (s.starvation && target<limit) {
            ++target;
            down=0;
            return {desired,target,"starvation"};
        }
        if (desired>target && target<limit) {
            ++target;
            down=0;
            return {desired,target,"coverage-up"};
        }
        if (desired<target) {
            if (++down>=down_votes) {
                --target;
                down=0;
                return {desired,target,"coverage-down"};
            }
            return {desired,target,"down-vote"};
        }
        down=0;
        return {desired,target,"hold"};
    }
};

} // namespace dq
