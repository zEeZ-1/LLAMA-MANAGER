#pragma once

#include "q_policy.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace dq {

struct block {
    shape key{};
    double prior=0;
    int64_t plan_start=0,plan_end=0,graph_start=0,edges_start=0,ready=0,submit=0;
    int64_t gpu_start=0,gpu_end=0;
    uint64_t remote=0;
};

struct stream {
    std::string path;
    std::streamoff offset=0;
    int64_t last_anchor=0,best_rtt=0;
    double host_offset=0,remote_offset=0;
    bool anchored=false;

    stream() {
        const char * value=std::getenv("DQ_EVENTS");
        if (!value) return;
        path=value;
        if (const char * v=std::getenv("DQ_CLOCK_OFFSET_US")) host_offset=std::strtod(v,nullptr);
        std::ifstream f(path,std::ios::ate);
        const auto end=static_cast<std::streamoff>(f.tellg());
        if (end>32768) offset=end-32768;
    }

    template<class Receiver>
    void poll(Receiver && receive) {
        if (path.empty()) return;
        std::ifstream f(path);
        f.seekg(offset);
        std::string line;
        while (std::getline(f,line) && !f.eof()) {
            offset+=line.size()+1;
            if (line.empty()) continue;
            std::istringstream s(line.substr(1));
            if (line[0]=='A') {
                int64_t a,b;
                double gpu;
                if (!(s>>a>>b>>gpu) || b<a) continue;
                if (!anchored || a-last_anchor>1000000 || b-a<best_rtt) {
                    anchored=true;
                    last_anchor=a;
                    best_rtt=b-a;
                    remote_offset=(a+b)/2.0-gpu;
                }
            } else if (anchored && (line[0]=='S' || line[0]=='G')) {
                uint64_t id;
                double a,b=0;
                if (line[0]=='S') {
                    if (!(s>>id>>a)) continue;
                } else {
                    int nodes;
                    if (!(s>>id>>nodes>>a>>b)) continue;
                }
                auto at=[&](double x){return int64_t(x+remote_offset+host_offset);};
                receive(id,at(a),line[0]=='G' ? at(b) : 0);
            }
        }
    }
};

// All calls from the unified driver hold the original wake mutex.
struct tracker {
    stream events;
    policy control;
    bool dynamic=false;
    unsigned total=0;
    uint64_t last_gpu_id=0;
    size_t mapped=0,finished=0;
    int64_t last_idle_vote=0;
    int64_t last_slot_open=0;
    std::vector<block> jobs;

    bool enabled() const { return !events.path.empty(); }

    void poll() {
        events.poll([&](uint64_t remote,int64_t begin,int64_t end){
            if (jobs.empty() || !jobs.front().submit || begin+2500<jobs.front().submit) return;
            if (remote<last_gpu_id) return;
            if (remote>last_gpu_id) {
                if (mapped>=jobs.size() || !jobs[mapped].submit || begin+2500<jobs[mapped].submit) return;
                last_gpu_id=remote;
                ++mapped;
                jobs[mapped-1].remote=remote;
                jobs[mapped-1].gpu_start=begin;
                fprintf(stderr,"dq-gpu-start k=%zu remote=%llu us=%lld\n",
                        mapped,(unsigned long long)remote,(long long)begin);
            }
            if (!mapped || !end || jobs[mapped-1].gpu_end) return;
            auto & j=jobs[mapped-1];
            if (end<j.gpu_start) return;
            j.gpu_end=end;
            if (mapped==finished+1) ++finished;
            control.measured(j.key,j.gpu_end-j.gpu_start,j.prior);
            fprintf(stderr,"dq-gpu-end k=%zu remote=%llu us=%lld service=%lld\n",
                    mapped,(unsigned long long)remote,(long long)end,(long long)(end-j.gpu_start));
        });
    }

    void prepare(shape key,double prior,int64_t a,int64_t b) {
        jobs.push_back({key,prior,a,b});
    }

    void complete_preparation(int64_t graph,int64_t edges) {
        if (!jobs.empty()) {
            jobs.back().graph_start=graph;
            jobs.back().edges_start=edges;
        }
    }

    void publish(size_t id,int64_t now) {
        if (id<=jobs.size()) jobs[id-1].ready=now;
    }

    void submit(size_t id,int64_t now,unsigned used,unsigned ready,unsigned p_owned,unsigned target) {
        if (id>jobs.size()) return;
        auto & j=jobs[id-1];
        j.submit=now;
        control.supply.add(now-j.plan_start);
        fprintf(stderr,"dq-release k=%zu us=%lld q=%u used=%u ready=%u owned=%u rows=%u kv=%u out=%u prior=%.3f plan_start=%lld plan=%lld arrange=%lld graph=%lld inputs=%lld ready_us=%lld supply=%lld\n",
                id,(long long)now,target,used,ready,p_owned,j.key.rows,j.key.kv_width,j.key.outputs,j.prior,
                (long long)j.plan_start,(long long)(j.plan_end-j.plan_start),
                (long long)(j.graph_start-j.plan_end),(long long)(j.edges_start-j.graph_start),
                (long long)(j.ready-j.edges_start),(long long)j.ready,(long long)(now-j.plan_start));
    }

    unsigned tick(const char * event,size_t sent,size_t submitted,size_t retired,
                  bool reserved,unsigned rows,unsigned target,unsigned slots,int64_t now) {
        poll();
        const auto ready=sent-submitted;
        const auto used=ready+unsigned(reserved);
        const auto owned=sent-retired+unsigned(reserved);
        size_t waiting=0,running=0;
        double remain=0,queued_us=0;
        for (size_t i=finished;i<submitted && i<jobs.size();++i) {
            const auto & b=jobs[i];
            if (b.gpu_end) continue;
            const auto estimate=control.predict(b.key,b.prior);
            if (b.gpu_start) {
                ++running;
                remain+=std::max(0.,estimate-std::max<int64_t>(0,now-b.gpu_start));
            } else {
                ++waiting;
                queued_us+=estimate;
            }
        }
        dq::status state;
        state.cap=std::min(slots,physical_q_max);
        state.inflight_us=remain+queued_us;
        state.slots_full=owned>=slots;
        state.ending=rows>=total;
        const bool idle=finished && submitted==finished;
        const auto idle_end=idle ? jobs[finished-1].gpu_end : 0;
        const bool just_opened=idle && last_slot_open>idle_end &&
                               !idle_with_available_slot(now,idle_end,last_slot_open);
        state.downstream=idle && (ready>0 || (state.slots_full && sent>retired) || just_opened);
        state.starvation=idle && !state.ending && !state.downstream && !ready &&
                         idle_end!=last_idle_vote && idle_with_available_slot(now,idle_end,last_slot_open);
        if (state.starvation) last_idle_vote=idle_end;
        const double fallback=jobs.empty() ? 0. : control.predict(jobs.back().key,jobs.back().prior);
        for (size_t i=0;i<state.extra_us.size();++i) {
            const auto idx=submitted+i;
            state.extra_us[i]=idx<sent && idx<jobs.size() ?
                control.predict(jobs[idx].key,jobs[idx].prior) : fallback;
        }
        control.target=target;
        auto result=control.update(state,dynamic);
        fprintf(stderr,"dq-decision event=%s us=%lld q_before=%u q=%u used=%zu free=%zu ready=%zu owned=%zu sent=%zu submit=%zu retired=%zu gpu_done=%zu running=%zu waiting=%zu remain=%.3f queued_us=%.3f b0=%.3f chunk=%.3f extra0=%.3f extra1=%.3f extra2=%.3f extra3=%.3f supply=%.3f samples=%u gpu_samples=%u desired=%u reason=%s starved=%d backpressure=%d full=%d slot_open_us=%lld\n",
                event,(long long)now,target,result.target,used,result.target>used ? result.target-used : 0,
                ready,owned,sent,submitted,retired,finished,running,waiting,remain,queued_us,state.inflight_us,
                fallback,state.extra_us[0],state.extra_us[1],state.extra_us[2],state.extra_us[3],
                control.supply.us,control.supply.count,control.gpu_samples,result.desired,result.reason,
                int(state.starvation),int(state.downstream),int(state.slots_full),(long long)last_slot_open);
        return result.target;
    }
};

} // namespace dq
