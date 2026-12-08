#include "q_tracker.hpp"
enum class phase4_reclaim_mode { stock, full1, full2, early };

static phase4_reclaim_mode phase4_reclaim() {
    const char * mode = std::getenv("PHASE4_RECLAIM");
    if (!mode || strcmp(mode, "stock")==0) {return phase4_reclaim_mode::stock;}
    if (strcmp(mode, "full1")==0) {return phase4_reclaim_mode::full1;}
    if (strcmp(mode, "full2")==0) {return phase4_reclaim_mode::full2;}
    if (strcmp(mode, "early")==0) {return phase4_reclaim_mode::early;}
    GGML_ABORT("Unknown phase 4 reclaim policy");
}

// One producer owns graph preparation. One dispatcher owns the rank queues.
struct ggml_unified_driver {
    using block = ggml_rolling_session::block;
    ggml_rolling_session & core;
    const size_t cap;
    const bool window;
    const phase4_reclaim_mode reclaim_mode = phase4_reclaim();
    const bool audit = std::getenv("PHASE4_RECLAIM_TRACE") != nullptr;
    std::vector<std::unique_ptr<block>> inbox;
    size_t sent=0, released_to_dispatch=0, target=0, reclaim_target=0;
    uint32_t rows_sent=0;
    bool reserved=false, stopping=false;
    ggml_status result=GGML_STATUS_SUCCESS;
    ggml_rolling_snapshot observed{};
    std::deque<size_t> fences;
    size_t last_fence=0;
    std::thread worker;
    std::array<int64_t,8> sample_start{};
    std::array<int64_t,30> samples{};
    size_t n_samples=0;
    int64_t previous_ready=0;
    dq::tracker depth;

    void update_depth_locked(const char * event,int64_t now) {
        if (window || !depth.enabled()) return;
        core.water=depth.tick(event,sent,observed.started[0],observed.completed[2],
                             reserved,rows_sent,core.water,inbox.size(),now);
    }

    size_t feedback(size_t first,int64_t * dest,size_t cap) {
        std::lock_guard<std::mutex> lock(core.wake.mutex);
        if (first>=n_samples) return 0;
        size_t take=std::min(cap,n_samples-first);
        std::copy_n(samples.begin()+first,take,dest);
        return take;
    }

    ggml_unified_driver(ggml_rolling_session & s,size_t c,bool w)
        : core(s),cap(c),window(w),inbox(s.slots.size()) {}

    void wake_locked() {
        ++core.wake.generation;
        core.wake.changed.notify_all();
    }

    ggml_status reserve(ggml_rolling_snapshot * snap) {
        std::unique_lock<std::mutex> lock(core.wake.mutex);
        if (reserved || stopping) {return GGML_STATUS_FAILED;}
        const auto enter = ggml_time_us();
        const auto owned = sent-observed.completed[2];
        if (owned == inbox.size()) {
            // Amortize an unavoidable read. A partial preparation window must
            // never depend on retirement of a block it has not released yet.
            const size_t count = reclaim_mode == phase4_reclaim_mode::full1 ||
                                  reclaim_mode == phase4_reclaim_mode::early ? 1 : 2;
            reclaim_target=std::max(reclaim_target, std::min(released_to_dispatch,observed.completed[2]+count));
            wake_locked();
        }
        auto admissible=[&] {
            return result!=GGML_STATUS_SUCCESS || (sent-observed.completed[2]<inbox.size() &&
                                                   sent-observed.started[0]<core.water);
        };
        core.wake.changed.wait(lock,admissible);
        if (result==GGML_STATUS_SUCCESS) {
            update_depth_locked("reserve",ggml_time_us());
            core.wake.changed.wait(lock,admissible);
        }
        if (audit) {
            GGML_LOG_INFO("phase4 reserve: sent=%zu owned=%zu ready=%zu started2=%zu need=%zu a=%" PRId64 " b=%" PRId64 "\n",
                sent,owned,sent-observed.started[0],observed.started[2],reclaim_target,enter,ggml_time_us());
        }
        *snap=observed;

        reserved=result==GGML_STATUS_SUCCESS;
        if (depth.enabled() && reserved) {
            GGML_LOG_INFO("dq-acquire k=%zu us=%" PRId64 " q=%zu used=%zu ready=%zu owned=%zu wait=%" PRId64 "\n",
                          sent+1,ggml_time_us(),core.water,sent-observed.started[0]+1,
                          sent-observed.started[0],sent-observed.completed[2]+1,ggml_time_us()-enter);
        }
        return result;
    }

    ggml_status publish(ggml_backend_sched_t plan,ggml_tensor * ids,uint32_t end,uint32_t rows,
                        ggml_tensor * logits,float * output) {
        if (!reserved || !rows || rows>cap || uint64_t(rows_sent)+rows!=end) {return GGML_STATUS_FAILED;}
        const size_t i=sent%inbox.size();
        auto b=std::make_unique<block>();
        if (!core.setup(*b,plan,ids,rows,core.retired_staging[i].data())) {return GGML_STATUS_FAILED;}
        if (output && (!logits || ggml_backend_sched_get_tensor_backend(plan,logits)!=core.device[2])) {return GGML_STATUS_FAILED;}
        b->end=end;b->logits=logits;b->output=output;
        std::lock_guard<std::mutex> lock(core.wake.mutex);
        if (result!=GGML_STATUS_SUCCESS) {return result;}
        inbox[i]=std::move(b);rows_sent=end;++sent;reserved=false;
        if (depth.enabled()) depth.publish(sent,ggml_time_us());
        if (!window || sent%inbox.size()==0) {released_to_dispatch=sent;}
        if (core.trace) {
            GGML_LOG_INFO("unified ready: id=%zu rows=%u ready=%zu owned=%zu us=%" PRId64 "\n",
                sent,rows,sent-observed.started[0],sent-observed.completed[2],ggml_time_us());
        }
        wake_locked();
        return GGML_STATUS_SUCCESS;
    }

    void update() {
        std::lock_guard<std::mutex> lock(core.wake.mutex);

        if (depth.dynamic && sent-observed.completed[2]+reserved>=inbox.size() &&
                            sent-core.snapshot.completed[2]+reserved<inbox.size()) {
            depth.last_slot_open=ggml_time_us();
        }
        observed=core.snapshot;
        wake_locked();
    }

    void mark(size_t id) {
        if (audit) {
            GGML_LOG_INFO("phase4 ack: through=%zu submitted2=%" PRIu64 " us=%" PRId64 "\n",
                id, uint64_t(core.snapshot.started[2]), ggml_time_us());
        }
        auto & b=core.at(id);
        ggml_backend_tensor_get_async(core.device[2],b.marker,&b.ack,0,1);
        ggml_pipeline_mark_read(core.device[2],b.edge[2],core.wake);
        last_fence=id;
        fences.push_back(id);
        if (core.trace) {GGML_LOG_INFO("unified fence: through=%zu us=%" PRId64 "\n",id,ggml_time_us());}
    }

    bool visible(ggml_pipeline_boundary & edge) {
        if (!edge.completed.valid()) {return true;} // synchronous fallback
        {
            std::lock_guard<std::mutex> lock(core.wake.mutex);
            if (!edge.ready) {return false;}
        }
        edge.completed.get();
        return true;
    }

    void fence_on_failure() {
        // An RPC dispatcher barrier alone does not prove remote GPU completion.
        for (auto & slot:core.slots) {
            if (!slot) {continue;}
            uint8_t byte;
            for (int j=0;j<3;++j) {
                auto * t=j==2 ? slot->marker : slot->edge[j].copies.front().src;
                ggml_backend_tensor_get(t,&byte,0,1);
            }
            break;
        }
    }

    void dispatch() {
        auto & s=core;
        for (;;) {
            size_t generation,flush,need;
            {
                std::lock_guard<std::mutex> lock(s.wake.mutex);
                generation=s.wake.generation;
                while (s.admitted<released_to_dispatch) {
                    const size_t i=s.admitted%inbox.size();
                    auto & b=inbox[i];
                    if (s.queue.try_admit(s.admitted+1,b->rows)!=ggml_pipeline_queue::admission::accepted) {
                        throw std::logic_error("unified admission accounting");
                    }
                    s.slots[i]=std::move(b);++s.admitted;
                }
                flush=target;
                need=reclaim_target;
                if (reclaim_mode == phase4_reclaim_mode::early && !window && !flush &&
                    sent-observed.completed[2]+1 >= inbox.size() &&
                    sent-observed.started[0] < core.water &&
                    s.snapshot.started[2] > last_fence) {
                    need = std::max(need, std::max(last_fence, observed.completed[2])+1);
                }
                if (stopping && observed.completed[2]==sent) {return;}
            }
            bool progress=false;
            for (int j=0;j<2;++j) {
                while (s.snapshot.completed[j]<s.snapshot.started[j]) {
                    const size_t id=s.snapshot.completed[j]+1;
                    if (!visible(s.at(id).edge[j])) {break;}
                    if (j==0 && id<=samples.size()) {
                        auto ready=s.at(id).edge[0].ready_us;
                        auto end=ready ? ready : ggml_time_us();
                        auto begin=std::max(previous_ready,sample_start[(id-1)%inbox.size()]);
                        {
                            std::lock_guard<std::mutex> lock(core.wake.mutex);
                            samples[id-1]=std::max<int64_t>(1,end-begin);
                            n_samples=id;
                        }
                        previous_ready=end;
                    }
                    s.finish(id,j);progress=true;
                }
            }
            while (!fences.empty() && visible(s.at(fences.front()).edge[2])) {
                const auto last=fences.front();fences.pop_front();
                while (s.snapshot.completed[2]<last) {s.finish(s.snapshot.completed[2]+1,2);}
                if (s.trace) {GGML_LOG_INFO("unified retired: through=%zu us=%" PRId64 "\n",last,ggml_time_us());}
                update();progress=true;
            }
            for (int j=2;j>=0;--j) {
                ggml_pipeline_queue::task task;
                if (!s.queue.submit(j,task)) {continue;}
                auto & b=s.at(task.block);
                if (j==0) {
                    std::lock_guard<std::mutex> lock(s.wake.mutex);
                    sample_start[(task.block-1)%inbox.size()]=ggml_time_us();
                    observed.started[0]=task.block;

                    observed.started_us[0]=ggml_time_us();
                    if (depth.enabled()) {
                        depth.submit(task.block,observed.started_us[0],sent-observed.started[0]+reserved,
                                     sent-observed.started[0],sent-observed.completed[2]+reserved,core.water);
                        update_depth_locked("release",observed.started_us[0]);
                    }
                    wake_locked();
                }
                s.submit_graph(task);
                if (s.status!=GGML_STATUS_SUCCESS) {return;}
                if (j<2) {
                    if (j==0 && task.block<=samples.size()) b.edge[j].time_read=true;
                    ggml_pipeline_stage_read(s.device[j],b.edge[j],s.wake);
                } else {
                    if (b.output) {ggml_backend_tensor_get_async(s.device[2],b.logits,b.output,0,ggml_nbytes(b.logits));}
                    if (b.output || task.block==flush || (last_fence<need && task.block>=need)) {
                        if (b.output || task.block==flush || reclaim_mode==phase4_reclaim_mode::stock) {mark(task.block);}
                        else {mark(need);}
                    }
                }
                if (s.trace) {GGML_LOG_INFO("unified submit: id=%zu rank=%d us=%" PRId64 "\n",
                                             size_t(task.block),j,s.snapshot.started_us[j]);}
                progress=true;
            }
            const auto submitted=s.snapshot.started[2];
            if (submitted>last_fence && ((flush && submitted==flush) || (last_fence<need && submitted>=need))) {
                mark(submitted==flush || reclaim_mode==phase4_reclaim_mode::stock ? submitted : need);
                progress=true;
            }
            if (progress) {update();continue;}
            std::unique_lock<std::mutex> lock(s.wake.mutex);
            s.wake.changed.wait(lock,[&]{return s.wake.generation!=generation;});
        }
    }

    void start() {
        worker=std::thread([this] {
            try {dispatch();}
            catch (const std::bad_alloc &) {core.status=GGML_STATUS_ALLOC_FAILED;}
            catch (const std::exception & e) {
                GGML_LOG_ERROR("unified dispatch failed: %s\n",e.what());core.status=GGML_STATUS_FAILED;
            }
            if (core.status!=GGML_STATUS_SUCCESS) {fence_on_failure();}
            std::lock_guard<std::mutex> lock(core.wake.mutex);
            result=core.status;wake_locked();
        });
    }

    ggml_status drain() {
        std::unique_lock<std::mutex> lock(core.wake.mutex);
        target=released_to_dispatch=sent;
        wake_locked();
        core.wake.changed.wait(lock,[&]{return observed.completed[2]==sent || result!=GGML_STATUS_SUCCESS;});
        return result;
    }

    ~ggml_unified_driver() {
        if (!worker.joinable()) {return;}
        {
            std::lock_guard<std::mutex> lock(core.wake.mutex);
            stopping=true;target=released_to_dispatch=sent;wake_locked();
        }
        worker.join();
    }
};

ggml_rolling_session * ggml_unified_new(size_t slots,size_t ready,size_t cap,bool window) try {
    if (slots<2 || slots>8 || !ready || ready>slots || !cap || cap>SIZE_MAX/slots) {return nullptr;}
    auto s=std::make_unique<ggml_rolling_session>(slots,window ? slots : ready,slots*cap);
    s->retired_staging.resize(slots);
    s->unified=std::make_shared<ggml_unified_driver>(*s,cap,window);
    s->unified->start();
    return s.release();
} catch (const std::exception &) {return nullptr;}

extern "C" __attribute__((visibility("default")))
size_t phase5_feedback_read(ggml_rolling_session * s, size_t first, int64_t * out, size_t cap) {
    return s && s->unified ? s->unified->feedback(first,out,cap) : 0;
}


extern "C" __attribute__((visibility("default")))
void dq_initialize(ggml_rolling_session * s,unsigned total) {
    if (!s || !s->unified) return;
    std::lock_guard<std::mutex> lock(s->wake.mutex);
    auto & d=s->unified->depth;
    d.total=total;
    const char * mode=std::getenv("DQ_MODE");
    d.dynamic=d.enabled() && mode && std::strcmp(mode,"dynamic")==0;
}

extern "C" __attribute__((visibility("default")))
unsigned dq_target(ggml_rolling_session * s,unsigned fallback) {
    if (!s || !s->unified || !s->unified->depth.enabled()) return fallback;
    std::lock_guard<std::mutex> lock(s->wake.mutex);
    return s->water;
}

extern "C" __attribute__((visibility("default")))
void dq_planned(ggml_rolling_session * s,unsigned c,unsigned kv,unsigned out,double prior,int64_t a,int64_t b) {
    if (!s || !s->unified || !s->unified->depth.enabled()) return;
    std::lock_guard<std::mutex> lock(s->wake.mutex);
    s->unified->depth.prepare({c,kv,out},prior,a,b);
}

extern "C" __attribute__((visibility("default")))
void dq_prepared(ggml_rolling_session * s,int64_t graph,int64_t edges) {
    if (!s || !s->unified || !s->unified->depth.enabled()) return;
    std::lock_guard<std::mutex> lock(s->wake.mutex);
    s->unified->depth.complete_preparation(graph,edges);
}
