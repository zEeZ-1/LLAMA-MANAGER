#pragma once

#include "ggml-pipeline-scratch.h"
#include "llama-wave-plan.h"
#include "hqpc-observation.h"
#include "terminal_value.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>

struct llama_rolling_plan {
    using clocks = std::array<double,3>;
    struct block { uint32_t prefix, size; };
    struct resources {
        clocks free{};
        std::array<double,8> rank0_start{}, release{};
        size_t blocks=0;
        size_t retired=0;
        std::array<bool,8> emits{};
        double host=0;
        std::array<double,8> prepare{}, ready{}, dispatch{}, submit{};
        std::array<double,8> credit_release{};
        unsigned credit_head=0, credit_count=0;
        double dispatcher_free=0;
        bool reserved=false;
        std::array<unsigned,3> unknown_start{};
    };
    struct path { uint32_t pos, first; resources calendar; double finish; bool mixed=false; };
    struct features { double experts=0, tiles=0; };

    std::array<llama_wave_model::stage,3> rank{};
    std::array<std::array<double,4>,3> b2_cost{};
    std::vector<int> b2_output_prefix;
    uint32_t b2_cap=1024;
    bool b2_enabled=false;
    std::array<double,256> prior{}, posterior{};
    std::map<uint32_t,features> prior_cache, observed_cache;
    std::vector<block> committed;
    // Optional contiguous sequence runs in a mixed batch. Row indices remain in input order.
    std::vector<uint32_t> stop_at, position;
    std::vector<int32_t> sequence;
    int32_t sample_sequence=-1;
    uint32_t physical_slots=0;
    uint32_t total=0, cap=0, width=0, horizon=4, water=2, tile=0, sample_end=0;
    double beta=0, gamma=0;
    std::array<double,8> setup_history{};
    size_t setups=0;
    double setup_ms=0;
    bool sample=false, control=false;
    bool layout_water=false, preview_mixed=false, queued_dispatch=false;
    uint32_t blind_choice=0;
    bool dispatch_calendar=false, observed_calendar=false;
    bool grouped_release=false;
    std::array<hqpc_gpu_observation,8> observed_gpu{};
    struct host_timing {
        // Milliseconds, frozen from the HQPC P-scan host traces.
        clocks split{4.2245,14.5425,5.9005};
        double turn=0.071, ack=1.447605;
    } host_cost;
    p7::config value_cfg;
    p7::feedback value_feedback;
    std::vector<clocks> remaining_work;
    clocks tail_cost{};
    double prior_rate=1.;
    size_t visited=0, flat_scores=0, scored=0;
    bool retrained=false;
    unsigned prefix_features=0, prefix_scope=0;
    std::array<std::array<double,16>,3> prefix_weights{};
    std::array<double,2> prefix_egress{};

    bool load_prefix_model(const char * file, uint32_t ctx) {
        std::ifstream in(std::string(file)+".m1long");
        if (!in.is_open()) return true;
        std::string tag;
        if (!(in>>tag>>prefix_features>>prefix_scope>>prefix_egress[0]>>prefix_egress[1]) ||
            tag!="m1-prefix-v1" || (prefix_features!=4 && prefix_features!=9 && prefix_features!=16) ||
            prefix_scope<ctx || !std::isfinite(prefix_egress[0]) || !std::isfinite(prefix_egress[1])) return false;
        for (auto & rank_weights:prefix_weights) {
            for (unsigned i=0; i<prefix_features; ++i) {
                if (!(in>>rank_weights[i]) || !std::isfinite(rank_weights[i])) return false;
            }
        }
        return (in>>std::ws).eof();
    }

    double observed_rank0_tail(uint32_t c) const {
        if (!prefix_features) return rank0_tail;
        return std::max(0.,prefix_egress[0]+prefix_egress[1]*(c/1024.));
    }

    double prefix_service(size_t rank_id,uint32_t c,uint32_t width,unsigned outputs) const {
        const double c1=c/1024.0;
        const auto & w=prefix_weights[rank_id];
        double value=w[0]+w[1]*c1+w[2]*c1*(width/4096.0)+w[3]*outputs;
        if (prefix_features>4) {
            constexpr std::array<uint32_t,5> k_knots{8192,16384,32768,65536,98304};
            for (size_t i=0; i<k_knots.size(); ++i) {
                if (width>k_knots[i]) value+=w[4+i]*c1*((width-k_knots[i])/4096.0);
            }
        }
        if (prefix_features>9) {
            constexpr std::array<uint32_t,6> c_knots{32,64,128,256,512,768};
            for (size_t i=0; i<c_knots.size(); ++i) {
                if (c>c_knots[i]) value+=w[9+i]*((c-c_knots[i])/1024.0);
            }
            if (c==1) value+=w[15];
        }
        if (rank_id==0) value+=observed_rank0_tail(c);
        return std::max(.01,value);
    }
    double setup_initial=0., setup_bias=0., rank0_tail=0.;
    std::array<double,2> boundary_ms{};

    bool load_timing(std::istream & in) {
        if ((in>>std::ws).eof()) return true;
        std::string format;
        if (!(in>>format) || format!="observed-fit-v1") return false;
        if (!(in>>setup_initial>>setup_bias>>host_cost.turn
              >>host_cost.split[0]>>host_cost.split[1]>>host_cost.split[2]
              >>boundary_ms[0]>>boundary_ms[1]>>host_cost.ack>>rank0_tail)) return false;
        const std::array<double,9> nonnegative{setup_initial,host_cost.turn,host_cost.split[0],
            host_cost.split[1],host_cost.split[2],boundary_ms[0],boundary_ms[1],host_cost.ack,rank0_tail};
        if (!std::isfinite(setup_bias) || std::any_of(nonnegative.begin(),nonnegative.end(),
                [](double x){return !std::isfinite(x) || x<0.;}) || !(in>>std::ws).eof()) return false;
        retrained=true;
        return true;
    }

    double prepare_duration() const {
        if (!retrained) return setup_ms;
        return setups ? std::max(0.,setup_ms+setup_bias) : setup_initial;
    }


    bool load(const char * file,uint32_t n,uint32_t reserve,uint32_t slots,uint32_t ctx,uint32_t batch,uint32_t owned_limit=0) {
        if (!file || slots<3 || slots>8 || horizon<1 || horizon>16 || water==0 ||
            (owned_limit ? (owned_limit<2 || owned_limit>slots || water>owned_limit) : water>=slots-1)) {return false;}
        std::ifstream in(file);
        std::string header;
        unsigned r,w,k,b;
        if (!(in>>header>>r>>w>>k>>b) || header!="rolling-v1" || r!=reserve || w!=slots || k!=ctx || b!=batch) {return false;}
        for (auto & s:rank) {
            if (!(in>>s.fixed>>s.per_k>>s.attention) || !(s.fixed>=0 && s.per_k>0 && s.attention>=0) ||
                !std::isfinite(s.fixed+s.per_k+s.attention)) {return false;}
        }
        if (!(in>>tile>>beta>>gamma) || tile<1 || tile>128 || !(beta>=0 && gamma>=0) || !std::isfinite(beta+gamma)) {return false;}
        double sum=0;
        for (auto & v:prior) {
            if (!(in>>v) || !(v>=0 && v<=1)) {return false;}
            sum+=v;
        }
        if (std::abs(sum-8)>0.001 || !(in>>std::ws).eof()) {return false;}
        if (const char * b2_path=std::getenv("MYLLAMA_B2_COST")) {
            std::ifstream calibrated(b2_path);
            for (auto & coefficients:b2_cost) for (auto & x:coefficients) {
                if (!(calibrated>>x) || !std::isfinite(x)) return false;
            }
            if (observed_calendar && !load_timing(calibrated)) return false;
            if (observed_calendar && !value_cfg.read(std::string(b2_path)+".p7")) return false;
            if (!load_prefix_model(b2_path,ctx)) return false;
            b2_enabled=true;
        }
        b2_cap=reserve;
        if (const char * limit=std::getenv("MYLLAMA_B2_MAXC")) {
            auto width=std::strtoul(limit,nullptr,10);
            if (width<128 || width>reserve) return false;
            b2_cap=width;
        }
        total=n; cap=reserve; width=slots; physical_slots=owned_limit ? owned_limit : slots-1; posterior=prior;
        return true;
    }

    void observe(const ggml_rolling_snapshot & s,uint32_t p) {
        if (!s.sample_rows || s.sample_end<=sample_end || s.sample_end>p || s.sample_rows>128) {return;}
        if (std::accumulate(s.histogram,s.histogram+256,0u)!=8*s.sample_rows ||
            *std::max_element(s.histogram,s.histogram+256)>s.sample_rows) {return;}
        for (size_t i=0;i<256;++i) {posterior[i]=(s.histogram[i]+128*prior[i])/(128+s.sample_rows);}
        sample_end=s.sample_end;
        sample_sequence=sequence.empty() ? 0 : sequence.at(sample_end-1);
        observed_cache.clear();
    }

    features estimate(uint32_t c,const std::array<double,256> & prob) const {
        features result;
        for (double p:prob) {
            if (p<=0) {continue;}
            if (p>=1) {++result.experts;result.tiles+=(c+tile-1)/tile;continue;}
            result.experts-=std::expm1(c*std::log1p(-p));
            if (gamma==0) {continue;}
            // Normalize a binomial around its mode, avoiding underflow at either endpoint.
            const unsigned mode=std::min(c,static_cast<unsigned>((c+1)*p));
            double mass=1, moment=(mode+tile-1)/tile, term=1;
            for (unsigned k=mode;k>0;--k) {
                term*=k*(1-p)/((c-k+1)*p);
                mass+=term; moment+=term*((k-1+tile-1)/tile);
                if (term<1e-12) {break;}
            }
            term=1;
            for (unsigned k=mode;k<c;++k) {
                term*=(c-k)*p/((k+1)*(1-p));
                mass+=term; moment+=term*((k+1+tile-1)/tile);
                if (term<1e-12) {break;}
            }
            result.tiles+=moment/mass;
        }
        return result;
    }

    double duration(size_t j,uint32_t p,uint32_t c,bool informed) {
        const auto prefix=position.empty()?p:position.at(p);
        double base=rank[j].time(c,prefix);
        if (b2_enabled) {
            const auto width=((prefix+c+255)/256)*256;
            const auto extra=b2_output_prefix.empty()?0:b2_output_prefix[p+c]-b2_output_prefix[p];
            const auto & a=b2_cost[j];
            base=prefix_features ? prefix_service(j,c,width,extra) :
                std::max(0.01,a[0]+a[1]*(c/1024.0)+a[2]*(c*double(width)/(4096.0*1024))+a[3]*extra);
        }
        if (!informed || j!=1 || !sample_end || c<256 || c>1024 ||
            (!sequence.empty() && sequence.at(p)!=sample_sequence)) {return base;}
        if (!prior_cache.count(c)) {prior_cache[c]=estimate(c,prior);}
        if (!observed_cache.count(c)) {observed_cache[c]=estimate(c,posterior);}
        const auto a=observed_cache[c], b=prior_cache[c];
        const double confidence=std::exp(-double(p>sample_end?p-sample_end:0)/2048);
        return std::max(0.01,base+confidence*(beta*(a.experts-b.experts)+gamma*(a.tiles-b.tiles)));
    }

    void prepared(double ms) {
        setup_history[setups++%setup_history.size()]=ms;
        auto sorted=setup_history;
        const size_t count=std::min(setups,sorted.size());
        std::sort(sorted.begin(),sorted.begin()+count);
        setup_ms=sorted[(count-1)/2];
    }
    void append_legacy(resources & r,uint32_t p,uint32_t c,bool informed) {
        const size_t capacity=physical_slots;
        const size_t slot=r.blocks%capacity;
        const double watermark=r.blocks>=water ? r.rank0_start[(r.blocks-water)%capacity] : 0;
        r.host=std::max({r.host,r.release[slot],watermark})+setup_ms;
        r.rank0_start[slot]=std::max(r.free[0],r.host);
        r.free[0]=r.rank0_start[slot]+duration(0,p,c,informed);
        r.free[1]=std::max(r.free[0],r.free[1])+duration(1,p,c,informed);
        r.free[2]=std::max(r.free[1],r.free[2])+duration(2,p,c,informed);
        r.release[slot]=r.free[2];
        ++r.blocks;
    }

    double queue_room(const resources & r) const {
        if (r.credit_count<water) return 0.;
        return r.credit_release[(r.credit_head+r.credit_count-water)%physical_slots];
    }

    void release_credits(resources & r,double at) const {
        while (r.credit_count && r.credit_release[r.credit_head]<=at) {
            r.credit_head=(r.credit_head+1)%physical_slots;
            --r.credit_count;
        }
    }

    void book_dispatch(resources & r,size_t slot,double ready) const {
        r.ready[slot]=ready;
        // A small shared-turn budget approximates boundary processing and other ranks.
        r.dispatch[slot]=std::max(ready,r.dispatcher_free)+host_cost.turn;
        r.submit[slot]=r.dispatch[slot]+host_cost.split[0];
        r.dispatcher_free=r.submit[slot];
        release_credits(r,ready);
        r.credit_release[(r.credit_head+r.credit_count)%physical_slots]=r.dispatch[slot];
        ++r.credit_count;
    }

    bool emits_output(uint32_t p, uint32_t c) const {
        return !b2_output_prefix.empty() && b2_output_prefix[p+c] != b2_output_prefix[p];
    }

    // A stock reservation at capacity requests a fence through the second
    // oldest outstanding block. An earlier output fence can wake it first.
    // retired counts blocks, whereas the live ring uses zero-based offsets.
    double slot_room(resources & r, double at) const {
        if (!grouped_release) return r.release[r.blocks % physical_slots];
        for (size_t i=r.retired; i<r.blocks; ++i) {
            const size_t slot=i%physical_slots;
            if (r.emits[slot] && r.release[slot]<=at) r.retired=i+1;
        }
        if (r.blocks-r.retired<physical_slots) return 0.;
        const size_t oldest=r.retired%physical_slots;
        r.retired+=r.emits[oldest] ? 1 : 2;
        return r.release[(r.retired-1)%physical_slots];
    }

    void append(resources & r,uint32_t p,uint32_t c,bool informed,const clocks * cached=nullptr) {
        if (!dispatch_calendar) {
            append_legacy(r,p,c,informed);
            return;
        }
        const size_t slot=r.blocks%physical_slots;
        // The real producer owns the first credit and slot before calling the planner.
        if (r.reserved) {
            r.prepare[slot]=r.host;
        } else {
            const double credit=std::max(r.host,queue_room(r));
            r.prepare[slot]=std::max(credit,slot_room(r,credit));
        }
        r.reserved=false;
        release_credits(r,r.prepare[slot]);
        r.host=r.prepare[slot]+prepare_duration();
        book_dispatch(r,slot,r.host);
        r.rank0_start[slot]=std::max(r.free[0],r.submit[slot]);
        auto service=[&](size_t j) {return cached ? (*cached)[j] : duration(j,p,c,informed);};
        r.free[0]=r.rank0_start[slot]+service(0);
        r.free[1]=std::max(r.free[0]+boundary_ms[0],r.free[1])+service(1);
        r.free[2]=std::max(r.free[1]+boundary_ms[1],r.free[2])+service(2);
        r.release[slot]=r.free[2]+host_cost.ack;
        r.emits[slot]=emits_output(p,c);
        ++r.blocks;
    }

    resources backlog(const ggml_rolling_snapshot & state,int64_t now) {
        resources r;
        r.retired=std::min<size_t>(state.completed[2],committed.size());
        if (dispatch_calendar) {
            r.reserved=true;
            for (size_t j=0;j<3;++j) {
                if (state.started[j]>state.completed[j] && state.started_us[j]>0) {
                    r.dispatcher_free=std::max(r.dispatcher_free,
                        host_cost.split[j]-std::max<int64_t>(0,now-state.started_us[j])/1000.);
                }
            }
        }
        // Skip finished ranks of earlier blocks. Estimate the remainder of the
        // most recently submitted stage with the controller's monotonic clock.
        for (size_t i=0;i<committed.size();++i) {
            const auto b=committed[i];
            double upstream=0;
            size_t slot=i%physical_slots;
            r.rank0_start[slot]=0;
            for (size_t j=0;j<3;++j) {
                if (i+1<=state.completed[j] || (!queued_dispatch && i+1<state.started[j])) {continue;}
                double work=duration(j,b.prefix,b.size,false);
                if (observed_calendar) {
                    if (i+1<=state.started[j]) {
                        const auto & gpu=observed_gpu[slot];
                        const bool identified=j==0 && gpu.block==i+1;
                        if (identified && gpu.end>0 && gpu.end<=now) {
                            if (!retrained) continue;
                            work=std::max(0.,observed_rank0_tail(b.size)-(now-gpu.end)/1000.);
                        } else if (identified && gpu.start>0 && gpu.start<=now) {
                            work=std::max(0.,work-(now-gpu.start)/1000.);
                        } else {
                            // No observable GPU start yet. The task could still be queued.
                            ++r.unknown_start[j];
                        }
                    }
                } else if (i+1==state.started[j] && (!queued_dispatch || state.started[j]==state.completed[j]+1)) {
                    work=std::max(0.,work-(now-state.started_us[j])/1000.);
                }
                if (!j && i+1>state.started[j]) {
                    if (dispatch_calendar) {
                        book_dispatch(r,slot,0.);
                        upstream=r.submit[slot];
                    }
                    r.rank0_start[slot]=std::max(upstream,r.free[j]);
                }
                r.free[j]=std::max(upstream,r.free[j])+work;
                upstream=r.free[j]+(j<2 ? boundary_ms[j] : 0.);
            }
            r.release[slot]=upstream;
            r.emits[slot]=emits_output(b.prefix,b.size);
            if (dispatch_calendar && i+1>state.completed[2]) r.release[slot]+=host_cost.ack;
            ++r.blocks;
        }
        return r;
    }

    double terminal(path s,bool informed) {
        while (s.pos<total) {
            unsigned c=std::min(b2_cap,(stop_at.empty()?total:stop_at[s.pos])-s.pos);
            append(s.calendar,s.pos,c,informed);
            s.pos+=c;
        }
        return s.calendar.free[2];
    }

    void value_observe(const ggml_rolling_snapshot & s,int64_t now) {
        if (remaining_work.empty()) {
            remaining_work.resize(total+1);
            for (unsigned p=total;p-->0;) {
                const auto c=std::min(b2_cap,(stop_at.empty()?total:stop_at[p])-p);
                for (size_t j=0;j<3;++j) {
                    const auto work=duration(j,p,c,false);
                    remaining_work[p][j]=work+remaining_work[p+c][j];
                }
            }
            // The terminal block is the last chunk of the maximum-legal reference.
            unsigned i=total-1;
            while (i && !stop_at.empty() && stop_at[i-1]==total) --i;
            if (stop_at.empty()) i=0;
            const unsigned c=(total-i-1)%b2_cap+1;
            for (size_t j=0;j<3;++j) tail_cost[j]=duration(j,total-c,c,false);
            const auto chunk=std::min(b2_cap,stop_at.empty()?total:stop_at[0]);
            double bottleneck=0.;
            for (size_t j=0;j<3;++j) bottleneck=std::max(bottleneck,duration(j,0,chunk,false));
            prior_rate=std::clamp(.90*chunk/std::max(1.,bottleneck),.1,2.);
        }
        const auto retired=std::min(s.completed[2],committed.size());
        const auto done=retired ? committed[retired-1].prefix+committed[retired-1].size : 0;
        value_feedback.update(now,done);
        const auto floor=committed.size()>physical_slots ? committed.size()-physical_slots+1 : 1;
        for (size_t k=std::max<size_t>(value_feedback.last_gpu+1,floor);k<=committed.size();++k) {
            const auto & obs=observed_gpu[(k-1)%physical_slots];
            if (obs.block!=k || !obs.start || !obs.end || obs.end>now || obs.end<=obs.start) continue;
            const auto & previous=committed[k-1];
            // Old M1 also folds Rank 0's serialized read into the service interval.
            const double tail=retrained ? observed_rank0_tail(previous.size) : 75.;
            const double ratio=((obs.end-obs.start)/1000.+tail)/duration(0,previous.prefix,previous.size,false);
            value_feedback.gpu_scale=.8*value_feedback.gpu_scale+.2*std::clamp(ratio,.55,1.8);
            value_feedback.last_gpu=k;
        }
    }

    p7::features value_features(const path & s) const {
        const auto & r=s.calendar;
        const auto ms=[](double t){return std::max(0.,t)/1000.;};
        const double anchor=r.host;
        const double g=std::max(0.,r.free[2]-anchor);
        const auto rest=total-s.pos;
        const auto done=std::min(value_feedback.completed,s.pos);
        const auto left=rest ? (stop_at.empty()?total:stop_at[s.pos])-s.pos : 0;
        const auto local=rest ? (position.empty()?s.pos:position[s.pos]) : 0;
        unsigned active=0, credit=0;
        double latest_release=0;
        for (unsigned i=0;i<physical_slots;++i) {
            active+=r.release[i]>anchor;
            latest_release=std::max(latest_release,r.release[i]);
        }
        for (unsigned i=0;i<r.credit_count;++i) {
            credit+=r.credit_release[(r.credit_head+i)%physical_slots]>anchor;
        }
        const auto work=remaining_work[s.pos];
        const auto flow=value_feedback.rates(prior_rate,value_cfg);
        const double scale=value_feedback.gpu_scale;
        auto estimate=[&](double rank0_scale) {
            if (!rest) return g;
            // Rank work is concurrent. Only the final block's downstream chain
            // is included as a drain, and already locked work supplies the floor.
            const double r0=std::max(0.,r.free[0]-anchor)+rank0_scale*work[0]+tail_cost[1]+tail_cost[2];
            const double r1=std::max(0.,r.free[1]-anchor)+work[1]+tail_cost[2];
            const double r2=g+work[2];
            const double critical=std::max({g,r0,r1,r2});
            if (!value_feedback.known) return critical;
            const double observed=std::max(g,(total-done)/flow[value_cfg.rate]);
            const double pressure=std::max(0.,critical-g)*.03*active/physical_slots;
            return std::max(g,.85*critical+.15*observed+pressure);
        };
        return {total/4096.,done/4096.,(s.pos-done)/4096.,rest/4096.,left/4096.,local/4096.,
                double(active),double(credit),double(physical_slots),double(water),
                ms(r.free[0]-anchor),ms(r.free[1]-anchor),ms(r.free[2]-anchor),
                ms(r.dispatcher_free-anchor),ms(anchor),ms(g),
                ms(work[0]),ms(work[1]),ms(work[2]),flow[0],flow[1],flow[2],scale,
                ms(rest?tail_cost[0]:0),ms(rest?tail_cost[1]:0),ms(rest?tail_cost[2]:0),
                ms(latest_release-anchor),ms(prepare_duration()),double(value_feedback.known),
                total ? double(s.pos)/total : 1.,ms(estimate(1.)),ms(estimate(scale))};
    }

    double value_score(const path & s,unsigned mode,bool informed) {
        if (s.pos==total) return s.calendar.free[2];
        if (mode==0) return terminal(s,informed);
        return s.calendar.host+p7::remaining(mode,value_features(s),value_cfg);
    }

    path value_search(unsigned p,resources r,bool informed,unsigned forced) {
        visited=flat_scores=scored=0;
        std::vector<path> beam{{p,0,r,0}};
        for (unsigned h=0;h<horizon;++h) {
            std::vector<path> next;
            next.reserve(beam.size()*(value_cfg.grid ? 15 : 4));
            for (const auto & parent:beam) {
                if (parent.pos==total) {next.push_back(parent);continue;}
                const unsigned limit=(stop_at.empty()?total:stop_at[parent.pos])-parent.pos;
                unsigned previous=0;
                double min_score=std::numeric_limits<double>::infinity(),max_score=-min_score;
                size_t alternatives=0;
                auto visit=[&](unsigned nominal) {
                    const auto c=std::min({nominal,b2_cap,limit});
                    if (c==previous || (!h && forced && c!=forced)) return;
                    previous=c;
                    path child{parent.pos+c,h?parent.first:c,parent.calendar,0};
                    append(child.calendar,parent.pos,c,informed);
                    ++visited;
                    const auto mode=value_cfg.mode==0 && value_cfg.grid && h+1<horizon ? 3 : value_cfg.mode;
                    if (value_cfg.grid || h+1==horizon || child.pos==total) {
                        child.finish=value_score(child,mode,informed);
                    }
                    ++alternatives;
                    min_score=std::min(min_score,child.finish);
                    max_score=std::max(max_score,child.finish);
                    next.push_back(std::move(child));
                };
                if (!value_cfg.grid) {
                    for (unsigned c:{256u,512u,768u,b2_cap}) visit(c);
                } else {
                    for (unsigned c=128;c<=1024;c+=value_cfg.grid) visit(c);
                }
                if (!h && alternatives>1) {
                    ++scored;
                    flat_scores+=max_score-min_score<1e-5;
                }
            }
            auto cmp=[](const path & a,const path & b){return a.finish<b.finish;};
            if (value_cfg.grid || h+1==horizon) std::stable_sort(next.begin(),next.end(),cmp);
            if (value_cfg.grid && h+1<horizon && next.size()>value_cfg.beam) next.resize(value_cfg.beam);
            beam.swap(next);
        }
        return beam.front();
    }

    path search(uint32_t p,resources t,bool informed,uint32_t forced_first=0) {
        if (value_cfg.enabled) return value_search(p,t,informed,forced_first);
        std::vector<path> beam{{p,0,t,0}};
        for (unsigned h=0;h<horizon;++h) {
            std::vector<path> next;
            for (const auto & parent:beam) {
                if (parent.pos==total) {next.push_back(parent);continue;}
                unsigned previous=0;
                for (unsigned nominal : {256u,512u,768u,b2_cap}) {
                    const unsigned limit=(stop_at.empty()?total:stop_at[parent.pos])-parent.pos;
                    const unsigned c=std::min({nominal,b2_cap,limit});
                    if (c==previous || (h==0 && forced_first && c!=forced_first)) {continue;}
                    previous=c;
                    path child{parent.pos+c,h?parent.first:c,parent.calendar,0};
                    child.mixed=parent.mixed || (layout_water && child.pos<total && c!=child.first);
                    append(child.calendar,parent.pos,c,informed);
                    if (child.pos==total || h+1==horizon || horizon>4) {
                        child.finish=terminal(child,informed);
                    }
                    next.push_back(child);
                }
            }
            if (h+1==horizon || horizon>4) {
                std::stable_sort(next.begin(),next.end(),[](const path & a,const path & b){return a.finish<b.finish;});
            }
            // Up to four steps, retain the complete Bellman frontier (at most 4^4).
            // Longer horizons use a width-eight beam to bound controller CPU and memory.
            if (horizon>4 && next.size()>8) {next.resize(8);}
            beam.swap(next);
        }
        return beam.front();
    }

    uint32_t next(uint32_t p,const ggml_rolling_snapshot & s,int64_t now) {
        observe(s,p);
        if (value_cfg.enabled) value_observe(s,now);
        auto t=backlog(s,now);
        const auto blind=search(p,t,false);
        if (dispatch_calendar && std::getenv("HQPC_TIMING_TRACE")) {
            auto next=t;
            append(next,p,blind.first,false);
            const auto slot=t.blocks%physical_slots;
            fprintf(stderr,"hqpc-time p=%u q=%u blocks=%zu release_ms=%.3f submit_ms=%.3f "
                    "next_gpu_ms=%.3f finish_ms=%.3f unknown_start=%u,%u,%u\n",
                    p,water,t.blocks,next.dispatch[slot],next.submit[slot],next.rank0_start[slot],
                    blind.finish,t.unknown_start[0],t.unknown_start[1],t.unknown_start[2]);
        }
        if (value_cfg.enabled && std::getenv("P7_TRACE")) {
            fprintf(stderr,"p7-plan pos=%u c=%u mode=%u grid=%u beam=%u H=%u nodes=%zu "
                    "flat=%zu scored=%zu finish_ms=%.6f now=%lld\n",
                    p,blind.first,value_cfg.mode,value_cfg.grid,value_cfg.beam,horizon,visited,
                    flat_scores,scored,blind.finish,(long long)now);
        }
        blind_choice=blind.first;
        preview_mixed=blind.mixed;
        if (!control || !sample_end) {return blind_choice;}
        auto best=search(p,t,true);
        if (best.first==blind_choice) {return blind_choice;}
        auto reference=search(p,t,true,blind_choice);
        return best.finish+1.0<reference.finish ? best.first : blind_choice;
    }

    size_t mixed_water_floor(const ggml_rolling_snapshot & s,uint32_t p,uint32_t c) {
        if (!layout_water || p+c>=total) {return 1;}
        bool mixed=preview_mixed;
        for (size_t i=s.completed[2];!mixed && i<committed.size();++i) {
            mixed=committed[i].size!=c;
        }
        if (!mixed) {return 1;}
        const double t0=duration(0,p,c,false);
        const double coverage=1+(duration(1,p,c,false)+duration(2,p,c,false))/t0;
        return size_t(std::min(double(width-2),std::ceil(coverage)));
    }
};
