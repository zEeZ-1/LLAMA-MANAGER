#pragma once
#include <array>
#include <cmath>
#include <cinttypes>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

extern "C" size_t phase5_feedback_read(ggml_rolling_session *, size_t, int64_t *, size_t);

struct phase5_policy {
    std::string mode = "hq";
    unsigned base = 1024;
    unsigned floor = 256;
    double smooth = 0.75;
    std::array<double,3> init{};
    std::array<double,3> online{};
    double target = 0;
    double net_slope = 0;
    unsigned count = 0, even_rows = 0, extra_rows = 0;
    using sample = std::array<double,4>;
    std::vector<sample> samples;
    size_t cursor = 0;
    unsigned fitted = 0;
    bool gpu_feedback = true;
    bool model_stock_release = true;

    void init_from_env() {
        if (const char * cfg = std::getenv("PHASE5_RULE")) {
            std::istringstream in(cfg);
            in >> mode >> base >> floor >> smooth >> init[0] >> init[1] >> init[2] >> target;
            if (mode=="dmb") in >> net_slope;
            std::string variant;
            if (in >> variant) {
                gpu_feedback = variant != "legacy" && variant != "slots";
                model_stock_release = variant != "legacy";
            }
        }
        samples.reserve(30);
    }

    // Active-set NNLS on the three normalized source features.
    bool fit() {
        if (samples.size() < 5) return false;
        double best = 1e100;
        bool found = false;
        std::array<double,3> candidate{};
        for (unsigned mask=1; mask<8; ++mask) {
            std::array<unsigned,3> cols{};
            unsigned n=0;
            for (unsigned j=0;j<3;++j) if ((mask>>j)&1) cols[n++]=j;
            double m[3][4]{};
            for (const auto & s : samples) for (unsigned i=0;i<n;++i) {
                m[i][n] += s[cols[i]]*s[3];
                for (unsigned j=0;j<n;++j) m[i][j] += s[cols[i]]*s[cols[j]];
            }
            bool singular=false;
            for (unsigned j=0;j<n;++j) {
                unsigned q=j;
                for (unsigned i=j+1;i<n;++i) if (std::abs(m[i][j])>std::abs(m[q][j])) q=i;
                if (std::abs(m[q][j])<1e-10) {singular=true;break;}
                for (unsigned k=0;k<=n;++k) std::swap(m[q][k],m[j][k]);
                double scale=m[j][j];
                for (unsigned k=j;k<=n;++k) m[j][k]/=scale;
                for (unsigned i=0;i<n;++i) if (i!=j) {
                    double r=m[i][j];
                    for (unsigned k=j;k<=n;++k) m[i][k]-=r*m[j][k];
                }
            }
            if (singular) {
                // With a constant chunk size the intercept and the linear
                // cost are not identifiable, even if a submodel fits exactly.
                if (gpu_feedback && mask==7) return false;
                continue;
            }
            std::array<double,3> v{};
            for (unsigned i=0;i<n;++i) v[cols[i]]=m[i][n];
            if (*std::min_element(v.begin(),v.end()) < -1e-8) continue;
            double loss=0;
            for (const auto & s:samples) {
                double residual=(s[0]*v[0]+s[1]*v[1]+s[2]*v[2])-s[3];
                loss+=residual*residual;
            }
            if (loss<best) {best=loss;candidate=v;found=true;}
        }
        if (!found) return false;
        if (gpu_feedback) {
            const double initial=base/1024.;
            const double goal=target>0 ? target : init[0]*initial*initial+init[1]*initial;
            // A non-positive time budget admits no positive root. Keep the
            // last usable model, including the startup model on the first fit.
            if (candidate[2]>=goal || !(candidate[0]>0 || candidate[1]>0)) return false;
            // For a positive startup projection/FFN cost, an NNLS solution
            // pinned to zero linear cost on the short online trace is
            // underconstrained. Keep the last usable fit and retry next sample.
            if (init[1]>0 && candidate[1]<=0) return false;
        }
        online=candidate;
        ++fitted;
        return true;
    }

    void observe(ggml_rolling_session * stream, const llama_rolling_plan & roll) {
        if (mode!="dcpp" || samples.size()>=30 || !stream) return;
        if (gpu_feedback) {
            // Consume only completed Rank 0 GPU observations visible at
            // this decision. Missing data never becomes a boundary label.
            const auto now=ggml_time_us();
            for (; cursor<roll.committed.size() && cursor<30; ++cursor) {
                const auto & event=roll.observed_gpu[cursor%roll.physical_slots];
                if (event.block>cursor+1) continue;
                if (event.block!=cursor+1 || event.start<=0 || event.end<=event.start || event.end>now) break;
                const auto & chunk=roll.committed[cursor];
                const auto prefix=roll.position.empty()?chunk.prefix:roll.position[chunk.prefix];
                const double c=chunk.size/1024., h=prefix/1024.;
                const double elapsed=(event.end-event.start)/1000.;
                samples.push_back({c*(c+h),c,1.,elapsed});
                const bool updated=fit();
                if (getenv("GGML_PIPELINE_TRACE")) {
                    fprintf(stderr,"dcpp-gpu k=%zu us=%lld end=%lld sample_ms=%.6f count=%zu accepted=%d\n",
                            cursor+1,(long long)now,(long long)event.end,elapsed,samples.size(),int(updated));
                }
            }
            return;
        }
        std::array<int64_t,30> us{};
        auto take = phase5_feedback_read(stream,cursor,us.data(),std::min(30-samples.size(),us.size()));
        for (size_t i=0;i<take && cursor<roll.committed.size();++i,++cursor) {
            auto b=roll.committed[cursor];
            auto hist=roll.position.empty()?b.prefix:roll.position[b.prefix];
            const double c=b.size/1024., h=hist/1024.;
            samples.push_back({c*(c+h),c,1.,us[i]/1000.});
            fit();
        }
    }

    unsigned width(unsigned hist, unsigned limit, unsigned ctx) const {
        unsigned c;
    c=base;
    if (hist) {
        bool history=mode=="dcpp" && fitted;
        auto v=history?online:init;
        const double x=hist/1024., initial=base/1024.;
        const double goal=target>0 ? target : init[0]*initial*initial+init[1]*initial;
        const double b=(history?1.:2.)*v[0]*x+v[1];
        const double delta=goal-(history?v[2]:0);
        const double disc=b*b+4*v[0]*delta;
        const bool curvature=mode=="dck" ? v[0]>0 : v[0]!=0 || (gpu_feedback && b>0);
        if (delta>0 && disc>=0 && b+std::sqrt(disc)>0 && curvature) {
            const double raw=2048*delta/(b+std::sqrt(disc));
            const double adjusted=base+smooth*(raw-base);
            c=unsigned(std::max(adjusted,double(mode=="dck"?base/4:floor)));
            if (mode=="dck") {
                c=std::max(64u,c/64*64);
                if (ctx>hist+100) c=std::min(c,(ctx-hist-100)/64*64);
                if (!c) c=base;
            } else {
                c=(c+63)/64*64;
            }
        }
    }
    if (mode=="dcpp") c=std::min(c,base);
        return std::min(c,limit);
    }

    unsigned next(llama_rolling_plan & roll, ggml_rolling_session * stream, unsigned p,
                  const ggml_rolling_snapshot & state, unsigned ctx) {
        unsigned c = 0;
        const auto begin=ggml_time_us();
        const unsigned limit=std::min(roll.cap,(roll.stop_at.empty()?roll.total:roll.stop_at[p])-p);
        const unsigned hist=roll.position.empty()?p:roll.position[p];
        if (mode=="hq") {
            c=roll.next(p,state,begin);
        } else if (mode=="no-state") {
            const auto choice=roll.search(p,{},false);
            roll.blind_choice=c=choice.first;
        } else if (mode=="dmb") {
            if (!count) {
                double best=1e100;
                for (unsigned m=3;m<=std::max(3u,roll.total/128);++m) {
                    if ((roll.total+m-1)/m>roll.cap || m>roll.total) continue;
                    double c=double(roll.total)/m;
                    double comp=init[0]+c/1024*(init[1]+init[2]*(roll.total/2.+c/2)/4096);
                    double comm=target+net_slope*c/1024;
                    double value=std::abs(3*comp+2*comm-m*comp);
                    if (value<best) {best=value;count=m;}
                }
                if (count) {even_rows=roll.total/count;extra_rows=roll.total%count;}
            }
            c=count ? even_rows+unsigned(roll.committed.size()<extra_rows) : base;
        } else if (mode=="dck" || mode=="dcpp") {
            observe(stream,roll);
            c=width(hist,limit,ctx);
        } else {
            c=base;
        }
        c=std::min(c,limit);
        if (getenv("GGML_PIPELINE_TRACE")) {
            LLAMA_LOG_INFO("phase5 plan mode=%s block=%zu p=%u c=%u us=%" PRId64 " fit=%u seen=%zu a=%.5f b=%.5f d=%.5f\n",
                           mode.c_str(),roll.committed.size(),p,c,ggml_time_us()-begin,fitted,samples.size(),
                           online[0],online[1],online[2]);
        }
        return c;
    }
};
