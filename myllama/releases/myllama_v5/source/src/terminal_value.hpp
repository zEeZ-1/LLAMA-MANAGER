#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace p7 {
constexpr size_t dim=32, hidden=16;
using features=std::array<double,dim>;

struct tree_node { int f=-1, left=0, right=0; double threshold=0., value=0.; };
struct model {
    int family=0;
    bool residual=false;
    features mean{},scale{},linear{};
    double bias=0.;
    std::vector<std::vector<tree_node>> trees;
    std::array<features,hidden> w{};
    std::array<double,hidden> b{},out{};

    bool load(const std::string & path) {
        std::ifstream f(path);
        std::string fmt;
        if (!(f>>fmt>>family>>residual) || fmt!="p7-model-v1" || family<1 || family>3) return false;
        for (auto & x:mean) if (!(f>>x)) return false;
        for (auto & x:scale) if (!(f>>x) || !(x>0.)) return false;
        if (!(f>>bias)) return false;
        if (family==1) {
            for (auto & x:linear) if (!(f>>x)) return false;
        } else if (family==2) {
            size_t n;
            if (!(f>>n) || n>256) return false;
            trees.resize(n);
            for (auto & tree:trees) {
                size_t count;
                if (!(f>>count) || !count || count>31) return false;
                tree.resize(count);
                for (size_t i=0;i<count;++i) {
                    auto & t=tree[i];
                    if (!(f>>t.f>>t.threshold>>t.left>>t.right>>t.value) || t.f>=int(dim)) return false;
                    if (t.f>=0 && (t.left<=int(i) || t.right<=int(i) ||
                                   size_t(t.left)>=count || size_t(t.right)>=count)) return false;
                }
            }
        } else {
            for (auto & row:w) for (auto & x:row) if (!(f>>x)) return false;
            for (auto & x:b) if (!(f>>x)) return false;
            for (auto & x:out) if (!(f>>x)) return false;
        }
        return (f>>std::ws).eof();
    }

    double predict(features x) const {
        for (size_t j=0;j<dim;++j) x[j]=std::clamp((x[j]-mean[j])/scale[j],-12.,12.);
        double y=bias;
        if (family==1) {
            for (size_t j=0;j<dim;++j) y+=linear[j]*x[j];
        } else if (family==2) {
            for (const auto & tree:trees) {
                size_t i=0;
                while (tree[i].f>=0) {
                    const auto & t=tree[i];
                    i=x[t.f]<t.threshold ? t.left : t.right;
                }
                y+=tree[i].value;
            }
        } else {
            for (size_t i=0;i<hidden;++i) {
                double z=b[i];
                for (size_t j=0;j<dim;++j) z+=w[i][j]*x[j];
                y+=out[i]*std::max(0.,z);
            }
        }
        return y*1000.;
    }
};

struct config {
    bool enabled=false;
    unsigned mode=0,grid=0,beam=8,rate=0,window=4;
    double alpha=.2;
    std::string model_file;
    model learned;
    std::vector<model> policy_models;
    double minimum_bias=0.;

    bool load_policies(const std::string & path) {
        std::ifstream f(path);
        std::string magic,file;
        size_t n;
        if (!(f>>magic>>minimum_bias>>n) || magic!="p71-policy-v1" || !std::isfinite(minimum_bias) ||
            minimum_bias<0. || !n || n>16) return false;
        policy_models.resize(n);
        for (auto & value:policy_models) if (!(f>>file) || !value.load(file)) return false;
        return (f>>std::ws).eof();
    }

    bool read(const std::string & path) {
        std::ifstream f(path);
        if (!f.is_open()) return true;
        std::string magic;
        if (!(f>>magic>>mode>>grid>>beam>>rate>>window>>alpha>>model_file) || magic!="p7-plan-v1" ||
            mode>6 || (grid!=0 && grid!=128 && grid!=64) || !beam || beam>128 ||
            rate>2 || !window || window>16 || !(alpha>0. && alpha<=1.) || !(f>>std::ws).eof()) return false;
        if (mode==5 && !learned.load(model_file)) return false;
        if (mode==6 && !load_policies(model_file)) return false;
        enabled=true;
        return true;
    }
};

struct feedback {
    struct sample { double tokens,ms; };
    std::deque<sample> recent;
    double cumulative_tokens=0, cumulative_ms=0;
    std::array<double,3> ewma{}; // alpha 0.10, 0.20, 0.40
    double gpu_scale=1.;
    uint64_t last_time=0, last_gpu=0;
    unsigned last_tokens=0, completed=0, known=0;
    void update(uint64_t now,unsigned done) {
        completed=done;
        if (done<=last_tokens) return;
        if (!last_time) {
            last_time=now;
            last_tokens=done;
            return;
        }
        const double dt=(now-last_time)/1000.;
        if (dt<=0.) return;
        const double n=done-last_tokens;
        last_time=now;
        last_tokens=done;
        cumulative_tokens+=n;
        cumulative_ms+=dt;
        recent.push_back({n,dt});
        if (recent.size()>16) recent.pop_front();
        const std::array<double,3> a{.10,.20,.40};
        for (size_t j=0;j<a.size();++j) ewma[j]=ewma[j]>0 ? ewma[j]*(1.-a[j])+a[j]*n/dt : n/dt;
        ++known;
    }
    std::array<double,3> rates(double prior,const config & cfg) const {
        std::array<double,3> a{prior,prior,prior};
        if (!known) return a;
        const double p=std::max(.001,prior);
        auto bounded=[p](double x){return std::clamp(x,.30*p,1.50*p);};
        double n=0,ms=0;
        size_t remaining=cfg.window;
        for (auto i=recent.rbegin();i!=recent.rend() && remaining;++i,--remaining) {
            n+=i->tokens;
            ms+=i->ms;
        }
        const size_t alpha=cfg.alpha<=.10 ? 0 : cfg.alpha>=.40 ? 2 : 1;
        return {bounded(cumulative_tokens/cumulative_ms),bounded(ms>0 ? n/ms : p),bounded(ewma[alpha])};
    }
};

inline double remaining(unsigned mode,const features & x,const config & cfg) {
    const double g=x[15]*1000.;
    const double u=x[3]*4096.;
    if (u==0.) return g;
    if (mode==1) return std::max(g,(x[2]*4096.+u)/std::max(.001,x[19+cfg.rate]));
    if (mode==2) return g+u/std::max(.001,x[19+cfg.rate]);
    if (mode==3 || mode==4) return std::max(g,x[mode==3?30:31]*1000.);
    if (mode==6) {
        double t=std::numeric_limits<double>::infinity();
        for (const auto & model:cfg.policy_models) {
            const auto raw=model.predict(x)+(model.residual ? x[31]*1000. : 0.);
            if (std::isfinite(raw)) t=std::min(t,std::max(g,raw));
        }
        return std::isfinite(t) ? std::max(g,t+cfg.minimum_bias) : std::max(g,x[31]*1000.);
    }
    const double learned=cfg.learned.predict(x)+(cfg.learned.residual ? x[31]*1000. : 0.);
    return std::isfinite(learned) ? std::max(g,learned) : std::max(g,x[31]*1000.);
}
} // namespace p7
