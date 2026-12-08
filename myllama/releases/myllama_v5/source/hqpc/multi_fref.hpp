#pragma once

#include <chrono>
#include <cstdio>
#include <limits>
#include <sstream>
#include <time.h>
#include <utility>

namespace phase8 {
enum class suffix { max, dcpp, minimum };

inline suffix parse_suffix(const std::string & name) {
    if (name == "max") return suffix::max;
    if (name == "dcpp") return suffix::dcpp;
    if (name == "min") return suffix::minimum;
    throw std::runtime_error("Invalid Phase 8 suffix: " + name);
}

struct config {
    suffix reference = suffix::max;
    unsigned beam = 0;
    phase5_policy predictor;
    bool enabled = false;

    void load(const char * cost) {
        if (!cost) return;
        std::ifstream f(std::string(cost) + ".p8");
        if (!f.is_open()) return;
        std::string magic, name;
        auto & p = predictor;
        if (!(f >> magic >> name >> beam >> p.mode >> p.base >> p.floor >> p.smooth
               >> p.init[0] >> p.init[1] >> p.init[2] >> p.target)
            || magic != "phase8-v1" || beam > 128 || p.mode != "dcpp"
            || p.floor < 128 || p.floor > p.base || p.base > 1024 || p.base % 64
            || !(f >> std::ws).eof()) {
            throw std::runtime_error("Invalid Phase 8 experiment profile");
        }
        reference = parse_suffix(name);
        enabled = true;
    }
};

using clock_type = std::chrono::steady_clock;
constexpr auto inf = std::numeric_limits<double>::infinity();

inline int64_t cpu_ns() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return 1000000000LL*t.tv_sec + t.tv_nsec;
}

struct score {
    double finish = inf;
    bool dcpp = false;
};

struct node {
    llama_rolling_plan::resources calendar;
    std::array<unsigned,16> cuts{};
    unsigned pos = 0;
    unsigned depth = 0;
    score value;
};

struct result {
    node best;
    // Finish of the best complete witness discovered for each first action.
    std::map<unsigned,double> first_values;
    std::vector<double> depth_best;
    std::vector<unsigned> max_plan, dcpp_plan;
    double max_finish = 0, dcpp_finish = 0;
    size_t nodes = 0, suffix_steps = 0, pruned = 0, incumbent_kept = 0;
    int64_t cpu = 0, wall = 0;
};

class planner {
    llama_rolling_plan & roll;
    const phase5_policy & predictor;
    unsigned ctx, beam;
    suffix mode;
    bool dense;
    std::vector<unsigned> next_dcpp;
    result out;

    unsigned available(unsigned pos) const {
        return std::min(roll.b2_cap, (roll.stop_at.empty() ? roll.total : roll.stop_at[pos]) - pos);
    }

    unsigned width(unsigned pos, bool dcpp) {
        if (!dcpp) return available(pos);
        unsigned & cache = next_dcpp[pos];
        if (!cache) {
            const unsigned history = roll.position.empty() ? pos : roll.position[pos];
            cache = predictor.width(history, available(pos), ctx);
        }
        return cache;
    }

    double tail(const node & n, bool dcpp, double cutoff=inf, std::vector<unsigned> * cuts=nullptr) {
        auto state = n.calendar;
        for (unsigned pos=n.pos; pos<roll.total;) {
            // The final rank's completion is monotone under append().
            if (state.free[2] > cutoff) return inf;
            const auto c = width(pos, dcpp);
            roll.append(state, pos, c, false);
            ++out.suffix_steps;
            if (cuts) cuts->push_back(c);
            pos+=c;
        }
        return state.free[2];
    }

    score evaluate(const node & n, double cutoff=inf) {
        if (mode == suffix::dcpp) return {tail(n,true,cutoff),true};
        const double maximal = tail(n,false,cutoff);
        if (mode == suffix::max) return {maximal,false};
        const double dcpp = tail(n,true,std::min(maximal,cutoff));
        return dcpp < maximal ? score{dcpp,true} : score{maximal,false};
    }

    // Keep the incumbent on equal score. For a fresh search order, visit larger
    // actions first. Beam ordering uses the same deterministic tie semantics.
    static bool preferred(const node & a, const node & b) {
        if (a.value.finish != b.value.finish) return a.value.finish < b.value.finish;
        return a.cuts > b.cuts;
    }

    void keep(const node & n) {
        const auto c=n.cuts[0];
        if (std::isfinite(n.value.finish)) {
            auto [i, added]=out.first_values.try_emplace(c,n.value.finish);
            if (!added) i->second=std::min(i->second,n.value.finish);
        }
        if (n.value.finish < out.best.value.finish) out.best=n;
    }

    template<class Visitor>
    void children(const node & n, const Visitor & visit) {
        const unsigned limit=available(n.pos);
        unsigned previous=0;
        const int step=dense ? 64 : 256;
        for (int nominal=1024; nominal >= (dense ? 128 : 256); nominal-=step) {
            const unsigned c=std::min(unsigned(nominal),limit);
            if (c==previous) continue;
            previous=c;
            node child=n;
            child.cuts[n.depth]=c;
            ++child.depth;
            roll.append(child.calendar,n.pos,c,false);
            child.pos+=c;
            ++out.nodes;
            visit(child);
        }
    }

    void exact(const node & n, unsigned depth) {
        if (n.pos==roll.total || !depth) {
            node end=n;
            // No per-arm score may be pruned using a different arm's incumbent.
            const auto it=out.first_values.find(end.cuts[0]);
            end.value=evaluate(end,it==out.first_values.end()?inf:it->second);
            keep(end);
            return;
        }
        children(n,[&](const node & c) {exact(c,depth-1);});
    }

    void bounded(const node & root, unsigned depth) {
        std::vector<node> frontier{root}, work;
        work.reserve(std::max(15u,beam*15));
        frontier.reserve(beam);
        for (unsigned d=0; d<depth && !frontier.empty(); ++d) {
            work.clear();
            bool improved=false;
            for (const auto & n:frontier) {
                children(n,[&](node & child) {
                    child.value=evaluate(child);
                    improved|=child.value.finish < out.best.value.finish;
                    keep(child);
                    if (child.pos<roll.total) work.push_back(std::move(child));
                });
            }
            out.depth_best.push_back(out.best.value.finish);
            out.incumbent_kept+=!improved;
            if (work.size()>beam) {
                std::nth_element(work.begin(),work.begin()+beam,work.end(),preferred);
                out.pruned+=work.size()-beam;
                work.resize(beam);
            }
            std::sort(work.begin(),work.end(),preferred);
            frontier.swap(work);
        }
    }

public:
    planner(llama_rolling_plan & p, const phase5_policy & frozen, unsigned context,
            suffix ref, unsigned width, bool grid=true)
        : roll(p), predictor(frozen), ctx(context), beam(width), mode(ref), dense(grid),
          next_dcpp(ref==suffix::max ? 0 : roll.total+1) {}

    result search(unsigned pos, const llama_rolling_plan::resources & state, unsigned depth) {
        const auto cpu_begin=cpu_ns();
        const auto wall_begin=clock_type::now();
        const node root{state,{},pos,0,{}};
        if (pos==roll.total) {
            out.best=root;
            out.best.value={state.free[2],false};
        } else if (beam) {
            bounded(root,depth);
        } else {
            exact(root,depth);
            out.depth_best.push_back(out.best.value.finish);
        }
        // Replay the two full witnesses from exactly the chosen explicit endpoint.
        if (next_dcpp.empty()) next_dcpp.resize(roll.total+1);
        out.max_finish=tail(out.best,false,inf,&out.max_plan);
        out.dcpp_finish=tail(out.best,true,inf,&out.dcpp_plan);
        out.cpu=cpu_ns()-cpu_begin;
        out.wall=std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-wall_begin).count();
        return std::move(out);
    }
};

inline void trace_state(const llama_rolling_plan & roll, const ggml_rolling_snapshot & snapshot,
                        const phase5_policy & ref, int64_t tau, unsigned pos) {
    std::ostringstream s;
    s.precision(17);
    s << "phase8-state {\"tau\":" << tau << ",\"pos\":" << pos << ",\"n\":" << roll.total
      << ",\"setup\":" << roll.setup_ms << ",\"locked\":[";
    bool first=true;
    for (auto c:roll.committed) {
        if (!first) s << ',';
        first=false;
        s << c.size;
    }
    s << "],\"ranks\":[";
    for (unsigned j=0; j<3; ++j) {
        if (j) s << ',';
        s << '[' << snapshot.started[j] << ',' << snapshot.completed[j] << ',' << snapshot.started_us[j] << ']';
    }
    s << "],\"gpu0\":[";
    first=true;
    for (const auto & g:roll.observed_gpu) {
        if (!g.block) continue;
        if (!first) s << ',';
        first=false;
        s << '[' << g.block << ',' << g.start << ',' << g.end << ']';
    }
    s << "]}\nphase8-ref {\"pos\":" << pos << ",\"values\":[" << ref.base << ',' << ref.floor << ','
      << ref.smooth << ',' << ref.target << ',' << ref.fitted;
    for (auto v:ref.init) s << ',' << v;
    for (auto v:ref.online) s << ',' << v;
    s << "]}";
    fprintf(stderr,"%s\n",s.str().c_str());
}

inline std::string json(const result & r) {
    std::ostringstream s;
    s.precision(17);
    s << "{\"finish_ms\":" << r.best.value.finish << ",\"max_ms\":" << r.max_finish
      << ",\"dcpp_ms\":" << r.dcpp_finish << ",\"tail\":\"" << (r.best.value.dcpp ? "dcpp" : "max")
      << "\",\"nodes\":" << r.nodes << ",\"suffix_steps\":" << r.suffix_steps << ",\"pruned\":" << r.pruned
      << ",\"retained\":" << r.incumbent_kept << ",\"cpu_ns\":" << r.cpu << ",\"wall_ns\":" << r.wall;
    const auto print=[&](const char * name,const auto & v) {
        s << ",\"" << name << "\":[";
        bool first=true;
        for (auto x:v) { if (!first) s << ','; first=false; s << x; }
        s << ']';
    };
    print("explicit",std::vector<unsigned>(r.best.cuts.begin(),r.best.cuts.begin()+r.best.depth));
    print("max_suffix",r.max_plan);
    print("dcpp_suffix",r.dcpp_plan);
    print("depth_best",r.depth_best);
    s << ",\"first_scores\":{";
    bool first=true;
    for (auto [c,t]:r.first_values) {
        if (!first) s << ',';
        first=false;
        s << '"' << c << "\":" << t;
    }
    s << "}}";
    return s.str();
}
} // namespace phase8
