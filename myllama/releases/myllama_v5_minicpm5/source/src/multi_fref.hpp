#pragma once

#include <chrono>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <time.h>
#include <utility>

namespace phase8 {
enum class suffix { max, dcpp, minimum, fixed_min };

inline suffix parse_suffix(const std::string & name) {
    if (name == "max") return suffix::max;
    if (name == "dcpp") return suffix::dcpp;
    if (name == "min") return suffix::minimum;
    if (name == "fixed-min") return suffix::fixed_min;
    throw std::runtime_error("Invalid Phase 8 suffix: " + name);
}

struct config {
    suffix reference = suffix::max;
    unsigned beam = 0;
    phase5_policy predictor;
    std::vector<unsigned> widths;
    bool enabled = false;

    void load(const char * cost) {
        if (!cost) return;
        std::ifstream f(std::string(cost) + ".p8");
        if (!f.is_open()) return;
        std::string magic, name;
        auto & p = predictor;
        if (!(f >> magic >> name >> beam) || magic != "phase8-v1" || beam > 128) {
            throw std::runtime_error("Invalid Phase 8 experiment profile");
        }
        reference = parse_suffix(name);
        if (reference == suffix::fixed_min) {
            widths.clear();
            while (!(f >> std::ws).eof()) {
                int c;
                if (!(f >> c) || c < 64 || c > 8192 || c % 64) {
                    throw std::runtime_error("Invalid fixed suffix width");
                }
                if (std::find(widths.begin(), widths.end(), unsigned(c)) == widths.end()) {
                    widths.push_back(c);
                }
            }
            if (widths.empty()) throw std::runtime_error("Missing fixed suffix widths");
            enabled = true;
            return;
        }
        if (!(f >> p.mode >> p.base >> p.floor >> p.smooth
               >> p.init[0] >> p.init[1] >> p.init[2] >> p.target)
            || p.mode != "dcpp"
            || p.floor < 128 || p.floor > p.base || p.base > 8192 || p.base % 64
            || !(f >> std::ws).eof()) {
            throw std::runtime_error("Invalid Phase 8 experiment profile");
        }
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
    unsigned fixed = 0;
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
    std::vector<unsigned> fixed_plan;
    std::vector<std::pair<unsigned,double>> fixed_scores;
    bool fixed_mode = false;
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
    unsigned suffix_cap;
    unsigned exact_prefix=0;
    std::vector<unsigned> actions;
    std::vector<unsigned> fixed_widths;
    // Cache only state-independent costs within one decision. Row indices
    // sharing a 64-token bucket must still match their exact position.
    struct suffix_cost {
        unsigned end=0;
        unsigned size=0;
        llama_rolling_plan::clocks service{};
        llama_rolling_plan::clocks lower{};
        bool matches(unsigned pos) const {return size && end-size==pos;}
    };
    std::vector<std::vector<suffix_cost>> cache;
    std::vector<unsigned> pending;
    unsigned origin=0;
    std::vector<unsigned> next_dcpp;
    result out;

    unsigned available(unsigned pos) const {
        return std::min(roll.b2_cap, (roll.stop_at.empty() ? roll.total : roll.stop_at[pos]) - pos);
    }

    unsigned width(unsigned pos, bool dcpp) {
        if (!dcpp) return std::min(suffix_cap,available(pos));
        unsigned & cache = next_dcpp[pos];
        if (!cache) {
            const unsigned history = roll.position.empty() ? pos : roll.position[pos];
            cache = predictor.width(history, std::min(suffix_cap,available(pos)), ctx);
        }
        return cache;
    }

    double tail(const node & n, bool dcpp, double cutoff=inf, std::vector<unsigned> * cuts=nullptr,
                unsigned fixed=0) {
        auto state = n.calendar;
        for (unsigned pos=n.pos; pos<roll.total;) {
            // The final rank's completion is monotone under append().
            if (state.free[2] > cutoff) return inf;
            const auto c = fixed ? std::min(fixed,available(pos)) : width(pos, dcpp);
            roll.append(state, pos, c, false);
            ++out.suffix_steps;
            if (cuts) cuts->push_back(c);
            pos+=c;
        }
        return state.free[2];
    }

    suffix_cost & lookup(size_t index,unsigned pos) {
        return cache[index][(pos-origin)/64];
    }

    // Reverse longest paths with host, Q and P waits removed. Every omitted
    // constraint is a nonnegative delay, so the result is a lower bound.
    void prepare_suffix(size_t index,unsigned pos) {
        pending.clear();
        while (pos<roll.total && !lookup(index,pos).matches(pos)) {
            pending.push_back(pos);
            pos+=std::min(fixed_widths[index],available(pos));
        }
        llama_rolling_plan::clocks future{};
        if (pos<roll.total) future=lookup(index,pos).lower;
        for (auto it=pending.rbegin();it!=pending.rend();++it) {
            auto & entry=lookup(index,*it);
            entry.size=pos-*it;
            entry.end=pos;
            pos=*it;
            for (int j=2;j>=0;--j) {
                entry.service[j]=roll.duration(j,pos,entry.size,false);
                const double downstream=j==2 ? 0. : roll.boundary_ms[j]+entry.lower[j+1];
                entry.lower[j]=entry.service[j]+std::max(future[j],downstream);
            }
            future=entry.lower;
        }
    }

    double fixed_finish(const node & n,size_t index,double cutoff) {
        if (!lookup(index,n.pos).matches(n.pos)) prepare_suffix(index,n.pos);
        auto state=n.calendar;
        for (unsigned pos=n.pos;pos<roll.total;) {
            auto & entry=lookup(index,pos);
            if (!entry.matches(pos)) prepare_suffix(index,pos);
            if (roll.dispatch_calendar) {
                for (unsigned j=0;j<3;++j) {
                    if (state.free[j]+entry.lower[j]>cutoff+1.e-5) return inf;
                }
            }
            roll.append(state,pos,entry.size,false,&entry.service);
            ++out.suffix_steps;
            pos=entry.end;
        }
        return state.free[2];
    }

    score evaluate(const node & n, double cutoff=inf) {
        if (mode == suffix::fixed_min) {
            if (n.pos==roll.total) return {n.calendar.free[2],false,0};
            score best;
            // The entire remaining batch follows a single nominal width.
            // The first listed width wins exact ties, including clipped tails.
            for (size_t i=0;i<fixed_widths.size();++i) {
                const double finish=fixed_finish(n,i,std::min(best.finish,cutoff));
                if (finish<best.finish) best={finish,false,fixed_widths[i]};
            }
            return best;
        }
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
        for (unsigned nominal:actions) {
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
        work.reserve(beam*actions.size());
        frontier.reserve(beam);
        // Stream every legal prefix through the same scorer, retaining only
        // its best eight continuations. No intermediate frontier is cut.
        if (exact_prefix) {
            work.clear();
            auto enumerate=[&](auto && self, const node & parent) -> void {
                children(parent,[&](node & child) {
                    if (child.depth<exact_prefix && child.pos<roll.total) {
                        self(self,child);
                        return;
                    }
                    child.value=evaluate(child);
                    keep(child);
                    if (child.pos==roll.total) return;
                    if (work.size()==beam) {
                        if (!preferred(child,work.front())) {++out.pruned;return;}
                        std::pop_heap(work.begin(),work.end(),preferred);
                        work.pop_back();
                        ++out.pruned;
                    }
                    work.push_back(child);
                    std::push_heap(work.begin(),work.end(),preferred);
                });
            };
            enumerate(enumerate,root);
            out.depth_best.push_back(out.best.value.finish);
            std::sort(work.begin(),work.end(),preferred);
            frontier.swap(work);
        }
        for (unsigned d=exact_prefix; d<depth && !frontier.empty(); ++d) {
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
            suffix ref, unsigned width, bool grid=true, const std::vector<unsigned> & widths={})
        : roll(p), predictor(frozen), ctx(context), beam(width), mode(ref), dense(grid),
          next_dcpp(ref==suffix::dcpp || ref==suffix::minimum ? roll.total+1 : 0) {
        if (ref==suffix::fixed_min) {
            for (auto c:widths) {
                c=std::min(c,roll.b2_cap);
                if (!c) throw std::runtime_error("Empty reference chunk");
                if (std::find(fixed_widths.begin(),fixed_widths.end(),c)==fixed_widths.end())
                    fixed_widths.push_back(c);
            }
            if (fixed_widths.empty()) throw std::runtime_error("No legal fixed reference");
            out.fixed_mode=true;
        }
        const char * rule=std::getenv("PHASE5_RULE");
        suffix_cap=rule && std::strstr(rule," ref1024") ? 1024u : roll.b2_cap;
        const char * sparse=rule ? std::strstr(rule," grid=") : nullptr;
        if (sparse) {
            unsigned size=0;
            if (std::sscanf(sparse," grid=%u exact=%u",&size,&exact_prefix)!=2 ||
                    (size!=19 && size!=23 && size!=31) || exact_prefix>3) {
                throw std::runtime_error("Invalid sparse grid or exact prefix");
            }
            for (unsigned c=128;c<=4096;c+=64) {
                const unsigned stride = c<=512 ? 64 : c<=1024 ? (size==19 ? 128 : 64) :
                                        c<=2048 ? (size==31 ? 128 : 256) : (size==31 ? 256 : 512);
                if (c%stride==0) actions.push_back(c);
            }
            std::reverse(actions.begin(),actions.end());
        } else {
            for (int c=int(roll.b2_cap);c>=(dense ? 128 : 256);c-=dense ? 64 : 256) actions.push_back(c);
        }
    }

    result search(unsigned pos, const llama_rolling_plan::resources & state, unsigned depth) {
        if (exact_prefix>depth) throw std::runtime_error("Exact prefix exceeds horizon");
        const auto cpu_begin=cpu_ns();
        const auto wall_begin=clock_type::now();
        origin=pos;
        if (mode==suffix::fixed_min) {
            cache.resize(fixed_widths.size());
            for (auto & table:cache) table.resize((roll.total-pos)/64+1);
        }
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
        if (mode==suffix::fixed_min) {
            if (out.best.pos<roll.total) {
                for (unsigned c:fixed_widths) {
                    auto * plan=c==out.best.value.fixed ? &out.fixed_plan : nullptr;
                    out.fixed_scores.emplace_back(c,tail(out.best,false,inf,plan,c));
                }
            }
        } else {
            if (next_dcpp.empty()) next_dcpp.resize(roll.total+1);
            out.max_finish=tail(out.best,false,inf,&out.max_plan);
            out.dcpp_finish=tail(out.best,true,inf,&out.dcpp_plan);
        }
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
    s << "{\"finish_ms\":" << r.best.value.finish;
    if (r.fixed_mode) {
        s << ",\"tail\":\"" << (r.best.value.fixed ? "fixed" : "drain")
          << "\",\"fixed_width\":" << r.best.value.fixed << ",\"fixed_ms\":{";
        bool first=true;
        for (auto [c,t]:r.fixed_scores) {
            if (!first) s << ',';
            first=false;
            s << '"' << c << "\":" << t;
        }
        s << '}';
    } else {
        s << ",\"max_ms\":" << r.max_finish << ",\"dcpp_ms\":" << r.dcpp_finish
          << ",\"tail\":\"" << (r.best.value.dcpp ? "dcpp" : "max") << '"';
    }
    s << ",\"nodes\":" << r.nodes << ",\"suffix_steps\":" << r.suffix_steps << ",\"pruned\":" << r.pruned
      << ",\"retained\":" << r.incumbent_kept << ",\"cpu_ns\":" << r.cpu << ",\"wall_ns\":" << r.wall;
    const auto print=[&](const char * name,const auto & v) {
        s << ",\"" << name << "\":[";
        bool first=true;
        for (auto x:v) { if (!first) s << ','; first=false; s << x; }
        s << ']';
    };
    print("explicit",std::vector<unsigned>(r.best.cuts.begin(),r.best.cuts.begin()+r.best.depth));
    if (r.fixed_mode) {
        print(r.best.value.fixed ? "fixed_suffix" : "drain_suffix",r.fixed_plan);
    } else {
        print("max_suffix",r.max_plan);
        print("dcpp_suffix",r.dcpp_plan);
    }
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
