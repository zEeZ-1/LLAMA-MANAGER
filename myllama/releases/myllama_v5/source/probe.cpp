#include "arg.h"
#include "common.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    common_init();
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) return 2;
    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params, true);
    auto *model = init->model();
    if (!model) return 3;
    auto *vocab = llama_model_get_vocab(model);
    llama_context_ptr ctx;
    std::cout << "@@READY" << std::endl;
    std::string line;
    while (std::getline(std::cin,line)) {
        std::istringstream input(line);
        std::string op;
        input >> op;
        if (op=="QUIT") break;
        if (op=="UNIFIED") {
            std::string mode; unsigned slots;
            if (!(input>>mode>>slots) || (mode!="off" && mode!="window" && mode!="rolling" && mode!="auto")) return 17;
            if (mode=="off") {unsetenv("MYLLAMA_UNIFIED_MODE");}
            else {setenv("MYLLAMA_UNIFIED_MODE",mode.c_str(),1);}
            setenv("MYLLAMA_UNIFIED_P",std::to_string(slots).c_str(),1);
            std::cout<<"@@UNIFIED"<<std::endl; continue;
        }
        if (op=="WATER") {
            std::string mode;
            input >> mode;
            if (mode!="fixed" && mode!="dynamic" && mode!="general" && mode!="general-fixed" && mode!="general-small" && mode!="layout") return 17;
            unsetenv("MYLLAMA_ROLL_ADAPT_WATER");
            unsetenv("MYLLAMA_PREFILL_GENERAL");
            unsetenv("MYLLAMA_PREFILL_SMALL_PROFILE");
            unsetenv("MYLLAMA_ROLL_SHAPE_WATER");
            if (mode=="layout") setenv("MYLLAMA_ROLL_SHAPE_WATER","1",1);
            if (mode=="general-small") {
                const char * file=getenv("MYLLAMA_PROBE_SMALL_FILE");
                if (!file) return 17;
                setenv("MYLLAMA_PREFILL_SMALL_PROFILE",file,1);
            }
            if (mode=="general" || mode=="dynamic" || mode=="general-small" || mode=="layout") setenv("MYLLAMA_ROLL_ADAPT_WATER","1",1);
            if (mode=="general" || mode=="general-fixed" || mode=="general-small") setenv("MYLLAMA_PREFILL_GENERAL","1",1);
            std::cout<<"@@WATER"<<std::endl;
            continue;
        }
        if (op=="ROLL") {
            std::string kind,file;
            unsigned horizon,water;
            if (!(input>>kind>>file>>horizon>>water)) return 17;
            unsetenv("MYLLAMA_ROLL_PROFILE"); unsetenv("MYLLAMA_ROLL_SAMPLE"); unsetenv("MYLLAMA_ROLL_CONTROL");
            unsetenv("MYLLAMA_ROLL_EXEC_POLICY");
            unsetenv("MYLLAMA_ROLL_ORDERED");
            unsetenv("MYLLAMA_ROLL_NATIVE_REFERENCE");
            unsetenv("MYLLAMA_ROLL_NATIVE_COPIES");unsetenv("MYLLAMA_ROLL_MAIN_ORDERED");
            if (kind!="off") {
                if (kind!="adaptive" && kind!="moe" && kind!="generic" && kind!="blind" && kind!="ordered" && kind!="reference" &&
                    kind!="copies" && kind!="main" && kind!="main-copies") return 17;
                setenv("MYLLAMA_ROLL_PROFILE",file.c_str(),1);
                if (kind=="adaptive") {
                    const char * policy=getenv("MYLLAMA_PROBE_EXEC_POLICY");
                    if (!policy) return 17;
                    setenv("MYLLAMA_ROLL_EXEC_POLICY",policy,1);
                }
                setenv("MYLLAMA_ROLL_H",std::to_string(horizon).c_str(),1);
                setenv("MYLLAMA_ROLL_Q",std::to_string(water).c_str(),1);
                if (kind=="blind" || kind=="moe") setenv("MYLLAMA_ROLL_SAMPLE","1",1);
                if (kind=="ordered" || kind=="copies" || kind=="main" || kind=="main-copies") setenv("MYLLAMA_ROLL_ORDERED","1",1);
                if (kind=="copies" || kind=="main-copies") setenv("MYLLAMA_ROLL_NATIVE_COPIES","1",1);
                if (kind=="main" || kind=="main-copies") setenv("MYLLAMA_ROLL_MAIN_ORDERED","1",1);
                if (kind=="reference") setenv("MYLLAMA_ROLL_NATIVE_REFERENCE","1",1);
                if (kind=="moe") setenv("MYLLAMA_ROLL_CONTROL","1",1);
            }
            std::cout<<"@@ROLL"<<std::endl;
        } else if (op=="MODE") {
            std::string mode, spec;
            input >> mode >> spec;
            for (auto key : {"MYLLAMA_V4_PROFILE","MYLLAMA_V4_REPLAY","MYLLAMA_V4_FEEDBACK","MYLLAMA_V4_SAMPLE","MYLLAMA_V4_ROUTE_CONTROL","GGML_PIPELINE_SERIAL"}) unsetenv(key);
            if (mode=="replay" || mode=="serial" || mode=="sample-replay") setenv("MYLLAMA_V4_REPLAY",spec.c_str(),1);
            if (mode=="serial" || mode=="dp-serial") setenv("GGML_PIPELINE_SERIAL","1",1);
            if (mode=="dp" || mode=="dp-serial" || mode=="online" || mode=="route" || mode=="sample-blind") setenv("MYLLAMA_V4_PROFILE",spec.c_str(),1);
            if (mode=="online") setenv("MYLLAMA_V4_FEEDBACK","1",1);
            if (mode=="route" || mode=="sample-blind" || mode=="sample-replay") setenv("MYLLAMA_V4_SAMPLE","1",1);
            if (mode=="route") setenv("MYLLAMA_V4_ROUTE_CONTROL","1",1);
            std::cout<<"@@MODE"<<std::endl;
        } else if (op=="WINDOW") {
            unsigned width=0;
            input>>width;
            if (!ctx || !llama_set_rpc_prefill_window(ctx.get(),width)) return 16;
            std::cout<<"@@WINDOW "<<width<<std::endl;
        } else if (op=="CTX") {
            unsigned size,batch,ubatch;
            input >> size >> batch >> ubatch;
            unsigned streams=1;
            input >> streams;
            ctx.reset();
            auto cp=common_context_params_to_llama(params);
            cp.n_ctx=size; cp.n_batch=batch; cp.n_ubatch=ubatch; cp.n_seq_max=streams; cp.n_rs_seq=0; cp.n_outputs_max=streams; cp.n_outputs_max_per_seq=1;
            ctx.reset(llama_init_from_model(model,cp));
            if (!ctx) { std::cout << "@@FAIL init" << std::endl; continue; }
            if (!llama_set_rpc_prefill_window(ctx.get(),5)) return 5;
            std::cout<<"@@CTX "<<llama_n_ctx_seq(ctx.get())<<" "<<llama_n_batch(ctx.get())<<" "<<llama_n_ubatch(ctx.get())<<std::endl;
        } else if (op=="MIX") {
            std::string path,dump;
            int separate;
            input>>path>>dump>>separate;
            std::ifstream src(path,std::ios::binary);
            std::vector<llama_token> ids(1025);
            if (!src.read(reinterpret_cast<char *>(ids.data()),ids.size()*sizeof(llama_token))) return 18;
            std::ofstream dst(dump,std::ios::binary);
            auto mem=llama_get_memory(ctx.get());
            llama_memory_clear(mem,true);
            llama_synchronize(ctx.get());
            auto step=[&](const std::vector<llama_token> & toks,const std::vector<int> & seqs,
                    const std::vector<int> & pos,const std::vector<int> & outputs,bool save) {
                auto b=llama_batch_init(toks.size(),0,1);
                b.n_tokens=toks.size();
                for (int i=0;i<b.n_tokens;++i) {
                    b.token[i]=toks[i];b.pos[i]=pos[i];b.n_seq_id[i]=1;
                    b.seq_id[i][0]=seqs[i];b.logits[i]=std::find(outputs.begin(),outputs.end(),i)!=outputs.end();
                }
                int rc=llama_decode(ctx.get(),b);
                llama_batch_free(b);
                if (rc) return false;
                llama_synchronize(ctx.get());
                if (save) for (int i:outputs) {
                    auto row=llama_get_logits_ith(ctx.get(),i);
                    if (!row) return false;
                    dst.write(reinterpret_cast<char *>(row),llama_vocab_n_tokens(vocab)*sizeof(float));
                }
                return bool(dst);
            };
            if (!step({271},{1},{0},{0},false)) return 18;
            {
                std::ofstream warm(dump+".warm",std::ios::binary);
                const float * row=llama_get_logits_ith(ctx.get(),0);
                if (!row || !warm.write(reinterpret_cast<const char *>(row),llama_vocab_n_tokens(vocab)*sizeof(float))) return 18;
            }
            if (separate) {
                if (!step({ids[0]},{1},{1},{0},true)) return 18;
                std::string split="512,512",field;
                input>>split;
                std::istringstream cuts(split);
                int p=0;
                while (std::getline(cuts,field,',')) {
                    const int c=std::stoi(field);
                    if (c<=0 || c>1024-p) return 18;
                    std::vector<int> pos(c);
                    for (int j=0;j<c;++j) pos[j]=p+j;
                    const bool last=p+c==1024;
                    if (!step(std::vector<llama_token>(ids.begin()+p+1,ids.begin()+p+c+1),std::vector<int>(c,0),pos,
                            last?std::vector<int>{c-1}:std::vector<int>{},last)) return 18;
                    p+=c;
                }
                if (p!=1024) return 18;
            } else {
                std::vector<int> seq(1025,0),pos(1025);
                seq[0]=1;pos[0]=1;
                for (int i=1;i<1025;++i) pos[i]=i-1;
                if (!step(ids,seq,pos,{0,1024},true)) return 18;
            }
            if (llama_memory_seq_pos_max(mem,0)!=1023 || llama_memory_seq_pos_max(mem,1)!=1 ||
                !step({198},{0},{1024},{0},true) || !step({198},{1},{2},{0},true)) return 18;
            std::cout<<"@@MIX"<<std::endl;
        } else if (op=="RUN" || op=="ONE") {
            std::string path;
            input >> path;
            std::vector<size_t> individual;
            if (op=="ONE") {
                std::string sizes,field;
                input>>sizes;
                std::istringstream values(sizes);
                while (std::getline(values,field,',')) individual.push_back(std::stoul(field));
            }
            std::ifstream stream(path,std::ios::binary|std::ios::ate);
            if (!ctx || !stream) return 6;
            std::vector<llama_token> tokens(size_t(stream.tellg())/sizeof(llama_token));
            stream.seekg(0);
            stream.read(reinterpret_cast<char*>(tokens.data()),tokens.size()*sizeof(llama_token));
            if (tokens.empty() || tokens.size()>llama_n_ctx_seq(ctx.get())) return 7;
            auto *memory=llama_get_memory(ctx.get());
            llama_memory_clear(memory,true);
            llama_synchronize(ctx.get());
            auto start=Clock::now();
            int rc=0;
            double batch_ms=0, process_ms=0;
            const size_t logical=llama_n_batch(ctx.get());
            size_t segment=0;
            for (size_t pos=0;pos<tokens.size();) {
                size_t count=individual.empty()?std::min(logical,tokens.size()-pos):individual.at(segment++);
                if (!count || count>logical || count>tokens.size()-pos) return 19;
                auto init_at = Clock::now();
                auto batch=common_batch_get_one(ctx.get(),tokens.data()+pos,count);
                if (pos+count<tokens.size()) batch.set_output(count-1,false);
                auto ready_at = Clock::now();
                rc=llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get());
                batch_ms += std::chrono::duration<double, std::milli>(ready_at-init_at).count();
                process_ms += std::chrono::duration<double, std::milli>(Clock::now()-ready_at).count();
                if (rc) break;
                pos+=count;
            }
            llama_synchronize(ctx.get());
            double seconds=std::chrono::duration<double>(Clock::now()-start).count();
            std::cerr<<"v4 probe: batch_ms="<<batch_ms<<" process_ms="<<process_ms
                     <<" remainder_ms="<<(1000*seconds-batch_ms-process_ms)<<std::endl;
            if (rc!=0) { std::cout<<"@@FAIL decode "<<rc<<std::endl; continue; }
            const float *logits=llama_get_logits_ith(ctx.get(),-1);
            if (!logits || llama_memory_seq_pos_max(memory,0)!=llama_pos(tokens.size()-1)) return 8;
            auto end=logits+llama_vocab_n_tokens(vocab);
            auto top=std::max_element(logits,end);
            if (!std::isfinite(*top)) return 9;
            const int top_id = int(top-logits);
            std::string output;
            if (input >> output) {
                std::ofstream file(output, std::ios::binary);
                if (!file) return 11;
                for (int i=0; i<3; ++i) {
                    if (!std::all_of(logits, logits+llama_vocab_n_tokens(vocab), [](float v){return std::isfinite(v);})) return 12;
                    file.write(reinterpret_cast<const char*>(logits),llama_vocab_n_tokens(vocab)*sizeof(float));
                    if (i==2) break;
                    llama_token forced = i==0 ? 271 : 198;
                    auto b = common_batch_get_one(ctx.get(), &forced, 1);
                    if (llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,b.get()) != 0) return 13;
                    llama_synchronize(ctx.get());
                    logits=llama_get_logits_ith(ctx.get(),-1);
                    if (llama_memory_seq_pos_max(memory,0)!=llama_pos(tokens.size()+i)) return 14;
                }
                if (!file) return 15;
            }
            std::cout.precision(12);
            std::cout<<"@@RUN "<<tokens.size()<<" "<<seconds<<" "<<top_id<<std::endl;
        } else return 10;
    }
    return 0;
}
