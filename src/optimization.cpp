#include "optimized.hpp"
#include "parse.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif
namespace sf {
namespace {
using Clock=std::chrono::steady_clock;
struct Case{const char* name;Mode mode;Policy policy;};
constexpr std::array<Case,6> cases={{{"shallow",Mode::shallow,{}},{"full",Mode::full,{}},{"accept",Mode::adaptive,{0,1,1,2}},{"deep",Mode::adaptive,{1,2,1,2}},{"pre_reject",Mode::adaptive,{1,0,1,2}},{"post_reject",Mode::adaptive,{1,1,1,2}}}};
std::size_t integer(const char* s,std::size_t lo,std::size_t hi){
    std::string v(s);if(v.empty()||v.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid integer");
    auto n=std::stoull(v);if(n<lo||n>hi)throw std::runtime_error("integer bounds");return static_cast<std::size_t>(n);
}
std::vector<Window> workload(const char* file,std::size_t max){
    bounded_file(file,workload_limit);std::ifstream in(file);auto magic=token(in),n=token(in);if(magic!="SFWORK1")throw std::runtime_error("invalid workload");
    auto count=integer(n.c_str(),1,max);std::vector<Window> out;out.reserve(count);for(std::size_t i=0;i<count;++i)out.push_back(read_window(in));require_end(in);return out;
}
struct Variant {
    const char* name;
    std::unique_ptr<OptimizedExecutor> ex;
    std::unique_ptr<Workspace> ws;
};
std::vector<Variant> candidates(const char* model){
    std::vector<Variant> v;v.push_back({"reference",nullptr,nullptr});
    for(auto k:{Kernel::arena,Kernel::tuned,Kernel::time_major,Kernel::sse2,Kernel::avx2,Kernel::neon})if(kernel_available(k))v.push_back({kernel_name(k),std::make_unique<OptimizedExecutor>(Model::load(model),k),std::make_unique<Workspace>()});
    return v;
}
Result invoke(const Executor& ref,Variant& v,const Window& w,const Case& c,Trace* trace=nullptr){
    return v.ex?v.ex->run(w,c.mode,c.policy,*v.ws,trace):ref.run(w,c.mode,c.policy,trace);
}
double ns(Clock::time_point start){auto t=std::chrono::duration<double,std::nano>(Clock::now()-start).count();if(!std::isfinite(t)||t<=0)throw std::runtime_error("invalid timing");return t;}
void compare(const Result& a,const Result& b){
    if(a.route!=b.route||a.reason!=b.reason||a.label!=b.label||std::abs(a.confidence-b.confidence)>1e-7)throw std::runtime_error("route/label/confidence parity failed");
    for(std::size_t i=0;i<K;++i)if(std::abs(a.logits[i]-b.logits[i])>1e-6+1e-6*std::abs(a.logits[i]))throw std::runtime_error("logit parity failed");
}
void result_json(const Result& r){
    std::cout<<",\"route\":\""<<route_name(r.route)<<"\",\"reason\":\""<<reason_name(r.reason)<<"\",\"label\":";
    if(r.accepted())std::cout<<r.label;else std::cout<<"null";
    std::cout<<",\"confidence\":";if(r.accepted())std::cout<<r.confidence;else std::cout<<"null";
    std::cout<<",\"logits\":[";if(r.accepted())for(std::size_t i=0;i<K;++i)std::cout<<(i?",":"")<<r.logits[i];std::cout<<"]";
}
void trace_json(const Trace& t){
    std::cout<<",\"normalization_ns\":"<<t.normalization_ns<<",\"encoder_ns\":"<<t.encoder_ns<<",\"shallow_head_ns\":"<<t.shallow_head_ns<<",\"deep_ns\":"<<t.deep_ns<<",\"full_head_ns\":"<<t.full_head_ns<<",\"decision_ns\":"<<t.decision_ns<<",\"allocation_calls\":"<<t.allocation_calls<<",\"allocated_bytes\":"<<t.allocated_bytes<<",\"peak_live_bytes\":"<<t.peak_live_bytes;
}
long peak(){
#ifdef __linux__
    struct rusage u{};if(getrusage(RUSAGE_SELF,&u)==0)return u.ru_maxrss;
#endif
    return -1;
}
struct Sample{std::size_t v,w,c,i;double elapsed;};
}
int optimization_main(int argc,char** argv){
    std::cout<<std::setprecision(17);const std::string cmd(argv[1]);
    if(cmd=="opt-info"){
        if(argc!=2)throw std::runtime_error("usage: opt-info");
        std::cout<<"{\"workspace_bytes\":"<<Workspace::bytes<<",\"workspace_object_bytes\":"<<sizeof(Workspace)<<",\"alignment\":"<<alignof(Workspace)<<",\"kernels\":[";
        bool first=true;for(auto k:{Kernel::arena,Kernel::tuned,Kernel::time_major,Kernel::sse2,Kernel::avx2,Kernel::neon})if(kernel_available(k)){std::cout<<(first?"":",")<<"\""<<kernel_name(k)<<"\"";first=false;}
        std::cout<<"]}\n";return 0;
    }
    if(cmd=="opt-run"){
        if(argc!=6)throw std::runtime_error("usage: opt-run MODEL WINDOW KERNEL shallow|full|accept|deep|pre_reject|post_reject");
        const OptimizedExecutor ex(Model::load(argv[2]),parse_kernel(argv[4]));Workspace ws;
        for(const auto& c:cases)if(std::string(argv[5])==c.name){auto r=ex.run(load_window(argv[3]),c.mode,c.policy,ws);std::cout<<"{\"kernel\":\""<<kernel_name(ex.kernel())<<"\"";result_json(r);std::cout<<"}\n";return 0;}
        throw std::runtime_error("unknown case");
    }
    if(cmd=="opt-memory"){
        if(argc!=5)throw std::runtime_error("usage: opt-memory MODEL WORKLOAD KERNEL|reference");
        auto windows=workload(argv[3],512);const std::string name(argv[4]);Trace t;
        if(name=="reference"){const Executor ref(Model::load(argv[2]));for(const auto& w:windows)(void)ref.run(w,Mode::full,{},&t);}
        else{const OptimizedExecutor ex(Model::load(argv[2]),parse_kernel(name));Workspace ws;for(const auto& w:windows)(void)ex.run(w,Mode::full,{},ws,&t);}
        std::cout<<"{\"kernel\":\""<<name<<"\",\"process_peak_rss_kib\":"<<peak()<<",\"workspace_bytes\":"<<(name=="reference"?0:Workspace::bytes);
        trace_json(t);std::cout<<"}\n";return 0;
    }
    if(cmd=="opt-interop"){
        if(argc!=9)throw std::runtime_error("usage: opt-interop MODEL WORKLOAD KERNEL MODE BATCH WARMUP ITERATIONS");
        auto windows=workload(argv[3],512);std::string k(argv[4]),m(argv[5]);auto batch=integer(argv[6],1,512),warm=integer(argv[7],1,50),iters=integer(argv[8],1,100);
        if(windows.size()%batch||(m!="shallow"&&m!="full"))throw std::runtime_error("invalid matched workload");
        auto mode=m=="shallow"?Mode::shallow:Mode::full;auto start=Clock::now();
        std::unique_ptr<Executor> ref;std::unique_ptr<OptimizedExecutor> opt;Workspace ws;
        if(k=="reference")ref=std::make_unique<Executor>(Model::load(argv[2]));else opt=std::make_unique<OptimizedExecutor>(Model::load(argv[2]),parse_kernel(k));
        auto load_ns=ns(start);std::vector<Result> out(batch);std::vector<double> times;double checksum=0;
        for(std::size_t pass=0;pass<warm+iters;++pass)for(std::size_t i=0;i<windows.size();i+=batch){
            auto t=Clock::now();
            for(std::size_t j=0;j<batch;++j)out[j]=ref?ref->run(windows[i+j],mode):opt->run(windows[i+j],mode,{},ws);
            auto elapsed=ns(t);if(pass>=warm)times.push_back(elapsed);
            for(const auto& x:out)checksum+=x.confidence+x.label;
        }
        std::cout<<"{\"load_ns\":"<<load_ns<<",\"peak_rss_kib\":"<<peak()<<",\"checksum\":"<<checksum<<",\"samples_ns\":[";
        for(std::size_t i=0;i<times.size();++i)std::cout<<(i?",":"")<<times[i];
        std::cout<<"]}\n";return 0;
    }
    if(cmd=="opt-parity"){
        if(argc!=4)throw std::runtime_error("usage: opt-parity MODEL WORKLOAD");
        const Executor ref(Model::load(argv[2]));auto v=candidates(argv[2]);auto windows=workload(argv[3],4096);
        for(std::size_t i=0;i<windows.size();++i)for(std::size_t c=0;c<2;++c){
            auto a=ref.run(windows[i],cases[c].mode);for(auto& k:v){
                auto b=invoke(ref,k,windows[i],cases[c]);compare(a,b);
                std::cout<<"{\"window\":"<<i<<",\"case\":\""<<cases[c].name<<"\",\"kernel\":\""<<k.name<<"\"";result_json(b);std::cout<<"}\n";
            }
        }
        return 0;
    }
    if(argc!=7)throw std::runtime_error("usage: opt-benchmark MODEL WORKLOAD WARMUP ITERATIONS TRIAL");
    auto warm=integer(argv[4],1,20),iters=integer(argv[5],1,50),trial=integer(argv[6],0,1000);
    const Executor ref(Model::load(argv[2]));auto v=candidates(argv[2]);const auto windows=workload(argv[3],512);
    std::cout<<"{\"type\":\"meta\",\"trial\":"<<trial<<",\"windows\":"<<windows.size()<<",\"warmup\":"<<warm<<",\"iterations\":"<<iters<<",\"weight_bytes\":"<<ref.weight_bytes()<<",\"workspace_bytes\":"<<Workspace::bytes<<",\"workspace_object_bytes\":"<<sizeof(Workspace)<<",\"kernels\":[";
    for(std::size_t i=0;i<v.size();++i)std::cout<<(i?",":"")<<"\""<<v[i].name<<"\"";
    std::cout<<"]}\n";
    // First-call proxy before warmup; same process, not independently cold caches.
    for(auto& k:v)for(std::size_t c=0;c<2;++c){auto start=Clock::now();auto r=invoke(ref,k,windows.front(),cases[c]);auto t=ns(start);std::cout<<"{\"type\":\"first\",\"trial\":"<<trial<<",\"kernel\":\""<<k.name<<"\",\"case\":\""<<cases[c].name<<"\",\"elapsed_ns\":"<<t;result_json(r);std::cout<<"}\n";}
    for(std::size_t n=0;n<warm;++n)for(const auto& w:windows)for(auto& k:v)for(const auto& c:cases)(void)invoke(ref,k,w,c);
    std::vector<std::array<Result,cases.size()>> expected(windows.size());
    for(std::size_t w=0;w<windows.size();++w)for(std::size_t c=0;c<cases.size();++c)expected[w][c]=ref.run(windows[w],cases[c].mode,cases[c].policy);
    std::vector<Sample> timings;timings.reserve(windows.size()*iters*v.size()*cases.size());
    for(std::size_t i=0;i<iters;++i)for(std::size_t j=0;j<windows.size();++j){
        auto w=(j+i+trial)%windows.size();
        for(std::size_t cc=0;cc<cases.size();++cc){
            auto c=(cc+j+i+trial)%cases.size();
            // Expected results precomputed outside all timed calls.
            for(std::size_t h=0;h<v.size();++h){auto k=(h+j+i+trial+c)%v.size();auto start=Clock::now();auto r=invoke(ref,v[k],windows[w],cases[c]);auto elapsed=ns(start);compare(expected[w][c],r);timings.push_back({k,w,c,i,elapsed});}
        }
    }
    for(const auto& s:timings)std::cout<<"{\"type\":\"sample\",\"trial\":"<<trial<<",\"kernel\":\""<<v[s.v].name<<"\",\"window\":"<<s.w<<",\"case\":\""<<cases[s.c].name<<"\",\"iteration\":"<<s.i<<",\"elapsed_ns\":"<<s.elapsed<<"}\n";
    for(auto& k:v)for(std::size_t j=0;j<std::min<std::size_t>(windows.size(),12);++j)for(const auto& c:cases){
        Trace t;auto r=invoke(ref,k,windows[j],c,&t);
        std::cout<<"{\"type\":\"trace\",\"trial\":"<<trial<<",\"kernel\":\""<<k.name<<"\",\"case\":\""<<c.name<<"\",\"window\":"<<j;trace_json(t);result_json(r);std::cout<<"}\n";
    }
    // Identical versus varied warm workload proxy, aligned/unaligned kernel input safety
    // covered separately by native tests. No hardware cache counters claimed.
    for(auto& k:v)for(bool varied:{false,true}){
        std::vector<double> times;times.reserve(32);
        for(std::size_t i=0;i<32;++i){auto start=Clock::now();auto r=invoke(ref,k,windows[varied?i%windows.size():0],cases[1]);times.push_back(ns(start));if(!r.accepted())throw std::runtime_error("unexpected rejection");}
        for(std::size_t i=0;i<times.size();++i)std::cout<<"{\"type\":\"locality\",\"trial\":"<<trial<<",\"kernel\":\""<<k.name<<"\",\"varied\":"<<(varied?"true":"false")<<",\"iteration\":"<<i<<",\"elapsed_ns\":"<<times[i]<<"}\n";
    }
    // Actual microkernel alignment experiment, same products and synthetic values.
    for(auto& k:v)if(k.ex){
        alignas(64) std::array<float,C*T+16> input;input.fill(.125f);
        alignas(64) std::array<float,H*T+16> output{};
        std::array<float,H*C*3> weights;weights.fill(.025f);
        std::array<float,H> bias;bias.fill(.25f);
        std::array<std::array<double,32>,2> elapsed{};
        for(std::size_t i=0;i<32;++i)for(std::size_t j=0;j<2;++j){
            auto offset=(j+i+trial)%2;auto start=Clock::now();
            micro::convolution(k.ex->kernel(),input.data()+offset,weights.data(),bias.data(),output.data()+offset,C,H);
            elapsed[offset][i]=ns(start);
            if(!std::isfinite(output[offset]))throw std::runtime_error("invalid alignment probe");
        }
        for(std::size_t offset=0;offset<2;++offset)for(std::size_t i=0;i<32;++i)
            std::cout<<"{\"type\":\"alignment\",\"trial\":"<<trial<<",\"kernel\":\""<<k.name<<"\",\"offset_floats\":"<<offset<<",\"iteration\":"<<i<<",\"elapsed_ns\":"<<elapsed[offset][i]<<"}\n";
    }
    // Batches include worker creation/join and result allocation, unlike warmed single-call measurements.
    for(auto& k:v)if(k.ex)for(auto size:{8u,32u,96u})if(size<=windows.size())for(auto workers:{1u,2u,4u})for(bool mixed:{false,true}){
        std::vector<BatchItem> batch;batch.reserve(size);std::vector<Result> expected;
        for(std::size_t i=0;i<size;++i){const auto& c=cases[mixed?(i+trial)%cases.size():1];batch.push_back({windows[i],c.mode,c.policy});expected.push_back(ref.run(windows[i],c.mode,c.policy));}
        for(std::size_t j=0;j<5;++j){auto start=Clock::now();auto result=k.ex->batch(batch,workers);auto elapsed=ns(start);for(std::size_t i=0;i<size;++i)compare(expected[i],result[i]);
            std::cout<<"{\"type\":\"batch\",\"trial\":"<<trial<<",\"kernel\":\""<<k.name<<"\",\"size\":"<<size<<",\"workers\":"<<workers<<",\"mixed\":"<<(mixed?"true":"false")<<",\"iteration\":"<<j<<",\"elapsed_ns\":"<<elapsed<<"}\n";}
    }
    std::cout<<"{\"type\":\"memory\",\"trial\":"<<trial<<",\"process_peak_rss_kib\":"<<peak()<<"}\n";
    return 0;
}
}
