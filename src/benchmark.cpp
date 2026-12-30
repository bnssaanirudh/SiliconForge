#include "benchmark.hpp"
#include "engine.hpp"
#include "parse.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace sf {
namespace {
using Clock=std::chrono::steady_clock;
struct Case{const char* name;Mode mode;Policy p;};
constexpr std::array<Case,6> cases={{{"forced_shallow",Mode::shallow,{}},{"forced_full",Mode::full,{}},{"auto_accept",Mode::adaptive,{0,1,1,2}},{"auto_deep_candidate",Mode::adaptive,{1,2,1,2}},{"auto_pre_reject",Mode::adaptive,{1,0,1,2}},{"auto_post_candidate",Mode::adaptive,{1,1,1,2}}}};
struct Record{std::size_t window,iteration,k;Result result;double ns;};
double measure(const Executor& e,const Window& w,const Case& c,Result& r){
    const auto start=Clock::now();r=e.run(w,c.mode,c.p);const auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
    if(!std::isfinite(ns)||ns<=0)throw std::runtime_error("non-positive or nonfinite timing sample");
    return ns;
}
std::size_t integer(const char* s,std::size_t min,std::size_t max){
    std::string v(s);if(v.empty()||v.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid benchmark integer");
    const auto n=std::stoull(v);if(n<min||n>max)throw std::runtime_error("benchmark integer out of bounds");return static_cast<std::size_t>(n);
}
std::vector<Window> workload(const char* path){
    bounded_file(path,workload_limit);std::ifstream in(path);auto magic=token(in),n=token(in);
    if(magic!="SFWORK1")throw std::runtime_error("invalid workload header");
    const auto count=integer(n.c_str(),1,512);
    std::vector<Window> v;v.reserve(count);
    for(std::size_t i=0;i<count;++i)v.push_back(read_window(in));
    require_end(in);return v;
}
long rss_kib(){
#ifdef __linux__
    std::ifstream in("/proc/self/status");std::string l;
    while(std::getline(in,l))if(l.rfind("VmRSS:",0)==0){try{return std::stol(l.substr(6));}catch(...){return -1;}}
#endif
    return -1;
}
long peak_rss_kib(){
#ifdef __linux__
    struct rusage u{};if(getrusage(RUSAGE_SELF,&u)==0)return u.ru_maxrss;
#endif
    return -1;
}
void nullable(long x){if(x<0)std::cout<<"null";else std::cout<<x;}
void trace_json(const Trace& t){
    std::cout<<",\"normalization_ns\":"<<t.normalization_ns<<",\"encoder_ns\":"<<t.encoder_ns<<",\"shallow_head_ns\":"<<t.shallow_head_ns<<",\"deep_ns\":"<<t.deep_ns<<",\"full_head_ns\":"<<t.full_head_ns<<",\"decision_ns\":"<<t.decision_ns<<",\"allocation_calls\":"<<t.allocation_calls<<",\"deallocation_calls\":"<<t.deallocation_calls<<",\"allocated_bytes\":"<<t.allocated_bytes<<",\"peak_live_bytes\":"<<t.peak_live_bytes<<",\"live_bytes\":"<<t.live_bytes;
}
}
int benchmark_main(int argc,char** argv){
    if(argc!=7)throw std::runtime_error("usage: siliconforge benchmark MODEL WORKLOAD WARMUP ITERATIONS TRIAL");
    const auto warm=integer(argv[4],1,100),iterations=integer(argv[5],1,100),trial=integer(argv[6],0,1000);
    const auto startup=rss_kib();const Executor ex(Model::load(argv[2]));const auto windows=workload(argv[3]);const auto initial=rss_kib();
    std::vector<Record> first,records;records.reserve(windows.size()*iterations*cases.size());
    std::array<double,128> timer{};
    for(auto& t:timer){auto a=Clock::now();auto b=Clock::now();t=std::chrono::duration<double,std::nano>(b-a).count();}
    std::sort(timer.begin(),timer.end());
    // First call per path (not a true independent cold process), then all warmups.
    for(std::size_t j=0;j<cases.size();++j){auto k=(j+trial)%cases.size();Result r;const auto ns=measure(ex,windows.front(),cases[k],r);first.push_back({0,0,k,r,ns});}
    for(std::size_t i=0;i<warm;++i)for(const auto& w:windows)for(const auto& c:cases)(void)ex.run(w,c.mode,c.p);
    // Rotate both window and path traversal. All inputs were parsed before timing; no writes in this loop.
    for(std::size_t i=0;i<iterations;++i)for(std::size_t j=0;j<windows.size();++j){
        const auto w=(j+i+trial)%windows.size();
        for(std::size_t h=0;h<cases.size();++h){
            const auto k=(h+i+j+trial)%cases.size();Result r;const auto ns=measure(ex,windows[w],cases[k],r);records.push_back({w,i,k,r,ns});
        }
    }
    const auto after=rss_kib();
    std::cout<<std::setprecision(12)<<"{\"type\":\"meta\",\"schema\":1,\"trial\":"<<trial<<",\"windows\":"<<windows.size()<<",\"warmup\":"<<warm<<",\"iterations\":"<<iterations<<",\"clock_period_ns\":"<<static_cast<double>(Clock::period::num)*1e9/Clock::period::den<<",\"timer_pair_median_ns\":"<<timer[timer.size()/2]<<",\"weight_bytes\":"<<ex.weight_bytes()<<",\"startup_rss_kib\":";nullable(startup);std::cout<<",\"loaded_rss_kib\":";nullable(initial);std::cout<<",\"post_measurement_rss_kib\":";nullable(after);std::cout<<",\"process_peak_rss_kib\":";nullable(peak_rss_kib());std::cout<<"}\n";
    auto emit=[&](const Record& r,const char* type){std::cout<<"{\"type\":\""<<type<<"\",\"trial\":"<<trial<<",\"case\":\""<<cases[r.k].name<<"\",\"window\":"<<r.window<<",\"iteration\":"<<r.iteration<<",\"route\":\""<<route_name(r.result.route)<<"\",\"reason\":\""<<reason_name(r.result.reason)<<"\",\"elapsed_ns\":"<<r.ns<<",\"label\":";if(r.result.accepted())std::cout<<r.result.label;else std::cout<<"null";std::cout<<"}\n";};
    for(const auto& r:first)emit(r,"first_path_call");
    for(const auto& r:records)emit(r,"sample");
    // Instrumentation is intentionally a separate pass; stage timing and scratch allocations do not pollute total timings.
    for(std::size_t j=0;j<windows.size();++j)for(const auto& c:cases){
        Trace t;const auto r=ex.run(windows[j],c.mode,c.p,&t);
        std::cout<<"{\"type\":\"trace\",\"trial\":"<<trial<<",\"case\":\""<<c.name<<"\",\"window\":"<<j<<",\"route\":\""<<route_name(r.route)<<"\",\"reason\":\""<<reason_name(r.reason)<<"\"";
        trace_json(t);std::cout<<"}\n";
    }
    return 0;
}
}
