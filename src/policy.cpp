#include "policy.hpp"
#include "engine.hpp"
#include "parse.hpp"
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sf {
namespace {
using Clock=std::chrono::steady_clock;
std::string sha(std::istream& in){
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!ctx||EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)throw std::runtime_error("SHA256 init failed");
    std::array<char,8192> buf{};
    while(in){in.read(buf.data(),buf.size());if(in.gcount()&&EVP_DigestUpdate(ctx.get(),buf.data(),static_cast<std::size_t>(in.gcount()))!=1)throw std::runtime_error("SHA256 update failed");}
    if(in.bad())throw std::runtime_error("SHA256 read failed");
    unsigned char out[EVP_MAX_MD_SIZE];unsigned n=0;
    if(EVP_DigestFinal_ex(ctx.get(),out,&n)!=1||n!=32)throw std::runtime_error("SHA256 final failed");
    std::ostringstream s;s<<std::hex<<std::setfill('0');for(unsigned i=0;i<n;++i)s<<std::setw(2)<<static_cast<unsigned>(out[i]);return s.str();
}
std::string file_sha(const std::string& path){bounded_file(path,64*1024*1024);std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("cannot identify file");return sha(in);}
std::string line(const char* path){std::ifstream in(path);std::string s;std::getline(in,s);return s;}
std::string field(const char* path,const std::string& prefix){std::ifstream in(path);std::string s;while(std::getline(in,s))if(s.rfind(prefix,0)==0)return s;return "";}
struct Identity {std::string model,host,binary;};
Identity identity(const char* model){
    bounded_file(model,model_limit);auto boot=line("/proc/sys/kernel/random/boot_id");
    auto cpu=field("/proc/cpuinfo","model name");
    auto affinity=field("/proc/self/status","Cpus_allowed_list:");
    if(boot.empty()||affinity.empty())throw std::runtime_error("host identity unavailable; measured profile disabled");
    std::istringstream stream(boot+"\n"+cpu+"\n"+affinity+"\n"+line("/sys/fs/cgroup/cpu.max")+"\n"+line("/sys/fs/cgroup/cpuset.cpus.effective"));
    return {file_sha(model),sha(stream),file_sha("/proc/self/exe")};
}
double number(std::string_view s,double min,double max){
    double d=decimal<double>(s);
    if(d<min||d>max)throw std::runtime_error("invalid numeric option");
    return d;
}
std::size_t integer(const std::string& s,std::size_t max){if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("invalid integer");auto n=std::stoull(s);if(n==0||n>max)throw std::runtime_error("invalid integer bounds");return static_cast<std::size_t>(n);}
struct Profile {std::string digest;double shallow_ns,full_ns,increment_ns;};
Profile load_profile(const char* path,const Identity& id){
    // Read once, hash exactly the bytes parsed. Reject missing, extra, oversized and stale profiles.
    std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("cost profile unavailable");
    std::string data;char c;while(in.get(c)){if(data.size()>=4096)throw std::runtime_error("cost profile too large");data.push_back(c);}
    std::istringstream s(data),hashinput(data);
    std::string magic,model,host,binary,units,ctime,ttl,a,b,d;
    if(!(s>>magic>>model>>host>>binary>>units>>ctime>>ttl>>a>>b>>d)||magic!="SFCOST1"||units!="ns")throw std::runtime_error("invalid cost profile format");
    require_end(s);
    if(model!=id.model||host!=id.host||binary!=id.binary)throw std::runtime_error("cost profile identity mismatch");
    const double created=number(ctime,0,1e11),valid=number(ttl,1,86400);
    const auto now=std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    if(now<created||now-created>valid)throw std::runtime_error("stale or future cost profile");
    double shallow=number(a,1,1e10),full=number(b,shallow,1e10),inc=number(d,1,full);
    return {sha(hashinput),shallow,full,inc};
}
std::vector<Window> workload(const char* file){
    bounded_file(file,workload_limit);std::ifstream in(file);auto magic=token(in),n=token(in);if(magic!="SFWORK1")throw std::runtime_error("invalid workload");
    std::vector<Window> windows;auto count=integer(n,4096);windows.reserve(count);
    for(std::size_t i=0;i<count;++i)windows.push_back(read_window(in));
    require_end(in);return windows;
}
double timed(const Executor& ex,const Window& w,Mode m,Policy p,Result& r){
    auto start=Clock::now();r=ex.run(w,m,p);double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
    if(!std::isfinite(ns)||ns<=0)throw std::runtime_error("invalid probe timing");
    return ns;
}
void logits(const Result& r){std::cout<<"[";if(r.accepted())for(std::size_t i=0;i<K;++i)std::cout<<(i?",":"")<<r.logits[i];std::cout<<"]";}
void emit(const Result& r,const DeadlineInfo& d,const std::string& digest,std::size_t index){
    std::cout<<"{\"window\":"<<index<<",\"profile_sha256\":\""<<digest<<"\",\"route\":\""<<route_name(r.route)<<"\",\"reason\":\""<<reason_name(r.reason)<<"\",\"attempted_route\":\""<<route_name(d.attempted_route)<<"\",\"label\":";
    if(r.accepted())std::cout<<r.label;else std::cout<<"null";
    std::cout<<",\"confidence\":";if(r.accepted())std::cout<<r.confidence;else std::cout<<"null";
    std::cout<<",\"logits\":";logits(r);
    std::cout<<",\"elapsed_ns\":"<<d.elapsed_ns<<",\"post_shallow_ns\":"<<d.post_shallow_ns<<",\"remaining_ns\":"<<d.remaining_ns
             <<",\"compute_attempted\":"<<(d.compute_attempted?"true":"false")<<",\"deadline_miss\":"<<(d.deadline_miss?"true":"false")<<",\"shallow_confidence\":";
    if(d.shallow_evaluated)std::cout<<d.shallow_confidence;else std::cout<<"null";
    std::cout<<"}\n";
}
}
int policy_main(int argc,char** argv){
    const std::string cmd(argv[1]);std::cout<<std::setprecision(17);
    if(cmd=="profile-id"){
        if(argc!=3)throw std::runtime_error("usage: siliconforge profile-id MODEL");
        auto id=identity(argv[2]);std::cout<<"{\"model_sha256\":\""<<id.model<<"\",\"host_sha256\":\""<<id.host<<"\",\"binary_sha256\":\""<<id.binary<<"\"}\n";return 0;
    }
    if(cmd=="policy-inspect"){
        if(argc!=4)throw std::runtime_error("usage: siliconforge policy-inspect MODEL PROFILE");
        (void)Model::load(argv[2]);
        const auto id=identity(argv[2]);const auto p=load_profile(argv[3],id);
        std::cout<<"{\"valid\":true,\"profile_sha256\":\""<<p.digest<<"\",\"model_sha256\":\""<<id.model<<"\",\"host_sha256\":\""<<id.host<<"\",\"binary_sha256\":\""<<id.binary<<"\",\"shallow_ns\":"<<p.shallow_ns<<",\"full_ns\":"<<p.full_ns<<",\"deep_increment_ns\":"<<p.increment_ns<<"}\n";return 0;
    }
    if(cmd=="policy-probe"){
        if(argc!=6)throw std::runtime_error("usage: siliconforge policy-probe MODEL WORKLOAD TEMPERATURE REPEATS");
        const Executor ex(Model::load(argv[2]));const auto windows=workload(argv[3]);
        const auto temperature=number(argv[4],.05,20);const auto n=integer(argv[5],30);
        Policy p;p.temperature=temperature;
        for(const auto& w:windows){(void)ex.run(w,Mode::shallow,p);(void)ex.run(w,Mode::conditional_full_diagnostic,p);}
        for(std::size_t i=0;i<windows.size();++i){
            Result s,f;std::vector<double> st,ft,forced;st.reserve(n);ft.reserve(n);forced.reserve(n);
            for(std::size_t j=0;j<n;++j){
                if((i+j)%2){ft.push_back(timed(ex,windows[i],Mode::conditional_full_diagnostic,p,f));st.push_back(timed(ex,windows[i],Mode::shallow,p,s));}
                else{st.push_back(timed(ex,windows[i],Mode::shallow,p,s));ft.push_back(timed(ex,windows[i],Mode::conditional_full_diagnostic,p,f));}
                Result ff;forced.push_back(timed(ex,windows[i],Mode::full,p,ff));
                if(ff.logits!=f.logits)throw std::runtime_error("conditional/forced parity failed");
            }
            Trace t;(void)ex.run(windows[i],Mode::conditional_full_diagnostic,p,&t);
            std::cout<<"{\"window\":"<<i<<",\"shallow_logits\":";logits(s);std::cout<<",\"full_logits\":";logits(f);
            std::cout<<",\"shallow_ns\":[";for(std::size_t j=0;j<n;++j)std::cout<<(j?",":"")<<st[j];
            std::cout<<"],\"conditional_full_ns\":[";for(std::size_t j=0;j<n;++j)std::cout<<(j?",":"")<<ft[j];
            std::cout<<"],\"forced_full_ns\":[";for(std::size_t j=0;j<n;++j)std::cout<<(j?",":"")<<forced[j];
            std::cout<<"],\"shared_ns\":"<<t.normalization_ns+t.encoder_ns<<",\"shallow_head_ns\":"<<t.shallow_head_ns
                     <<",\"deep_increment_ns\":"<<t.deep_ns+t.full_head_ns+t.decision_ns<<"}\n";
        }
        return 0;
    }
    if(argc!=8)throw std::runtime_error("usage: siliconforge policy|policy-batch MODEL WINDOW_OR_WORKLOAD PROFILE THRESHOLD BUDGET_MS TEMPERATURE");
    auto threshold=number(argv[5],0,1),budget=number(argv[6],0,10000),temperature=number(argv[7],.05,20);
    const Executor ex(Model::load(argv[2]));
    auto windows=cmd=="policy"?std::vector<Window>{load_window(argv[3])}:workload(argv[3]);
    if(std::string(argv[4])=="-"){
        Result r;r.reason=Reason::cost_profile_unavailable;for(std::size_t i=0;i<windows.size();++i)emit(r,DeadlineInfo{},"",i);
        return 0;
    }
    const auto profile=load_profile(argv[4],identity(argv[2]));
    const Policy p{threshold,budget,profile.shallow_ns/1e6,profile.full_ns/1e6,temperature};
    if(cmd=="policy-batch"&&!windows.empty()){(void)ex.run(windows.front(),Mode::shallow,p);(void)ex.run(windows.front(),Mode::conditional_full_diagnostic,p);}
    // Keep output serialization outside the timed per-window executor calls.
    std::vector<Result> results;std::vector<DeadlineInfo> traces(windows.size());results.reserve(windows.size());
    for(std::size_t i=0;i<windows.size();++i)results.push_back(ex.run_profiled(windows[i],p,profile.increment_ns,traces[i]));
    for(std::size_t i=0;i<windows.size();++i)emit(results[i],traces[i],profile.digest,i);
    return 0;
}
}
