#include "engine.hpp"
#include "binary_model.hpp"
#include "parse.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace sf {
namespace {
using Clock=std::chrono::steady_clock;
using V=std::vector<float>;
template<class T> struct CountAlloc {
    using value_type=T;
    Trace* trace=nullptr;
    explicit CountAlloc(Trace* t=nullptr) noexcept:trace(t){}
    template<class U> CountAlloc(const CountAlloc<U>& other) noexcept:trace(other.trace){}
    T* allocate(std::size_t n) {
        auto* p=std::allocator<T>{}.allocate(n);
        if(trace){++trace->allocation_calls;trace->allocated_bytes+=n*sizeof(T);trace->live_bytes+=n*sizeof(T);trace->peak_live_bytes=std::max(trace->peak_live_bytes,trace->live_bytes);}
        return p;
    }
    void deallocate(T* p,std::size_t n) noexcept {
        if(trace){++trace->deallocation_calls;trace->live_bytes-=n*sizeof(T);}
        std::allocator<T>{}.deallocate(p,n);
    }
    template<class U> bool operator==(const CountAlloc<U>& a) const noexcept{return trace==a.trace;}
    template<class U> bool operator!=(const CountAlloc<U>& a) const noexcept{return !(*this==a);}
};
using Scratch=std::vector<float,CountAlloc<float>>;
template<class Range> void finite(const Range& v) {for(float x:v)if(!std::isfinite(x))throw std::runtime_error("non-finite activation");}
template<class Range> void read_into(std::istream& in,Range& v){for(float& x:v)x=decimal<float>(token(in));}
V read(std::istream& in,std::size_t n){V v(n);read_into(in,v);return v;}
template<class F> auto stage(F f, double* out){
    if(!out)return f();
    auto a=Clock::now();auto value=f();*out+=std::chrono::duration<double,std::nano>(Clock::now()-a).count();return value;
}
Scratch normalize(const Window& raw,const V& mean,const V& scale,Trace* tr){
    Scratch x(C*T,0.0f,CountAlloc<float>(tr));
    for(std::size_t i=0;i<C;++i)for(std::size_t t=0;t<T;++t)x[i*T+t]=(raw[i*T+t]-mean[i])/scale[i];
    finite(x);return x;
}
Scratch conv(const Scratch& x,const V& w,const V& b,std::size_t ci,std::size_t co,Trace* tr){
    Scratch y(co*T,0.0f,CountAlloc<float>(tr));
    for(std::size_t o=0;o<co;++o)for(std::size_t t=0;t<T;++t){
        float sum=b[o];
        for(std::size_t i=0;i<ci;++i)for(int k=0;k<3;++k){
            const int p=static_cast<int>(t)+k-1;
            if(p>=0&&p<static_cast<int>(T))sum+=x[i*T+static_cast<std::size_t>(p)]*w[(o*ci+i)*3+static_cast<std::size_t>(k)];
        }
        if(!std::isfinite(sum))throw std::runtime_error("convolution overflow");
        y[o*T+t]=std::max(0.0f,sum);
    }
    return y;
}
Logits head(const Scratch& x,const V& w,const V& b,std::size_t ci,Trace* tr){
    Scratch avg(ci,0.0f,CountAlloc<float>(tr));Logits out{};std::copy(b.begin(),b.end(),out.begin());
    for(std::size_t i=0;i<ci;++i){for(std::size_t t=0;t<T;++t)avg[i]+=x[i*T+t];avg[i]/=T;}
    finite(avg);
    for(std::size_t o=0;o<K;++o)for(std::size_t i=0;i<ci;++i)out[o]+=w[o*ci+i]*avg[i];
    finite(out);return out;
}
Result result(Route route,Reason reason,Logits v,double temperature=1){
    const auto it=std::max_element(v.begin(),v.end());
    double sum=0;for(float z:v)sum+=std::exp((static_cast<double>(z)-*it)/temperature);
    return {route,reason,v,static_cast<std::size_t>(it-v.begin()),1.0/sum};
}
Result reject(Reason reason){Result r;r.reason=reason;return r;}
void validate(Mode mode,Policy p){
    if(mode!=Mode::shallow&&mode!=Mode::full&&mode!=Mode::adaptive&&mode!=Mode::conditional_full_diagnostic)throw std::runtime_error("invalid mode");
    if(!std::isfinite(p.temperature)||p.temperature<.05||p.temperature>20)throw std::runtime_error("invalid temperature");
    if(mode!=Mode::adaptive)return;
    if(!std::isfinite(p.threshold)||!std::isfinite(p.budget_ms)||!std::isfinite(p.shallow_ms)||!std::isfinite(p.full_ms)||p.threshold<0||p.threshold>1||p.budget_ms<0||p.budget_ms>10000||p.shallow_ms<=0||p.full_ms>10000||p.full_ms<p.shallow_ms)throw std::runtime_error("invalid routing policy");
}
}
void require_end(std::istream& in){in>>std::ws;if(in.peek()!=std::char_traits<char>::eof()||in.bad())throw std::runtime_error("unexpected trailing data");}
Window read_window(std::istream& in){Window v{};read_into(in,v);return v;}
Window load_window(const std::string& path){bounded_file(path,window_limit);std::ifstream in(path);in.imbue(std::locale::classic());auto v=read_window(in);require_end(in);return v;}
Model Model::load(const std::string& path){
    bounded_file(path,model_limit);std::ifstream in(path,std::ios::binary);in.imbue(std::locale::classic());
    std::array<char,8> probe{};in.read(probe.data(),probe.size());in.clear();in.seekg(0);
    if(std::string(probe.data(),probe.size())==std::string("SFBIN1\0\0",8)){
        auto a=read_binary_model(in);Model m;
        m.mean_=std::move(a[0]);m.scale_=std::move(a[1]);m.w1_=std::move(a[2]);m.b1_=std::move(a[3]);m.ws_=std::move(a[4]);m.bs_=std::move(a[5]);m.w2_=std::move(a[6]);m.b2_=std::move(a[7]);m.wd_=std::move(a[8]);m.bd_=std::move(a[9]);return m;
    }
    if(token(in)!="SFGRAPH1")throw std::runtime_error("unsupported graph version");
    Model m;m.mean_=read(in,C);m.scale_=read(in,C);m.w1_=read(in,H*C*3);m.b1_=read(in,H);m.ws_=read(in,K*H);m.bs_=read(in,K);m.w2_=read(in,D*H*3);m.b2_=read(in,D);m.wd_=read(in,K*D);m.bd_=read(in,K);
    require_end(in);for(float s:m.scale_)if(s<=0)throw std::runtime_error("invalid normalization scale");
    return m;
}
std::size_t Model::weight_bytes()const noexcept {return sizeof(float)*(mean_.size()+scale_.size()+w1_.size()+b1_.size()+ws_.size()+bs_.size()+w2_.size()+b2_.size()+wd_.size()+bd_.size());}
Executor::Executor(Model model):model_(std::move(model)){
    if(model_.weight_bytes()!=sizeof(float)*(C+C+H*C*3+H+K*H+K+D*H*3+D+K*D+K))throw std::runtime_error("invalid model ownership");
}
Result Executor::run(const Window& input,Mode mode,Policy p,Trace* tr)const{
    return run_impl(input,mode,p,tr,nullptr,0);
}
Result Executor::run_profiled(const Window& input,Policy p,double deep_increment_ns,DeadlineInfo& d)const{
    if(!std::isfinite(deep_increment_ns)||deep_increment_ns<=0)throw std::runtime_error("invalid deep cost");
    d=DeadlineInfo{};
    return run_impl(input,Mode::adaptive,p,nullptr,&d,deep_increment_ns);
}
Result Executor::run_impl(const Window& input,Mode mode,Policy p,Trace* tr,DeadlineInfo* deadline,double deep_increment_ns)const{
    validate(mode,p);if(tr)*tr=Trace{};
    const auto start=deadline?Clock::now():Clock::time_point{};
    const double budget_ns=p.budget_ms*1e6;
    auto elapsed=[&]{return std::chrono::duration<double,std::nano>(Clock::now()-start).count();};
    auto finish=[&](Result r){
        if(deadline){
            deadline->elapsed_ns=elapsed();
            deadline->attempted_route=r.route;
            deadline->deadline_miss=deadline->compute_attempted&&deadline->elapsed_ns>budget_ns;
            if(deadline->deadline_miss&&r.accepted())return reject(Reason::deadline_exceeded);
        }
        return r;
    };
    if(deadline&&p.budget_ms<p.shallow_ms)return finish(reject(Reason::below_shallow_budget));
    if(deadline)deadline->compute_attempted=true;
    const auto x=stage([&]{return normalize(input,model_.mean_,model_.scale_,tr);},tr?&tr->normalization_ns:nullptr);
    if(mode==Mode::adaptive&&p.budget_ms<p.shallow_ms)return finish(reject(Reason::below_shallow_budget));
    const auto a=stage([&]{return conv(x,model_.w1_,model_.b1_,C,H,tr);},tr?&tr->encoder_ns:nullptr);
    if(mode!=Mode::full){
        const auto s=stage([&]{return head(a,model_.ws_,model_.bs_,H,tr);},tr?&tr->shallow_head_ns:nullptr);
        auto r=stage([&]{return result(Route::shallow,mode==Mode::shallow?Reason::forced_shallow:Reason::confident_shallow,s,p.temperature);},tr?&tr->decision_ns:nullptr);
        if(deadline){
            deadline->shallow_evaluated=true;deadline->shallow_confidence=r.confidence;
            deadline->post_shallow_ns=elapsed();deadline->remaining_ns=std::max(0.0,budget_ns-deadline->post_shallow_ns);
            if(deadline->post_shallow_ns>budget_ns)return finish(reject(Reason::deadline_exceeded));
        }
        if(mode==Mode::shallow||(mode==Mode::adaptive&&r.confidence>=p.threshold))return finish(r);
        if(mode==Mode::adaptive&&p.budget_ms<p.full_ms)return finish(reject(Reason::below_full_budget));
        if(deadline&&deadline->remaining_ns<deep_increment_ns)return finish(reject(Reason::below_remaining_budget));
    }
    const auto d=stage([&]{return conv(a,model_.w2_,model_.b2_,H,D,tr);},tr?&tr->deep_ns:nullptr);
    const auto v=stage([&]{return head(d,model_.wd_,model_.bd_,D,tr);},tr?&tr->full_head_ns:nullptr);
    return finish(stage([&]{return result(Route::full,mode==Mode::full?Reason::forced_full:Reason::deep_fallback,v,p.temperature);},tr?&tr->decision_ns:nullptr));
}
const char* route_name(Route r)noexcept{switch(r){case Route::shallow:return "shallow";case Route::full:return "full";case Route::abstain:return "abstain";}return "invalid";}
const char* reason_name(Reason r)noexcept{switch(r){case Reason::forced_shallow:return "forced_shallow";case Reason::confident_shallow:return "confident_shallow";case Reason::forced_full:return "forced_full";case Reason::deep_fallback:return "deep_fallback";case Reason::below_shallow_budget:return "below_shallow_budget";case Reason::below_full_budget:return "below_full_budget";case Reason::below_remaining_budget:return "below_remaining_budget";case Reason::deadline_exceeded:return "deadline_exceeded";case Reason::cost_profile_unavailable:return "cost_profile_unavailable";}return "invalid";}
}
