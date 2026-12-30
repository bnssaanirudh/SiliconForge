#include "optimized.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
namespace sf {
namespace {
using Clock=std::chrono::steady_clock;
template<class F> void stage(F f,double* out){
    if(!out){f();return;}auto start=Clock::now();f();*out+=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
}
Result reject(Reason reason){Result r;r.reason=reason;return r;}
Result result(Route route,Reason reason,const Logits& v,double temperature){
    auto it=std::max_element(v.begin(),v.end()); double sum=0;
    for(float z:v)sum+=std::exp((static_cast<double>(z)-*it)/temperature);
    return {route,reason,v,static_cast<std::size_t>(it-v.begin()),1.0/sum};
}
void validate(Mode mode,Policy p){
    if(mode!=Mode::shallow&&mode!=Mode::full&&mode!=Mode::adaptive&&mode!=Mode::conditional_full_diagnostic)throw std::runtime_error("invalid mode");
    if(!std::isfinite(p.temperature)||p.temperature<.05||p.temperature>20)throw std::runtime_error("invalid temperature");
    if(mode==Mode::adaptive&&(!std::isfinite(p.threshold)||!std::isfinite(p.budget_ms)||!std::isfinite(p.shallow_ms)||!std::isfinite(p.full_ms)||p.threshold<0||p.threshold>1||p.budget_ms<0||p.budget_ms>10000||p.shallow_ms<=0||p.full_ms>10000||p.full_ms<p.shallow_ms))throw std::runtime_error("invalid routing policy");
}
void pool_head(Kernel k,const float* x,std::size_t ci,float* avg,const float* w,const float* b,Logits& out){
    for(std::size_t i=0;i<ci;++i){
        float sum=0;
        if(k==Kernel::time_major){for(std::size_t t=0;t<T;++t)sum+=x[t*ci+i];}
        else{for(std::size_t t=0;t<T;++t)sum+=x[i*T+t];}
        avg[i]=sum/T;if(!std::isfinite(avg[i]))throw std::runtime_error("non-finite pooling");
    }
    for(std::size_t o=0;o<K;++o){out[o]=micro::dense(k,avg,w+o*ci,ci,b[o]);if(!std::isfinite(out[o]))throw std::runtime_error("non-finite logits");}
}
}
float& TensorView::at(std::size_t i)const{if(i>=size)throw std::out_of_range("tensor view");return data[i];}
TensorView Workspace::view(std::size_t offset,std::size_t count){
    if(offset>memory_.size()||count>memory_.size()-offset)throw std::out_of_range("workspace bounds");
    return {memory_.data()+offset,count};
}
OptimizedExecutor::OptimizedExecutor(Model model,Kernel kernel):model_(std::move(model)),kernel_(kernel){
    if(!kernel_available(kernel))throw std::runtime_error("kernel unavailable");
}
Result OptimizedExecutor::run(const Window& input,Mode mode,Policy p,Workspace& ws,Trace* tr)const{
    validate(mode,p);if(tr)*tr=Trace{};
    auto x=ws.view(0,C*T),a=ws.view(D*T,H*T),d=ws.view(0,D*T),avg=ws.view(D*T+H*T,D);
    // Deliberately retain legacy validation-before-pre-rejection semantics.
    stage([&]{for(std::size_t i=0;i<C;++i)for(std::size_t t=0;t<T;++t){
        float v=(input[i*T+t]-model_.mean_[i])/model_.scale_[i];
        if(!std::isfinite(v))throw std::runtime_error("non-finite activation");
        x.data[kernel_==Kernel::time_major?t*C+i:i*T+t]=v;
    }},tr?&tr->normalization_ns:nullptr);
    if(mode==Mode::adaptive&&p.budget_ms<p.shallow_ms)return reject(Reason::below_shallow_budget);
    stage([&]{micro::convolution(kernel_,x.data,model_.w1_.data(),model_.b1_.data(),a.data,C,H);},tr?&tr->encoder_ns:nullptr);
    if(mode!=Mode::full){
        Logits logits;Result r;
        stage([&]{pool_head(kernel_,a.data,H,avg.data,model_.ws_.data(),model_.bs_.data(),logits);},tr?&tr->shallow_head_ns:nullptr);
        stage([&]{r=result(Route::shallow,mode==Mode::shallow?Reason::forced_shallow:Reason::confident_shallow,logits,p.temperature);},tr?&tr->decision_ns:nullptr);
        if(mode==Mode::shallow||(mode==Mode::adaptive&&r.confidence>=p.threshold))return r;
        if(mode==Mode::adaptive&&p.budget_ms<p.full_ms)return reject(Reason::below_full_budget);
    }
    stage([&]{micro::convolution(kernel_,a.data,model_.w2_.data(),model_.b2_.data(),d.data,H,D);},tr?&tr->deep_ns:nullptr);
    Logits logits;Result r;
    stage([&]{pool_head(kernel_,d.data,D,avg.data,model_.wd_.data(),model_.bd_.data(),logits);},tr?&tr->full_head_ns:nullptr);
    stage([&]{r=result(Route::full,mode==Mode::full?Reason::forced_full:Reason::deep_fallback,logits,p.temperature);},tr?&tr->decision_ns:nullptr);
    return r;
}
std::vector<Result> OptimizedExecutor::batch(const std::vector<BatchItem>& items,std::size_t workers)const{
    if(items.empty()||items.size()>512||workers<1||workers>8)throw std::runtime_error("batch bounds");
    workers=std::min(workers,items.size());std::vector<Result> out(items.size());
    if(workers==1){Workspace ws;for(std::size_t i=0;i<items.size();++i)out[i]=run(items[i].input,items[i].mode,items[i].policy,ws);return out;}
    std::atomic<std::size_t> next{0};std::atomic<bool> stop{false};std::exception_ptr failure;std::mutex lock;std::vector<std::thread> pool;pool.reserve(workers);
    auto task=[&]{
        try{Workspace ws;while(!stop.load()){auto i=next.fetch_add(1);if(i>=items.size())break;out[i]=run(items[i].input,items[i].mode,items[i].policy,ws);}}
        catch(...){std::lock_guard<std::mutex> guard(lock);if(!failure)failure=std::current_exception();stop.store(true);}
    };
    try{for(std::size_t i=0;i<workers;++i)pool.emplace_back(task);}
    catch(...){stop.store(true);for(auto& thread:pool)thread.join();throw;}
    for(auto& thread:pool)thread.join();
    if(failure)std::rethrow_exception(failure);
    return out;
}
}
