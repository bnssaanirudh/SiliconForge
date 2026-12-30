#include "../src/optimized.hpp"
#include "../src/kernels.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>
std::size_t allocation_count() noexcept;
namespace {
void compare(const sf::Result& a,const sf::Result& b){
    assert(a.route==b.route&&a.reason==b.reason&&a.label==b.label);
    assert(std::abs(a.confidence-b.confidence)<=1e-7);
    for(std::size_t i=0;i<sf::K;++i)assert(std::abs(a.logits[i]-b.logits[i])<=1e-6+1e-6*std::abs(a.logits[i]));
}
}
int main(int argc,char** argv){
    using namespace sf;if(argc!=2)return 2;
    const Executor reference(Model::load(argv[1]));
    assert(sizeof(Workspace)==Workspace::bytes&&alignof(Workspace)==64);
    float q=0;TensorView tv{&q,1};tv.at(0)=1;assert(q==1);
    try{(void)tv.at(1);return 1;}catch(const std::out_of_range&){}
    for(auto k:{Kernel::arena,Kernel::tuned,Kernel::time_major,Kernel::sse2,Kernel::avx2,Kernel::neon}){
        if(!kernel_available(k)){try{(void)parse_kernel(kernel_name(k));return 1;}catch(const std::runtime_error&){}continue;}
        const OptimizedExecutor opt(Model::load(argv[1]),k);Workspace workspace;
        std::vector<BatchItem> batch;
        for(std::size_t j=0;j<20;++j){
            Window w{};for(std::size_t i=0;i<w.size();++i)w[i]=j==0?0.f:static_cast<float>(std::sin((i+j)*.032)*(j==19?300:1));
            for(auto m:{Mode::shallow,Mode::full,Mode::conditional_full_diagnostic,Mode::adaptive}){
                for(auto p:{Policy{0,0,1,2},Policy{0,1,1,2},Policy{1,1,1,2},Policy{1,2,1,2}}){
                    const auto expected=reference.run(w,m,p);Trace trace;
                    const auto before=allocation_count();auto r=opt.run(w,m,p,workspace,&trace);
                    assert(allocation_count()==before&&trace.allocation_calls==0);compare(expected,r);
                    const auto before2=allocation_count();auto again=opt.run(w,m,p,workspace);assert(allocation_count()==before2);compare(r,again);
                }
            }
            batch.push_back({w,j%2?Mode::full:Mode::adaptive,{1,static_cast<double>(j%3),1,2}});
        }
        for(auto workers:{1u,2u,4u}){
            auto rows=opt.batch(batch,workers);for(std::size_t i=0;i<batch.size();++i)compare(reference.run(batch[i].input,batch[i].mode,batch[i].policy),rows[i]);
        }
        auto invalid=batch;invalid[2].input[0]=std::numeric_limits<float>::infinity();
        try{(void)opt.batch(invalid,4);return 1;}catch(const std::runtime_error&){}
        try{(void)opt.batch(batch,0);return 1;}catch(const std::runtime_error&){}
        Window overflow{};overflow.fill(std::numeric_limits<float>::max());
        try{(void)opt.run(overflow,Mode::full,{},workspace);return 1;}catch(const std::runtime_error&){}
        // Deliberately misaligned input and output; compare microkernel reductions.
        if(k!=Kernel::time_major){
            std::vector<float> x(C*T+1,.1f),w(H*C*3,.02f),b(H,.3f),y(H*T+1),expected(H*T+1);
            micro::convolution(Kernel::arena,x.data()+1,w.data(),b.data(),expected.data()+1,C,H);
            micro::convolution(k,x.data()+1,w.data(),b.data(),y.data()+1,C,H);assert(y==expected);
        }
    }
#ifdef SF_DISABLE_SIMD
    assert(!kernel_available(Kernel::sse2)&&!kernel_available(Kernel::avx2)&&!kernel_available(Kernel::neon));
#endif
}
