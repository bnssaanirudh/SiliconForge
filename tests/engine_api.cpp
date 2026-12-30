#include "../src/engine.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
int main(int argc,char** argv){
    using namespace sf;
    if(argc!=2)return 2;
    Model m=Model::load(argv[1]);const Executor e(std::move(m));
    assert(e.weight_bytes()==sizeof(float)*(C+C+H*C*3+H+K*H+K+D*H*3+D+K*D+K));
    Window input{};Trace trace;
    const auto a=e.run(input,Mode::shallow,{},&trace);
    assert(a.accepted()&&a.reason==Reason::forced_shallow&&a.route==Route::shallow);
    assert(trace.allocation_calls==3&&trace.live_bytes==0&&trace.peak_live_bytes==12864);
    const auto b=e.run(input,Mode::adaptive,{0,0,1,2},&trace);
    assert(!b.accepted()&&b.reason==Reason::below_shallow_budget&&trace.allocation_calls==1);
    const auto c=e.run(input,Mode::full,{},&trace);
    assert(c.accepted()&&c.reason==Reason::forced_full&&trace.allocation_calls==4&&trace.live_bytes==0);
    const auto d=e.run(input,Mode::full);
    assert(c.logits==d.logits);
    try{(void)e.run(input,Mode::adaptive,{2,1,1,2});return 1;}catch(const std::runtime_error&){}
}
