#include "engine.hpp"
#include "benchmark.hpp"
#include "policy.hpp"
#include "optimized.hpp"
#include "parse.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#ifndef SF_REVISION
#define SF_REVISION "unknown"
#endif
#ifndef SF_VERSION
#define SF_VERSION "0.9.0-dev"
#endif

namespace {
void help(){
    std::cout << R"(SiliconForge native FP32 runtime
Usage:
  siliconforge --help | --version
  siliconforge inspect MODEL
  siliconforge validate MODEL WINDOW
  siliconforge MODEL WINDOW shallow|full
  siliconforge MODEL WINDOW auto THRESHOLD BUDGET_MS SHALLOW_MS FULL_MS
  siliconforge profile-id MODEL
  siliconforge policy-inspect MODEL PROFILE
  siliconforge policy-probe MODEL WORKLOAD TEMPERATURE REPEATS
  siliconforge policy|policy-batch MODEL WINDOW_OR_WORKLOAD PROFILE THRESHOLD BUDGET_MS TEMPERATURE
  siliconforge benchmark MODEL WORKLOAD WARMUP ITERATIONS TRIAL
  siliconforge opt-info
  siliconforge opt-run MODEL WINDOW KERNEL shallow|full|accept|deep|pre_reject|post_reject
  siliconforge opt-memory MODEL WORKLOAD KERNEL
  siliconforge opt-interop MODEL WORKLOAD KERNEL MODE BATCH WARMUP ITERATIONS
  siliconforge opt-parity MODEL WORKLOAD
  siliconforge opt-benchmark MODEL WORKLOAD WARMUP ITERATIONS TRIAL
JSON or JSONL on stdout; errors on stderr, exit 2. Exit 0 includes abstention.
Example: siliconforge web/assets/har.sf window.txt full
See docs/v0.9-studio-sdk.md for supported commands and cost-profile constraints.
)";
}
double number(const char* str){
    double x=sf::decimal<double>(str);
    if(x<0)throw std::runtime_error("invalid numeric option");
    return x;
}
void emit(const sf::Result& r){
    std::cout<<std::setprecision(10)<<"{\"route\":\""<<sf::route_name(r.route)<<"\",\"label\":";
    if(!r.accepted()){std::cout<<"null,\"confidence\":null,\"logits\":[]}\n";return;}
    std::cout<<r.label<<",\"confidence\":"<<r.confidence<<",\"logits\":[";
    for(std::size_t i=0;i<r.logits.size();++i)std::cout<<(i?",":"")<<r.logits[i];
    std::cout<<"]}\n";
}
}
int main(int argc,char** argv){
    using namespace sf;
    std::locale::global(std::locale::classic());
    try{
        if(argc==2&&(std::string(argv[1])=="--help"||std::string(argv[1])=="-h")){help();return 0;}
        if(argc==2&&std::string(argv[1])=="--version"){
            std::cout<<"{\"version\":\""<<SF_VERSION<<"\",\"revision\":\""<<SF_REVISION<<"\",\"graph\":\"SFGRAPH1/SFBIN1\"}\n";return 0;
        }
        if(argc==3&&std::string(argv[1])=="inspect"){
            const auto m=Model::load(argv[2]);std::cout<<"{\"channels\":"<<C<<",\"samples\":"<<T<<",\"classes\":"<<K<<",\"weight_bytes\":"<<m.weight_bytes()<<",\"dtype\":\"float32\"}\n";return 0;
        }
        if(argc==4&&std::string(argv[1])=="validate"){
            (void)Model::load(argv[2]);(void)load_window(argv[3]);std::cout<<"{\"valid\":true}\n";return 0;
        }
        if(argc>1&&std::string(argv[1]).rfind("opt-",0)==0)return optimization_main(argc,argv);
        if(argc>1&&std::string(argv[1])=="benchmark")return benchmark_main(argc,argv);
        if(argc>1){const std::string cmd(argv[1]);if(cmd=="profile-id"||cmd=="policy-inspect"||cmd=="policy-probe"||cmd=="policy"||cmd=="policy-batch")return policy_main(argc,argv);}
        if(argc!=4&&argc!=8)throw std::runtime_error("usage: siliconforge MODEL WINDOW shallow|full|auto [threshold budget_ms shallow_est_ms full_est_ms]");
        const std::string str=argv[3];
        if((str!="shallow"&&str!="full"&&str!="auto")||(str=="auto")!=(argc==8))throw std::runtime_error("invalid mode/argument count");
        const auto mode=str=="shallow"?Mode::shallow:str=="full"?Mode::full:Mode::adaptive;
        Policy p;if(mode==Mode::adaptive)p={number(argv[4]),number(argv[5]),number(argv[6]),number(argv[7])};
        const Executor e(Model::load(argv[1]));
        emit(e.run(load_window(argv[2]),mode,p));return 0;
    }catch(const std::exception& e){std::cerr<<"siliconforge: "<<e.what()<<'\n';return 2;}
}
