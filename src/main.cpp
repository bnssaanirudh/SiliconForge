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

namespace {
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
        if(argc>1&&std::string(argv[1]).rfind("opt-",0)==0)return optimization_main(argc,argv);
        if(argc>1&&std::string(argv[1])=="benchmark")return benchmark_main(argc,argv);
        if(argc>1){const std::string cmd(argv[1]);if(cmd=="profile-id"||cmd=="policy-probe"||cmd=="policy"||cmd=="policy-batch")return policy_main(argc,argv);}
        if(argc!=4&&argc!=8)throw std::runtime_error("usage: siliconforge MODEL WINDOW shallow|full|auto [threshold budget_ms shallow_est_ms full_est_ms]");
        const std::string str=argv[3];
        if((str!="shallow"&&str!="full"&&str!="auto")||(str=="auto")!=(argc==8))throw std::runtime_error("invalid mode/argument count");
        const auto mode=str=="shallow"?Mode::shallow:str=="full"?Mode::full:Mode::adaptive;
        Policy p;if(mode==Mode::adaptive)p={number(argv[4]),number(argv[5]),number(argv[6]),number(argv[7])};
        const Executor e(Model::load(argv[1]));
        emit(e.run(load_window(argv[2]),mode,p));return 0;
    }catch(const std::exception& e){std::cerr<<"siliconforge: "<<e.what()<<'\n';return 2;}
}
