#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace sf {
constexpr size_t C=9,T=128,H=16,D=32,K=6;
using V=std::vector<float>;
V read(std::istream& in,size_t n) {
    V v(n);
    for(float& x:v) if(!(in>>x)||!std::isfinite(x)) throw std::runtime_error("invalid or missing numeric value");
    return v;
}
void end(std::istream& in) {std::string s; if(in>>s) throw std::runtime_error("unexpected trailing data");}
void finite(const V& v) {for(float x:v) if(!std::isfinite(x)) throw std::runtime_error("non-finite activation");}
struct Model {V mean,scale,w1,b1,ws,bs,w2,b2,wd,bd;};
Model load(const char* path) {
    std::ifstream in(path); std::string magic;
    if(!(in>>magic)||magic!="SFGRAPH1") throw std::runtime_error("unsupported graph version");
    Model m{read(in,C),read(in,C),read(in,H*C*3),read(in,H),read(in,K*H),read(in,K),
            read(in,D*H*3),read(in,D),read(in,K*D),read(in,K)};
    end(in); for(float s:m.scale) if(s<=0) throw std::runtime_error("invalid normalization scale");
    return m;
}
V conv(const V& x,const V& w,const V& b,size_t ci,size_t co) {
    V y(co*T);
    for(size_t o=0;o<co;++o) for(size_t t=0;t<T;++t) {
        float sum=b[o];
        for(size_t i=0;i<ci;++i) for(int k=0;k<3;++k){
            const int p=static_cast<int>(t)+k-1;
            if(p>=0 && p<static_cast<int>(T)) sum+=x[i*T+static_cast<size_t>(p)]*w[(o*ci+i)*3+static_cast<size_t>(k)];
        }
        if(!std::isfinite(sum)) throw std::runtime_error("convolution overflow");
        y[o*T+t]=std::max(0.0f,sum);
    }
    return y;
}
V head(const V& x,const V& w,const V& b,size_t ci) {
    V avg(ci), out=b;
    for(size_t i=0;i<ci;++i){for(size_t t=0;t<T;++t)avg[i]+=x[i*T+t];avg[i]/=T;}
    finite(avg);
    for(size_t o=0;o<K;++o)for(size_t i=0;i<ci;++i)out[o]+=w[o*ci+i]*avg[i];
    finite(out);return out;
}
struct Prediction {size_t label; double confidence;};
Prediction pred(const V& v){
    const auto it=std::max_element(v.begin(),v.end());
    double sum=0; for(float z:v)sum+=std::exp(static_cast<double>(z)-*it);
    return {static_cast<size_t>(it-v.begin()),1.0/sum};
}
double number(const char* str){
    size_t n=0; const std::string s(str); double x=std::stod(s,&n);
    if(n!=s.size()||!std::isfinite(x)||x<0) throw std::runtime_error("invalid numeric option");
    return x;
}
void emit(const std::string& route,const V& logits){
    std::cout<<std::setprecision(10)<<"{\"route\":\""<<route<<"\",\"label\":";
    if(logits.empty()){std::cout<<"null,\"confidence\":null,\"logits\":[]}\n";return;}
    auto p=pred(logits);
    std::cout<<p.label<<",\"confidence\":"<<p.confidence<<",\"logits\":[";
    for(size_t i=0;i<logits.size();++i)std::cout<<(i?",":"")<<logits[i];
    std::cout<<"]}\n";
}
}
int main(int argc,char** argv){
    using namespace sf;
    try{
        if(argc!=4 && argc!=8) throw std::runtime_error("usage: siliconforge MODEL WINDOW shallow|full|auto [threshold budget_ms shallow_est_ms full_est_ms]");
        const std::string mode=argv[3];
        if((mode!="shallow"&&mode!="full"&&mode!="auto")||(mode=="auto")!=(argc==8))throw std::runtime_error("invalid mode/argument count");
        double threshold=0,budget=0,shallow_ms=0,full_ms=0;
        if(mode=="auto"){
            threshold=number(argv[4]);budget=number(argv[5]);shallow_ms=number(argv[6]);full_ms=number(argv[7]);
            if(threshold>1||shallow_ms<=0||full_ms<shallow_ms)throw std::runtime_error("invalid routing policy");
        }
        auto m=load(argv[1]);std::ifstream in(argv[2]);auto x=read(in,C*T);end(in);
        for(size_t i=0;i<C;++i)for(size_t t=0;t<T;++t)x[i*T+t]=(x[i*T+t]-m.mean[i])/m.scale[i];
        finite(x);
        if(mode=="auto"&&budget<shallow_ms){emit("abstain",{});return 0;}
        const auto a=conv(x,m.w1,m.b1,C,H);
        if(mode!="full"){
            const auto s=head(a,m.ws,m.bs,H);
            if(mode=="shallow"||pred(s).confidence>=threshold){emit("shallow",s);return 0;}
            if(budget<full_ms){emit("abstain",{});return 0;}
        }
        emit("full",head(conv(a,m.w2,m.b2,H,D),m.wd,m.bd,D));
        return 0;
    }catch(const std::exception& e){std::cerr<<"siliconforge: "<<e.what()<<'\n';return 2;}
}
