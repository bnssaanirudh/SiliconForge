// Freestanding fixed-graph prototype. No host imports, threads, dynamic allocations or filesystem.
namespace {
constexpr int C=9,T=128,H=16,D=32,K=6,W=2334;
alignas(16) float weights[W],input[C*T],norm[C*T],hidden[H*T],deep[D*T],out[K];
bool finite(float x){return __builtin_isfinite(x);}
bool conv(const float* x,const float* w,const float* b,int ci,int co,float* y){
  for(int o=0;o<co;++o){
  for(int t=0;t<T;++t){
    float sum=b[o];
    for(int i=0;i<ci;++i)for(int k=0;k<3;++k){
      int p=t+k-1;if(p>=0&&p<T)sum+=x[i*T+p]*w[(o*ci+i)*3+k];
    }
    if(!finite(sum))return false;
    y[o*T+t]=sum>0?sum:0;
  }
  }
  return true;
}
bool head(const float* x,const float* w,const float* b,int ci){
  float avg[D];for(int i=0;i<ci;++i)avg[i]=0;
  for(int i=0;i<ci;++i){for(int t=0;t<T;++t)avg[i]+=x[i*T+t];avg[i]/=T;}
  for(int o=0;o<K;++o){float s=b[o];for(int i=0;i<ci;++i)s+=w[o*ci+i]*avg[i];if(!finite(s))return false;out[o]=s;}
  return true;
}
}
extern "C" {
float* sf_weights(){return weights;}
float* sf_input(){return input;}
const float* sf_logits(){return out;}
int sf_infer(int mode){
  for(int i=0;i<K;++i)out[i]=0;
  if(mode!=0&&mode!=1)return 1;
  for(int i=0;i<W;++i)if(!finite(weights[i]))return 2;
  for(int c=0;c<C;++c){if(weights[C+c]<=0)return 2;for(int t=0;t<T;++t){int j=c*T+t;norm[j]=(input[j]-weights[c])/weights[C+c];if(!finite(norm[j]))return 3;}}
  if(!conv(norm,weights+18,weights+450,C,H,hidden))return 3;
  if(mode==0)return head(hidden,weights+466,weights+562,H)?0:3;
  if(!conv(hidden,weights+568,weights+2104,H,D,deep))return 3;
  return head(deep,weights+2136,weights+2328,D)?0:3;
}
}
