// Build and execute a host geometry test without a CUDA device. --verify opts into GPU work.
#include <cufft.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#define GPU(call) do{if((call)!=cudaSuccess)throw std::runtime_error(#call);}while(0)
#define FFT(call) do{if((call)!=CUFFT_SUCCESS)throw std::runtime_error(#call);}while(0)
constexpr int B=8;
struct Spec{
    int n,k,step,dist;
    Spec(int len,bool woven):n(len),k(n/2+1),step(woven?B:1),dist(woven?1:n){}
    int at(int b,int x)const{return b*dist+x*step;}
};
void check(bool ok){if(!ok)throw std::runtime_error("verification failed");}
void host(const Spec& s){
    std::vector<int> real(B*s.n),freq(B*s.k);
    for(int b=0;b<B;b++){
        for(int j=0;j<s.n;j++)check(!real.at(s.at(b,j))++);
        for(int j=0;j<s.k;j++)check(!freq.at(b*s.k+j)++);
    }
}
void device(Spec s){
    int dims[]={s.n},in[]={s.n},out[]={s.k};
    cufftHandle r{},i{};size_t wr=0,wi=0;
    FFT(cufftCreate(&r));FFT(cufftCreate(&i));
    FFT(cufftSetAutoAllocation(r,0));FFT(cufftSetAutoAllocation(i,0));
    FFT(cufftMakePlanMany(r,1,dims,in,s.step,s.dist,out,1,s.k,CUFFT_R2C,B,&wr));
    FFT(cufftMakePlanMany(i,1,dims,out,1,s.k,in,s.step,s.dist,CUFFT_C2R,B,&wi));
    // Sequential use on the default stream only. The two submissions never overlap.
    void *work=nullptr;
    if(wr||wi)GPU(cudaMalloc(&work,std::max(wr,wi)));
    if(wr)FFT(cufftSetWorkArea(r,work));
    if(wi)FFT(cufftSetWorkArea(i,work));
    float *x=nullptr,*y=nullptr;cufftComplex *f=nullptr;
    size_t real=B*s.n*sizeof(float),freq=B*s.k*sizeof(cufftComplex);
    GPU(cudaMalloc((void**)&x,real));GPU(cudaMalloc((void**)&y,real));GPU(cudaMalloc((void**)&f,freq));
    std::vector<float>a(B*s.n),b(B*s.n);std::vector<cufftComplex> z(B*s.k);
    for(int frame:{1,2}){
        std::fill(a.begin(),a.end(),0);
        for(int j=0;j<B;j++)a[s.at(j,j+frame)]=1;
        GPU(cudaMemcpy(x,a.data(),real,cudaMemcpyHostToDevice));
        FFT(cufftExecR2C(r,x,f));
        GPU(cudaMemcpy(z.data(),f,freq,cudaMemcpyDeviceToHost));
        for(int j=0;j<B;j++)for(int m=0;m<s.k;m++){
            double phi=-2*std::acos(-1.)*(j+frame)*m/s.n;
            auto u=z[j*s.k+m];check(std::hypot(u.x-std::cos(phi),u.y-std::sin(phi))<5e-5);
        }
        FFT(cufftExecC2R(i,f,y));
        GPU(cudaMemcpy(b.data(),y,real,cudaMemcpyDeviceToHost));
        for(int j=0;j<B*s.n;j++)check(std::abs(b[j]/s.n-a[j])<5e-5);
    }
    std::fprintf(stderr,"n=%d step=%d forward workspace %zu inverse %zu bytes\n",s.n,s.step,wr,wi);
    FFT(cufftDestroy(r));FFT(cufftDestroy(i));
    GPU(cudaFree(f));GPU(cudaFree(x));GPU(cudaFree(y));if(work)GPU(cudaFree(work));
}
int main(int argc,char**argv){
    bool run=argc==2&&!std::strcmp(argv[1],"--verify");
    if(argc!=1&&!run)return 2;
    int tests=0;
    for(int n:{480,512,513})for(bool woven:{false,true}){
        Spec s(n,woven);host(s);
        if(run)device(s);
        ++tests;
    }
    std::printf("{\"header\":\"%d.%d.%d\",\"executed_cuda\":%s,\"batch\":%d,\"cases\":%d}\n",
        CUFFT_VER_MAJOR,CUFFT_VER_MINOR,CUFFT_VER_PATCH,run?"true":"false",B,tests);
}
