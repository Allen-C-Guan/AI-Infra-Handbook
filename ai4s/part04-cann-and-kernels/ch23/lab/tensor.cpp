// Build with cuTENSOR 2.9. Host mode checks both expression trees, never creates a CUDA context.
#include <cuda_runtime_api.h>
#include <cutensor.h>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <string>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <memory>
#include <utility>
using Clock=std::chrono::steady_clock;
using std::vector;
using std::string;
double elapsed(Clock::time_point a){return std::chrono::duration<double,std::micro>(Clock::now()-a).count();}
void need(bool v){if(!v)throw std::runtime_error("descriptor, workspace or value mismatch");}
void ck(cutensorStatus_t s,const char *name){
    if(s!=CUTENSOR_STATUS_SUCCESS)throw std::runtime_error(string(name)+": "+cutensorGetErrorString(s));
}
void gpu(cudaError_t s,const char *name){
    if(s!=cudaSuccess)throw std::runtime_error(string(name)+": "+cudaGetErrorString(s));
}
#define CT(f) ck((f),#f)
#define CU(f) gpu((f),#f)
constexpr int B=8,K=128,I=16,R=64,O=16;
constexpr auto id=CUTENSOR_OP_IDENTITY;

struct View{
    vector<int32_t> modes;
    vector<int64_t> sizes,step;
    int count=1;
    View(string names,vector<int64_t> shape,vector<int64_t> strides)
       :modes(names.begin(),names.end()),sizes(std::move(shape)),step(std::move(strides)){
        need(sizes.size()==step.size()&&sizes.size()==modes.size());
        for(int d:sizes)count*=d;
        vector<int> visits(count);
        for(int linear=0;linear<count;linear++)need(!visits.at(offset(linear))++);
    }
    // The caller counts the logical last axis fastest, independent of physical storage.
    int offset(int linear)const{
        int addr=0;
        for(int j=int(sizes.size())-1;j>=0;j--){
            addr+=(linear%sizes[j])*step[j];linear/=sizes[j];
        }
        return addr;
    }
};
struct Problem{
    View x,a{"ir",{I,R},{R,1}},w{"ro",{R,O},{O,1}},z{"bkr",{B,K,R},{K*R,R,1}},
        p{"io",{I,O},{O,1}},y{"bko",{B,K,O},{K*O,O,1}};
    vector<float> X,A,W,Y;
    explicit Problem(bool inter):x("bki",{B,K,I},{K*I,inter?1:I,inter?K:1}),
        X(x.count),A(a.count),W(w.count),Y(y.count){
        for(int j=0;j<a.count;j++)A[j]=float((j*5+1)%13-6)/32;
        for(int j=0;j<w.count;j++)W[j]=float((j*7+3)%17-8)/32;
    }
    void init(int frame){
        for(int j=0;j<x.count;j++)X[x.offset(j)]=float((j*11+frame)%19-9)/32;
        vector<float>Z(z.count),P(p.count);
        for(int n=0;n<B*K;n++)for(int i=0;i<I;i++)for(int r=0;r<R;r++)
            Z[n*R+r]+=X[x.offset(n*I+i)]*A[i*R+r];
        for(int i=0;i<I;i++)for(int r=0;r<R;r++)for(int o=0;o<O;o++)P[i*O+o]+=A[i*R+r]*W[r*O+o];
        for(int n=0;n<B*K;n++)for(int o=0;o<O;o++){
            float l=0,h=0;
            for(int r=0;r<R;r++)l+=Z[n*R+r]*W[r*O+o];
            for(int i=0;i<I;i++)h+=X[x.offset(n*I+i)]*P[i*O+o];
            need(l==h);Y[n*O+o]=l;
        }
    }
};
struct Buffer{
    void *p=nullptr;
    explicit Buffer(uint64_t n){if(n)CU(cudaMalloc(&p,n));}
    ~Buffer(){if(p)cudaFree(p);}
    Buffer(const Buffer&)=delete;
    void put(const vector<float>& a){CU(cudaMemcpy(p,a.data(),a.size()*sizeof(float),cudaMemcpyHostToDevice));}
};
struct Context{
    cutensorHandle_t h=nullptr;
    cutensorPlanPreference_t pref=nullptr;
    ~Context(){if(pref)cutensorDestroyPlanPreference(pref);if(h)cutensorDestroy(h);}
};
struct Tensor{
    cutensorTensorDescriptor_t d=nullptr;
    const View& layout;
    Buffer data;
    Tensor(Context& c,const View& v):layout(v),data(v.count*sizeof(float)){
        need(reinterpret_cast<uintptr_t>(data.p)%128==0);
        CT(cutensorCreateTensorDescriptor(c.h,&d,v.sizes.size(),v.sizes.data(),v.step.data(),CUDA_R_32F,128));
    }
    ~Tensor(){if(d)cutensorDestroyTensorDescriptor(d);}
    const int32_t *m()const{return layout.modes.data();}
};
struct Op{
    Context& c;
    Tensor &a,&b,&d;
    Tensor *t;
    cutensorOperationDescriptor_t desc=nullptr;
    cutensorPlan_t plan=nullptr;
    uint64_t estimated=0,required=0;
    Op(Context& ctx,Tensor& l,Tensor& r,Tensor& out,Tensor* third=nullptr)
        :c(ctx),a(l),b(r),d(out),t(third){}
    ~Op(){if(plan)cutensorDestroyPlan(plan);if(desc)cutensorDestroyOperationDescriptor(desc);}
    void build(uint64_t limit){
        if(!t)CT(cutensorCreateContraction(c.h,&desc,a.d,a.m(),id,b.d,b.m(),id,
                d.d,d.m(),id,d.d,d.m(),CUTENSOR_COMPUTE_DESC_32F));
        else CT(cutensorCreateContractionTrinary(c.h,&desc,a.d,a.m(),id,b.d,b.m(),id,t->d,t->m(),id,
                d.d,d.m(),id,d.d,d.m(),CUTENSOR_COMPUTE_DESC_32F));
        CT(cutensorEstimateWorkspaceSize(c.h,desc,c.pref,CUTENSOR_WORKSPACE_DEFAULT,&estimated));
        CT(cutensorCreatePlan(c.h,&plan,desc,c.pref,limit));
        CT(cutensorPlanGetAttribute(c.h,plan,CUTENSOR_PLAN_REQUIRED_WORKSPACE,&required,sizeof(required)));
        need(required<=limit);
    }
    void run(Buffer& scratch){
        float alpha=1,beta=0;
        if(!t)CT(cutensorContract(c.h,plan,&alpha,a.data.p,b.data.p,&beta,d.data.p,d.data.p,
                                  scratch.p,required,nullptr));
        else CT(cutensorContractTrinary(c.h,plan,&alpha,a.data.p,b.data.p,t->data.p,&beta,
                                        d.data.p,d.data.p,scratch.p,required,nullptr));
    }
};
void device(Problem& p,string route,uint64_t limit,unsigned capacity){
    Context c;
    CT(cutensorCreate(&c.h));CT(cutensorHandleResizePlanCache(c.h,capacity));
    CT(cutensorCreatePlanPreference(c.h,&c.pref,CUTENSOR_ALGO_DEFAULT,CUTENSOR_JIT_MODE_NONE));
    Tensor x(c,p.x),a(c,p.a),w(c,p.w),y(c,p.y);
    std::unique_ptr<Tensor> tmp;
    if(route!="T")tmp=std::make_unique<Tensor>(c,route=="L"?p.z:p.p);
    a.data.put(p.A);w.data.put(p.W);
    for(int cycle=0;cycle<4;cycle++){
        vector<std::unique_ptr<Op>> ops;
        if(route=="L"){
            ops.emplace_back(new Op(c,x,a,*tmp));ops.emplace_back(new Op(c,*tmp,w,y));
        }else if(route=="R"){
            ops.emplace_back(new Op(c,a,w,*tmp));ops.emplace_back(new Op(c,x,*tmp,y));
        }else ops.emplace_back(new Op(c,x,a,y,&w));
        uint64_t bytes=0;
        for(auto& op:ops){
            auto start=Clock::now();op->build(limit);
            std::fprintf(stderr,"cycle=%d create_us=%.2f estimate=%llu required=%llu\n",cycle,
                 elapsed(start),(unsigned long long)op->estimated,(unsigned long long)op->required);
            bytes=std::max(bytes,op->required);
        }
        // Same default stream, no concurrent access to the shared workspace.
        Buffer work(bytes);
        for(int j=0;j<9;j++){
            p.init(cycle*9+j);x.data.put(p.X);
            CU(cudaMemset(y.data.p,0,p.y.count*sizeof(float)));
            CU(cudaDeviceSynchronize());auto start=Clock::now();
            for(auto& op:ops)op->run(work);
            CU(cudaDeviceSynchronize());double dt=elapsed(start);
            vector<float> got(p.y.count);
            CU(cudaMemcpy(got.data(),y.data.p,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
            for(int n=0;n<p.y.count;n++)need(std::abs(got[n]-p.Y[n])<2e-4);
            std::fprintf(stderr,"cycle=%d call=%d complete_us=%.2f\n",cycle,j,dt);
        }
    }
}
int main(int argc,char**argv){
    try{
        if(argc==1){
            Problem a(false),b(true);
            for(int j=0;j<3;j++){a.init(j);b.init(j);need(a.Y==b.Y);}
            std::printf("{\"version\":%zu,\"checked\":%d,\"output_elements\":%d,\"left_bytes\":%d,\"right_bytes\":%d,\"gpu\":false}\n",
                        cutensorGetVersion(),6,a.y.count,a.z.count*4,a.p.count*4);
            return 0;
        }
        if(argc!=6||string(argv[1])!="--verify")return 2;
        string route(argv[2]),layout(argv[3]);
        need(route=="L"||route=="R"||route=="T");need(layout=="inter"||layout=="row");
        Problem problem(layout=="inter");
        device(problem,route,std::stoull(argv[4]),std::stoul(argv[5]));
        std::puts("device comparison passed");
    }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
