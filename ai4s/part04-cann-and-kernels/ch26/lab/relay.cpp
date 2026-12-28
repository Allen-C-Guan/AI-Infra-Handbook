// A second adjoint only. Duplicate one valid row, then double its span using disjoint halves.
#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#include <cstdio>
#endif
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void FanBack(GM_ADDR input,GM_ADDR result,uint64_t code,uint32_t copies) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TQue<QuePosition::VECIN,1> in;
    TQue<QuePosition::VECOUT,1> out;
    pipe.InitBuffer(in,1,8*40*4);pipe.InitBuffer(out,1,140*40*4);
    GlobalTensor<float> g,x;
    g.SetGlobalBuffer((__gm__ float*)input,copies*8*37);
    x.SetGlobalBuffer((__gm__ float*)result,copies*140*37);
    for(uint32_t i=GetBlockIdx();i<copies;i+=GetBlockNum()){
        auto t=in.AllocTensor<float>();
        DataCopyExtParams read{8,148,0,0,0};
        DataCopyPadExtParams<float> pad{true,0,3,0.f};
        DataCopyPad(t,g[int64_t(i)*8*37],read,pad);
        in.EnQue(t);
        auto v=in.DeQue<float>();
        auto y=out.AllocTensor<float>();
        uint32_t lo=0;
        for(uint32_t r=0;r<8;++r){
            uint32_t hi=(code>>(r*8))&255U;
            if(hi>lo){
                Adds(y[lo*40],v[r*40],0.f,40);
                for(uint32_t have=1;have<hi-lo;have*=2){
                    PipeBarrier<PIPE_V>();
                    uint32_t left=hi-lo-have;
                    Adds(y[(lo+have)*40],y[lo*40],0.f,40*(left<have?left:have));
                }
            }
            lo=hi;
        }
        in.FreeTensor(v);
        out.EnQue(y);
        auto z=out.DeQue<float>();
        DataCopyExtParams write{140,148,0,0,0};
        DataCopyPad(x[int64_t(i)*140*37],z,write);
        out.FreeTensor(z);
    }
}
#ifdef ASCENDC_CPU_DEBUG
int main(){
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    int lengths[3][8]={{17,17,17,17,18,18,18,18},{0,1,2,5,32,97,1,2},{0,0,0,0,0,140,0,0}};
    auto a=(float*)AscendC::GmAlloc((3*8*37+16)*4);
    auto v=(float*)AscendC::GmAlloc((3*140*37+16)*4);
    for(int j=0;j<3*8*37+16;++j)a[j]=float(j-357);
    uint8_t* g=(uint8_t*)(a+8);uint8_t* x=(uint8_t*)(v+8);
    for(int p=0;p<3;++p){
        uint64_t code=0;int pos=0;
        for(int r=0;r<8;++r){pos+=lengths[p][r];code|=uint64_t(pos)<<(8*r);}
        for(int j=0;j<3*140*37+16;++j)v[j]=-9999.f;
        ICPU_RUN_KF(FanBack,2,g,x,code,3U);
        int at=8;
        for(int i=0;i<3;++i)for(int r=0;r<8;++r)for(int k=0;k<lengths[p][r];++k)
            for(int d=0;d<37;++d)if(v[at++]!=a[8+(i*8+r)*37+d])return 3;
        for(int j=0;j<8;++j)if(v[j]!=-9999.f||v[at+j]!=-9999.f)return 4;
        std::printf("FAN %d %d\n",p,at-8);
    }
    AscendC::GmFree(a);AscendC::GmFree(v);
}
#else
#include "acl/acl_rt.h"
extern "C" int fan26(void* stream,uint8_t* g,uint8_t* x,uint64_t code,int copies,int teams){
    if(!stream||!g||!x||copies<1||copies>4096||teams<1||teams>16)return -5;
    int n=copies<4*teams?copies:4*teams;
    int err=aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if(err)return err;
    FanBack<<<n,nullptr,stream>>>(g,x,code,copies);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
#endif
