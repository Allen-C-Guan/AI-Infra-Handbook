// recv37.v1. Host validates the 9 offsets before the 8 positive-width fields are packed.
#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#endif
#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t C=37,P=40,T=8,E=140,N=8;
__aicore__ inline uint32_t edge(uint64_t code,uint32_t r) {
    return r==0?0U:static_cast<uint32_t>((code>>((r-1)*8))&255U);
}
__aicore__ inline int64_t offset(uint32_t sample,uint32_t rows,uint32_t row) {
    return (static_cast<int64_t>(sample)*rows+row)*C;
}
__aicore__ inline void readRows(LocalTensor<float> to,GlobalTensor<float> from,uint32_t n) {
    DataCopyExtParams how{static_cast<uint16_t>(n),C*4,0,0,0};
    DataCopyPadExtParams<float> pad{true,0,3,0.f};
    DataCopyPad(to,from,how,pad);
}
__aicore__ inline void emitRows(GlobalTensor<float> to,LocalTensor<float> from,uint32_t n) {
    DataCopyExtParams how{static_cast<uint16_t>(n),C*4,0,0,0};
    DataCopyPad(to,from,how);
}
// The first half receives the second. In the odd case the middle row survives unchanged.
__aicore__ inline void fold(LocalTensor<float> rows,uint32_t n) {
    while(n>1){
        uint32_t halfUp=(n+1)/2;
        Add(rows,rows,rows[halfUp*P],(n/2)*P);
        PipeBarrier<PIPE_V>();
        n=halfUp;
    }
}
template<int Mode> class QueueSum {
    TPipe pipe;
    TQue<QuePosition::VECIN,1> in;
    TQue<QuePosition::VECOUT,1> out;
    __aicore__ inline void issue(GlobalTensor<float> x,uint32_t remaining) {
        auto tile=in.AllocTensor<float>();
        readRows(tile,x,remaining<T?remaining:T);
        in.EnQue(tile);
    }
public:
    __aicore__ inline void init(){
        constexpr uint32_t buffers=(Mode==0||Mode==4)?1:2;
        pipe.InitBuffer(in,buffers,(Mode==4?E:T)*P*4);
        pipe.InitBuffer(out,1,P*4);
    }
    __aicore__ inline void sum(GlobalTensor<float> x,GlobalTensor<float> dest,uint32_t n){
        auto acc=out.AllocTensor<float>();
        if(n==0) {
            Duplicate(acc,0.f,P);
        } else if constexpr(Mode==4) {
            auto tile=in.AllocTensor<float>();
            readRows(tile,x,n);
            in.EnQue(tile);
            auto v=in.DeQue<float>();
            fold(v,n);
            Adds(acc,v,0.f,P);
            in.FreeTensor(v);
        } else {
            Duplicate(acc,0.f,P);
            PipeBarrier<PIPE_V>();
            issue(x,n);
            for(uint32_t j=0;j<n;j+=T) {
                auto v=in.DeQue<float>();
                uint32_t left=n-j;
                if constexpr(Mode>=2){
                    if(left>T)issue(x[(j+T)*C],left-T);
                    if constexpr(Mode==3)PipeBarrier<PIPE_ALL>();
                }
                for(uint32_t k=0;k<(left<T?left:T);++k){
                    Add(acc,acc,v[k*P],P);
                    PipeBarrier<PIPE_V>();
                }
                in.FreeTensor(v);
                if constexpr(Mode<2){
                    if(left>T)issue(x[(j+T)*C],left-T);
                }
            }
        }
        out.EnQue(acc);
        auto z=out.DeQue<float>();
        emitRows(dest,z,1);
        out.FreeTensor(z);
    }
};
template<int Mode>
__aicore__ inline void assign26(GM_ADDR src,GM_ADDR dst,GM_ADDR temp,uint64_t code,
                              uint32_t copies,int cut,int rotate) {
    GlobalTensor<float> x,y,partial;
    x.SetGlobalBuffer((__gm__ float*)src,copies*E*C);
    y.SetGlobalBuffer((__gm__ float*)dst,copies*N*C);
    if(cut>=0)partial.SetGlobalBuffer((__gm__ float*)temp,copies*4*C);
    QueueSum<Mode> op;
    op.init();
    uint32_t stride=GetBlockNum()/4;
    uint32_t lane=GetBlockIdx()%4;
    for(uint32_t i=GetBlockIdx()/4;i<copies;i+=stride){
        uint32_t role=(lane+(rotate?i/stride:0))%4;
        for(uint32_t r=role;r<N;r+=4){
            if(static_cast<int>(r)==cut)continue;
            uint32_t a=edge(code,r),n=edge(code,r+1)-a;
            // Even the pointer handed to the empty path stays inside x.
            op.sum(x[offset(i,E,n?a:0)],y[offset(i,N,r)],n);
        }
        if(cut>=0){
            uint32_t a=edge(code,cut),len=edge(code,cut+1)-a;
            uint32_t start=a+len*role/4,end=a+len*(role+1)/4;
            op.sum(x[offset(i,E,start)],partial[offset(i,4,role)],end-start);
        }
    }
}
#define MAKE_ENTRY(NAME, MODE) \
extern "C" __global__ __aicore__ void NAME(GM_ADDR x,GM_ADDR y,GM_ADDR s,uint64_t w,uint32_t c,int r,int rot) { \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
    assign26<MODE>(x,y,s,w,c,r,rot); \
}
MAKE_ENTRY(ReceiverOne,0)
MAKE_ENTRY(ReceiverTwo,1)
MAKE_ENTRY(ReceiverAhead,2)
MAKE_ENTRY(ReceiverFence,3)
MAKE_ENTRY(ReceiverTree,4)

extern "C" __global__ __aicore__ void JoinFour(GM_ADDR tmp,GM_ADDR dst,uint32_t copies,uint32_t r) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<float> s,y;
    s.SetGlobalBuffer((__gm__ float*)tmp,copies*4*C);
    y.SetGlobalBuffer((__gm__ float*)dst,copies*N*C);
    QueueSum<0> op;
    op.init();
    for(uint32_t i=GetBlockIdx();i<copies;i+=GetBlockNum())
        op.sum(s[offset(i,4,0)],y[offset(i,N,r)],4);
}

// These two entries each own all the rows of one sample. One compact read and write.
template<bool Expand>
__aicore__ inline void page26(GM_ADDR src,GM_ADDR dst,uint64_t code,uint32_t copies){
    constexpr uint32_t In=Expand?N:E,Out=Expand?E:N;
    TPipe pipe;
    TQue<QuePosition::VECIN,1> in;
    TQue<QuePosition::VECOUT,1> out;
    pipe.InitBuffer(in,1,In*P*4);
    pipe.InitBuffer(out,1,Out*P*4);
    GlobalTensor<float> x,y;
    x.SetGlobalBuffer((__gm__ float*)src,copies*In*C);
    y.SetGlobalBuffer((__gm__ float*)dst,copies*Out*C);
    for(uint32_t i=GetBlockIdx();i<copies;i+=GetBlockNum()){
        auto t=in.AllocTensor<float>();
        readRows(t,x[offset(i,In,0)],In);
        in.EnQue(t);
        auto v=in.DeQue<float>();
        auto z=out.AllocTensor<float>();
        for(uint32_t r=0;r<N;++r){
            const uint32_t a=edge(code,r),b=edge(code,r+1);
            if constexpr(Expand){
                for(uint32_t j=a;j<b;++j)Adds(z[j*P],v[r*P],0.f,P);
            } else {
                if(a==b)Duplicate(z[r*P],0.f,P);
                else{
                    fold(v[a*P],b-a);
                    Adds(z[r*P],v[a*P],0.f,P);
                }
            }
        }
        in.FreeTensor(v);
        out.EnQue(z);
        auto value=out.DeQue<float>();
        emitRows(y[offset(i,Out,0)],value,Out);
        out.FreeTensor(value);
    }
}
extern "C" __global__ __aicore__ void ReceiverPage(GM_ADDR x,GM_ADDR y,uint64_t code,uint32_t copies){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    page26<false>(x,y,code,copies);
}
extern "C" __global__ __aicore__ void ReturnPage(GM_ADDR dy,GM_ADDR dx,uint64_t code,uint32_t copies){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    page26<true>(dy,dx,code,copies);
}

#ifdef ASCENDC_CPU_DEBUG
#include "twin_main.h"
#else
#include "acl/acl_rt.h"
// Host bridge. 0=complete forward, 1=first stage, 2=join, 3=transpose.
// Non-owning addresses, only called from checked wrappers in this kit.
extern "C" int send26(void* stream,uint8_t* x,uint8_t* y,uint8_t* s,uint64_t code,
    int copies,int mode,int cut,int rotate,int teams,int phase,int* stage){
    if(!stage)return -1;
    *stage=0;
    if(!stream||!x||!y||!s||copies<1||copies>4096||mode<0||mode>5||cut< -1||cut>=8||
        rotate<0||rotate>1||teams<1||teams>16||phase<0||phase>3)return -2;
    int last=0;
    for(int i=0;i<8;++i){
        int next=(code>>(i*8))&255;
        if(next<last||next>140||(cut==i&&next-last<4))return -3;
        last=next;
    }
    if(last!=140||(mode==5&&(cut>=0||rotate))||((phase==1||phase==2)&&cut<0))return -4;
    const uint32_t workers=4*(copies<teams?copies:teams);
    const uint32_t pages=(copies<teams*4?copies:teams*4);
    int rc=aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    if(rc)return rc;
    if(phase==3){
        *stage=3;
        ReturnPage<<<pages,nullptr,stream>>>(x,y,code,copies);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    }
    if(phase!=2){
        *stage=1;
        switch(mode){
            case 0:ReceiverOne<<<workers,nullptr,stream>>>(x,y,s,code,copies,cut,rotate);break;
            case 1:ReceiverTwo<<<workers,nullptr,stream>>>(x,y,s,code,copies,cut,rotate);break;
            case 2:ReceiverAhead<<<workers,nullptr,stream>>>(x,y,s,code,copies,cut,rotate);break;
            case 3:ReceiverFence<<<workers,nullptr,stream>>>(x,y,s,code,copies,cut,rotate);break;
            case 4:ReceiverTree<<<workers,nullptr,stream>>>(x,y,s,code,copies,cut,rotate);break;
            case 5:ReceiverPage<<<pages,nullptr,stream>>>(x,y,code,copies);break;
        }
        rc=aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        if(rc)return rc;
    }
    if(cut>=0 && phase!=1){
        *stage=2;
        JoinFour<<<pages,nullptr,stream>>>(s,y,copies,cut);
        return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    }
    return 0;
}
#endif
