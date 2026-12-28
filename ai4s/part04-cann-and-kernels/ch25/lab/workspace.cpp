// Narrow 950DT teaching probe. The Python caller owns all tensor allocations and the stream.
#include <acl/acl.h>
#include <aclnnop/aclnn_flash_attention_score.h>
#include <aclnnop/aclnn_flash_attention_score_grad.h>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using Shape=std::array<int64_t,4>;
struct Objects {
    aclTensor* z[12]{};
    ~Objects(){for(auto v:z)if(v)aclDestroyTensor(v);}
    bool add(int i,void* ptr,Shape s,aclDataType type=ACL_FLOAT){
        Shape stride{1,1,1,1};
        for(int j=2;j>=0;--j)stride[j]=s[j+1]*stride[j+1];
        z[i]=aclCreateTensor(s.data(),4,type,stride.data(),0,ACL_FORMAT_ND,s.data(),4,ptr);
        return z[i]!=nullptr;
    }
};
struct Work {
    void* p=nullptr;
    ~Work(){if(p)aclrtFree(p);}
    int alloc(uint64_t bytes){return bytes?aclrtMalloc(&p,bytes,ACL_MEM_MALLOC_NORMAL_ONLY):0;}
};
}
#define TRY(expr) do {auto status=(expr);if(status!=0)return status;} while(0)
extern "C" int exercise(void* stream,void** a,int64_t g,int64_t h,int64_t l,int64_t d,
                        void** grads,uint64_t* size){
    if(!stream||!a||!grads||!size||g<1||g>192||h!=4||l<1||l>192||d!=32)return -1;
    Shape matrix{g,h,l,d}, bias{1,h,l,l}, mask{g,1,l,l}, stats{g,h,l,8};
    Objects t;
    for(int i=0;i<3;++i)if(!t.add(i,a[i],matrix))return -2;
    if(!t.add(3,a[3],bias)||!t.add(4,a[4],mask,ACL_BOOL)||!t.add(5,a[5],matrix)
       ||!t.add(6,a[6],matrix)||!t.add(7,a[7],stats)||!t.add(8,a[8],stats))return -3;
    for(int i=0;i<3;++i)if(!t.add(i+9,grads[i],matrix))return -4;
    Objects extra;
    if(!extra.add(0,grads[3],bias))return -5;
    auto* z=t.z;
    const double scale=1./std::sqrt(double(d));
    const int64_t max=2147483647;
    char layout[]="BNSD";char stats_layout[]="";
    auto none=nullptr;
    {
        aclOpExecutor* exec=nullptr;
        TRY(aclnnFlashAttentionScoreV4GetWorkspaceSize(
            z[0],z[1],z[2],z[3],none,none,z[4],
            none,none,none,none,none,none,
            none,none,none,none,none,scale,1.,max,max,h,layout,
            2,0,0,0,stats_layout,0,0,z[7],z[8],none,z[6],size,&exec));
        Work w;TRY(w.alloc(size[0]));
        TRY(aclnnFlashAttentionScoreV4(w.p,size[0],exec,stream));
        TRY(aclrtSynchronizeStream(stream));
    }
    {
        aclOpExecutor* exec=nullptr;
        TRY(aclnnFlashAttentionScoreGradV4GetWorkspaceSize(
            z[0],z[1],z[2],z[5],z[3],none,none,z[4],z[7],z[8],none,z[6],
            none,none,none,none,none,none,none,none,
            none,none,none,none,none,scale,1.,max,max,h,layout,stats_layout,
            2,0,0,0,0,0,z[9],z[10],z[11],none,none,extra.z[0],none,size+1,&exec));
        Work w;TRY(w.alloc(size[1]));
        TRY(aclnnFlashAttentionScoreGradV4(w.p,size[1],exec,stream));
        TRY(aclrtSynchronizeStream(stream));
    }
    return 0;
}
