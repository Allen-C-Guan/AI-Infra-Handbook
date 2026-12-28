#include <cstdio>
#include "adv_api/reduce/reduce_tiling.h"
int main(){
    for(int n: {2,3,4,5,12,17,18,27,32,35,97,140}){
        AscendC::TensorShape s({n,40});
        uint32_t hi=0xFFFFFFFF,lo=0xFFFFFFFF;
        AscendC::GetReduceSumMaxMinTmpSize(s,AscendC::TensorDataType::DT_FLOAT,AscendC::ReducePattern::RA,true,false,hi,lo);
        printf("RA [%d,40] no reuse %u..%u\n",n,lo,hi);
    }
}
