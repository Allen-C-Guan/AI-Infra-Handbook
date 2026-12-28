// Read-mask-merge prototype: each warp covers one column and up to 32 messages.
// Launch 128 threads, ceil(37*ceil(M/32)/4) blocks. Output zeroed separately.
extern "C" __global__ void by_edge(const float *x,const int *dst,float *y,int M) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=M*37) return;
    unsigned row=dst[i/37];
    atomicAdd(y+row*37+i%37,x[i]);
}
extern "C" __global__ void by_target(const float *x,const int *dst,float *y,int M) {
    unsigned lane=threadIdx.x&31;
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    unsigned c=warp%37;
    unsigned e=32*(warp/37)+lane;
    unsigned live=__ballot_sync(0xffffffff,e<M);
    if(e>=M)return;
    int row=dst[e];
    unsigned same=__match_any_sync(live,row);
    unsigned leader=__ffs(same)-1;
    float v=x[e*37+c],sum=0.f;
    for (unsigned left=same;left;left&=left-1)
        sum+=__shfl_sync(same,v,__ffs(left)-1);
    if(lane==leader)atomicAdd(y+row*37+c,sum);
}
