// Optional validation on an assigned Hopper. Fixed CPU/GPU dyadic sample.
#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include "owners.cu"
#define CHECK(expr) do { auto err = (expr); if (err!=cudaSuccess) { fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(err)); return 1; }} while(0)
int main() {
    int count=0;
    CHECK(cudaGetDeviceCount(&count));
    if(count!=1){fprintf(stderr,"Expose exactly one assigned device.\n");return 2;}
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=9 || prop.minor!=0){fprintf(stderr,"SM90 required for this experiment.\n");return 2;}
    printf("GPU: %s, SMs: %d\n",prop.name,prop.multiProcessorCount);
    int *offs,*src;
    float *w,*x,*out;
    constexpr int N=8,S=64,M=140;
    int ptr[]={0,64,95,116,129,136,139,140,140};
    CHECK(cudaMallocManaged(&offs,(N+1)*sizeof(int)));
    CHECK(cudaMallocManaged(&src,M*sizeof(int)));
    CHECK(cudaMallocManaged(&w,M*sizeof(float)));
    CHECK(cudaMallocManaged(&x,S*F*sizeof(float)));
    CHECK(cudaMallocManaged(&out,N*F*sizeof(float)));
    std::vector<float> ref(N*F,0.0f);
    for(int i=0;i<=N;++i) offs[i]=ptr[i];
    for(int e=0;e<M;++e){src[e]=(13*e+1)%S;w[e]=(e%7-3)/8.0f;}
    for(int a=0;a<S*F;++a)x[a]=(a%17-8)/16.0f;
    for(int r=0;r<N;++r)for(int e=ptr[r];e<ptr[r+1];++e)
        for(int j=0;j<F;++j)ref[r*F+j]+=w[e]*x[src[e]*F+j];
    int blocks;
    for(int mode=0;mode<=1;++mode){
        for(int i=0;i<N*F;++i)out[i]=-999.0f;
        if(!mode){
            CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,four_rows,128,0));
            four_rows<<<(N+3)/4,128>>>(offs,src,w,x,out,N);
        }else{
            CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,four_teams,128,0));
            four_teams<<<N,128>>>(offs,src,w,x,out,N);
        }
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        for(int i=0;i<N*F;++i)if(out[i]!=ref[i]){fprintf(stderr,"mismatch %d\n",i);return 1;}
        printf("mode %d verified %d values, occupancy API %d blocks/SM\n",mode,N*F,blocks);
    }
    CHECK(cudaFree(offs));CHECK(cudaFree(src));CHECK(cudaFree(w));CHECK(cudaFree(x));CHECK(cudaFree(out));
    return 0;
}
