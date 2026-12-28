// Optional SM90 validation. Reads the same binary fixtures written by gpu.py.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include "warp.cu"
#define TRY(v) do {auto status=(v); if(status!=cudaSuccess){fprintf(stderr,"%s %s\n",#v,cudaGetErrorString(status));return 1;}}while(0)
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    int cards=0;TRY(cudaGetDeviceCount(&cards));if(cards!=1)return 2;
    cudaDeviceProp p{};TRY(cudaGetDeviceProperties(&p,0));
    if(p.major!=9||p.minor!=0)return 2;
    FILE *f=fopen(argv[1],"rb");if(!f)return 2;
    constexpr int M=140,N=8,F=37;
    int *rows;float *values,*result,ref[N*F];
    TRY(cudaMallocManaged(&rows,M*sizeof(int)));
    TRY(cudaMallocManaged(&values,M*F*4));
    TRY(cudaMallocManaged(&result,N*F*4));
    for(int sample=0;sample<6;++sample){
        if(fread(rows,4,M,f)!=M||fread(values,4,M*F,f)!=M*F||fread(ref,4,N*F,f)!=N*F)return 3;
        for(int j=0;j<M;++j)if(rows[j]<0||rows[j]>=N)return 3;
        for(int k=0;k<2;++k) {
            TRY(cudaMemset(result,0,N*F*4));
            if(k==0)by_edge<<<(M*F+127)/128,128>>>(values,rows,result,M);
            else by_target<<<(F*((M+31)/32)+3)/4,128>>>(values,rows,result,M);
            TRY(cudaGetLastError());TRY(cudaDeviceSynchronize());
            for(int i=0;i<N*F;++i)if(result[i]!=ref[i])return 4;
            printf("checked sample %d route %d\n",sample,k);
        }
    }
    fclose(f);TRY(cudaFree(rows));TRY(cudaFree(values));TRY(cudaFree(result));
}
