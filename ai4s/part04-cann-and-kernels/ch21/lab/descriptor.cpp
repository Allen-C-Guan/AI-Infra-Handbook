// Chapter 21: one CSR descriptor, two value sets. Compile and link without a device.
// Run --verify only with one assigned and compatible CUDA device visible.
#include <cusparse.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#define CUDA(x) do {auto e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e));return 2;}} while(0)
#define SP(x) do {auto e=(x); if(e!=CUSPARSE_STATUS_SUCCESS){std::fprintf(stderr,"line %d: %s\n",__LINE__,cusparseGetErrorString(e));return 3;}} while(0)
int main(int argc,char **argv){
    constexpr int N=5,F=3,K=5;
    int ptr[N+1]={0,0,2,4,5,5}, col[K]={1,2,0,3,1};
    float vals[K]={4,-1,3,-1,0};
    // Column major: first feature, second feature, appended ones.
    float x[N*F]={1,2,5,6,3, 4,1,-1,7,9, 1,1,1,1,1},out[N*F]{};
    for(int k=0;k<2;++k){
        vals[4]=float(k);
        std::fill_n(out,N*F,0.f);
        for(int i=0;i<N;++i)for(int j=ptr[i];j<ptr[i+1];++j)
            for(int c=0;c<F;++c)out[i+N*c]+=vals[j]*x[col[j]+N*c];
        if(out[3]-out[3+2*N]*x[3]!=-4*k||out[3+N]-out[3+2*N]*x[3+N]!=-6*k)return 1;
    }
    std::printf("header %d.%d.%d.%d, host check passed\n",CUSPARSE_VER_MAJOR,CUSPARSE_VER_MINOR,CUSPARSE_VER_PATCH,CUSPARSE_VER_BUILD);
    if(argc==1)return 0;
    if(argc!=2||std::strcmp(argv[1],"--verify"))return 1;
    int count=0;CUDA(cudaGetDeviceCount(&count));if(count!=1)return 2;
    int *p,*q;float *a,*b,*c;
    CUDA(cudaMalloc((void**)&p,sizeof(ptr)));CUDA(cudaMalloc((void**)&q,sizeof(col)));
    CUDA(cudaMalloc((void**)&a,sizeof(vals)));CUDA(cudaMalloc((void**)&b,sizeof(x)));CUDA(cudaMalloc((void**)&c,sizeof(out)));
    vals[4]=0;
    CUDA(cudaMemcpy(p,ptr,sizeof(ptr),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(q,col,sizeof(col),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(a,vals,sizeof(vals),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(b,x,sizeof(x),cudaMemcpyHostToDevice));
    CUDA(cudaMemset(c,0,sizeof(out)));
    cusparseHandle_t h;SP(cusparseCreate(&h));
    cusparseSpMatDescr_t A;cusparseDnMatDescr_t B,C;
    SP(cusparseCreateCsr(&A,N,N,K,p,q,a,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_32F));
    SP(cusparseCreateDnMat(&B,N,F,N,b,CUDA_R_32F,CUSPARSE_ORDER_COL));
    SP(cusparseCreateDnMat(&C,N,F,N,c,CUDA_R_32F,CUSPARSE_ORDER_COL));
    auto op=CUSPARSE_OPERATION_NON_TRANSPOSE;
    auto alg=CUSPARSE_SPMM_CSR_ALG1;
    float alpha=1,beta=0;
    size_t bytes=0;
    SP(cusparseSpMM_bufferSize(h,op,op,&alpha,A,B,&beta,C,CUDA_R_32F,alg,&bytes));
    void* work=nullptr;
    if(bytes)CUDA(cudaMalloc(&work,bytes));
    SP(cusparseSpMM_preprocess(h,op,op,&alpha,A,B,&beta,C,CUDA_R_32F,alg,work));
    for(int k=0;k<2;++k){
        vals[4]=float(k);
        if(k)CUDA(cudaMemcpy(a,vals,sizeof(vals),cudaMemcpyHostToDevice));
        SP(cusparseSpMM(h,op,op,&alpha,A,B,&beta,C,CUDA_R_32F,alg,work));
        CUDA(cudaMemcpy(out,c,sizeof(out),cudaMemcpyDeviceToHost));
        float expected[N*F]={0,3,-3,2.f*k,0, 0,5,5,1.f*k,0, 0,3,2,1.f*k,0};
        for(int j=0;j<N*F;++j)if(out[j]!=expected[j])return 4;
        std::printf("values %d verified, workspace %zu bytes\n",k,bytes);
    }
    SP(cusparseDestroyDnMat(C));SP(cusparseDestroyDnMat(B));SP(cusparseDestroySpMat(A));SP(cusparseDestroy(h));
    if(work)CUDA(cudaFree(work));
    CUDA(cudaFree(c));CUDA(cudaFree(b));CUDA(cudaFree(a));CUDA(cudaFree(q));CUDA(cudaFree(p));
    return 0;
}
