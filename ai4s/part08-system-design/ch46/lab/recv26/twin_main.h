// Compile only into a CPU twin. Independent integer oracle with guards around every allocation.
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <vector>
struct Box {
    int n;float* base;float* p;
    Box(int count):n(count){
        base=static_cast<float*>(AscendC::GmAlloc((n+64)*4));
        if(!base)std::abort();
        std::fill_n(base,n+64,-77777.f);p=base+32;
    }
    uint8_t* ptr(){return reinterpret_cast<uint8_t*>(p);}
    ~Box(){AscendC::GmFree(base);}
    void test(const std::vector<float>& want,const char* label){
        if(n!=int(want.size()))std::abort();
        for(int j=-32;j<n+32;++j){
            float ref=(j<0||j>=n)?-77777.f:want[j];
            if(p[j]!=ref){
                std::fprintf(stderr,"difference %s %d %.8g %.8g\n",label,j,p[j],ref);
                std::exit(7);
            }
        }
    }
};
int main(int argc,char**argv) {
    if(argc!=6)return 1;
    int pattern=std::atoi(argv[1]),mode=std::atoi(argv[2]),split=std::atoi(argv[3]);
    int copies=std::atoi(argv[4]),rotate=std::atoi(argv[5]);
    if(pattern<0||pattern>2||mode<0||mode>5||split<0||split>1||copies<1||copies>5||
        rotate<0||rotate>1||(mode==5&&(split||rotate)))return 2;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    int lens[3][8]={{17,17,17,17,18,18,18,18},{0,1,2,5,32,97,1,2},{0,0,0,0,0,140,0,0}};
    int cut=split?(pattern?5:4):-1;
    uint64_t code=0;int off[9]={0};
    for(int r=0;r<8;++r){off[r+1]=off[r]+lens[pattern][r];code|=uint64_t(off[r+1])<<(8*r);}
    const int ne=140*37*copies,nr=8*37*copies,nt=4*37*copies;
    Box input(ne),result(nr),tmp(nt),up(nr),dx(ne);
    std::vector<float> a(ne),z(nr,0),u(nr),ds(ne),part(nt,split?0.f:-77777.f);
    for(int j=0;j<ne;++j)a[j]=input.p[j]=float((j*13+7)%31-15)/8;
    for(int j=0;j<nr;++j)u[j]=up.p[j]=float((j*7+3)%17-8)/4;
    for(int i=0;i<copies;++i){
        for(int r=0;r<8;++r)for(int j=off[r];j<off[r+1];++j)for(int k=0;k<37;++k){
            int msg=(i*140+j)*37+k,line=(i*8+r)*37+k;
            z[line]+=a[msg];ds[msg]=u[line];
            if(r==cut){
                int id=0;while(j>=off[r]+(id+1)*lens[pattern][r]/4)++id;
                part[(4*i+id)*37+k]+=a[msg];
            }
        }
    }
    uint8_t* x=input.ptr();uint8_t* y=result.ptr();uint8_t* s=tmp.ptr();
    uint8_t* dy=up.ptr();uint8_t* back=dx.ptr();
    uint32_t c=copies;uint32_t row=uint32_t(cut);
    switch(mode){
        case 0:ICPU_RUN_KF(ReceiverOne,4,x,y,s,code,c,cut,rotate);break;
        case 1:ICPU_RUN_KF(ReceiverTwo,4,x,y,s,code,c,cut,rotate);break;
        case 2:ICPU_RUN_KF(ReceiverAhead,4,x,y,s,code,c,cut,rotate);break;
        case 3:ICPU_RUN_KF(ReceiverFence,4,x,y,s,code,c,cut,rotate);break;
        case 4:ICPU_RUN_KF(ReceiverTree,4,x,y,s,code,c,cut,rotate);break;
        case 5:ICPU_RUN_KF(ReceiverPage,2,x,y,code,c);break;
    }
    tmp.test(part,"partials");
    if(split){
        auto before=z;
        for(int i=0;i<copies;++i)std::fill_n(before.begin()+(8*i+cut)*37,37,-77777.f);
        result.test(before,"first");
        ICPU_RUN_KF(JoinFour,2,s,y,c,row);
    }
    result.test(z,"output");input.test(a,"input");tmp.test(part,"after");
    ICPU_RUN_KF(ReturnPage,2,dy,back,code,c);
    dx.test(ds,"adjoint");up.test(u,"upstream");
    std::printf("MATCH %d %d %d %d %d %d %d %d %.8g %.8g\n",pattern,mode,split,copies,rotate,nr,ne,5*64,z[5*37],z[nr-1]);
    return 0;
}
