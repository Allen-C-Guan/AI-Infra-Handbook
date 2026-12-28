// C++20, one planning thread. Concurrent executions use disjoint, equally aligned arrays.
#include <fftw3.h>
#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>
using Clock=std::chrono::steady_clock;
double micros(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}
void require(bool v){if(!v)throw std::runtime_error("layout or numerical verification failed");}
constexpr int B=64, rounds=19, repeat=32;
struct Storage {
    int n,k,step,dist;
    float *x,*y;
    fftwf_complex *f;
    Storage(int len,bool woven):n(len),k(n/2+1),step(woven?B:1),dist(woven?1:n){
        x=fftwf_alloc_real(n*B);y=fftwf_alloc_real(n*B);f=fftwf_alloc_complex(k*B);
        require(x&&y&&f);
    }
    Storage(const Storage&)=delete;
    ~Storage(){fftwf_free(x);fftwf_free(y);fftwf_free(f);}
    int shift(int j,int e)const{return (7*j+e)%n;}
    void fill(int e){
        std::fill_n(x,n*B,0);
        for(int j=0;j<B;j++)x[j*dist+shift(j,e)*step]=1;
    }
    double check(int e){
        double worst=0;
        for(int j=0;j<B;j++)for(int m=0;m<k;m++){
            double angle=-2*std::acos(-1.)*m*shift(j,e)/n;
            auto &z=f[j*k+m];
            double err=std::hypot(z[0]-std::cos(angle),z[1]-std::sin(angle));
            require(std::isfinite(err)&&err<2e-5);
            worst=std::max(worst,err);
        }
        return worst;
    }
    double inverse(){
        double worst=0;
        for(int j=0;j<B*n;j++){
            double err=std::abs(double(y[j])/n-x[j]);
            require(std::isfinite(err)&&err<2e-5);
            worst=std::max(worst,err);
        }
        return worst;
    }
};
struct Pair {
    fftwf_plan r,i;
    Pair(Storage &a,unsigned flags){
        int shape[]={a.n},half[]={a.k};
        r=fftwf_plan_many_dft_r2c(1,shape,B,a.x,shape,a.step,a.dist,a.f,half,1,a.k,flags);
        i=fftwf_plan_many_dft_c2r(1,shape,B,a.f,half,1,a.k,a.y,shape,a.step,a.dist,flags);
        require(r&&i);
    }
    Pair(const Pair&)=delete;
    ~Pair(){fftwf_destroy_plan(i);fftwf_destroy_plan(r);}
};
void test(int n,bool interleaved,unsigned flags){
    fftwf_forget_wisdom();
    Storage a(n,interleaved);
    auto t=Clock::now();Pair plan(a,flags);
    double prepare=micros(t);
    std::printf("{\"n\":%d,\"step\":%d,\"dist\":%d,\"k\":%d,\"measure\":%d,\"plan_us\":%.3f,\"first\":[",n,a.step,a.dist,a.k,int(flags==FFTW_MEASURE),prepare);
    double out=0,back=0;
    for(int j=0;j<rounds+1;j++){
        a.fill(j+1);auto s=Clock::now();fftwf_execute(plan.r);double forward=micros(s);
        out=std::max(out,a.check(j+1));
        // C2R may destroy the frequency input. Check it above and regenerate each round.
        s=Clock::now();fftwf_execute(plan.i);double inverse=micros(s);
        back=std::max(back,a.inverse());
        if(!j)std::printf("%.3f,%.3f],\"samples\":[",forward,inverse);
        else std::printf("%s[%.3f,%.3f]",j>1?",":"",forward,inverse);
    }
    std::printf("],\"err\":[%.10g,%.10g]}",out,back);
}
void threaded(int seed){
    Storage a(512,false),b(512,false);
    Pair h(a,FFTW_ESTIMATE);
    require(fftwf_alignment_of(a.x)==fftwf_alignment_of(b.x));
    require(fftwf_alignment_of((float*)a.f)==fftwf_alignment_of((float*)b.f));
    std::mutex gate;
    std::mt19937 gen(seed);
    std::printf("{\"repeats\":%d,\"windows\":[",repeat);
    auto many=[&](Storage& q){
        for(int i=0;i<repeat;i++)fftwf_execute_dft_r2c(h.r,q.x,q.f);
    };
    int j=0;
    for(int r=0;r<rounds;r++){
        std::array<int,3> order={0,1,2};std::shuffle(order.begin(),order.end(),gen);
        for(int op:order){
            ++j;a.fill(j);b.fill(j+1);
            std::barrier start(3),done(3);
            std::array<double,2> waiting{},busy{};
            auto worker=[&](int slot){
                start.arrive_and_wait();
                auto t0=Clock::now();
                std::unique_lock<std::mutex> lock(gate,std::defer_lock);
                if(op==1)lock.lock();
                waiting[slot]=micros(t0);
                t0=Clock::now();
                if(op==0){if(!slot){many(a);many(b);}}
                else many(slot?b:a);
                busy[slot]=micros(t0);
                if(lock.owns_lock())lock.unlock();
                done.arrive_and_wait();
            };
            std::thread w0(worker,0),w1(worker,1);
            auto t0=Clock::now();
            start.arrive_and_wait();done.arrive_and_wait();
            double wall=micros(t0);
            w0.join();w1.join();
            double err=std::max(a.check(j),b.check(j+1));
            std::printf("%s[%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.10g]",j==1?"":",",r,op,wall,waiting[0],waiting[1],busy[0],busy[1],err);
        }
    }
    std::printf("]}");
}
int main(int argc,char**argv){
    require(argc==2);
    std::printf("{\"version\":\"%s\",\"batch\":%d,\"cases\":[",fftwf_version,B);
    int count=0;
    for(int n:{480,512,513})for(bool interleaved:{false,true})for(unsigned f:{FFTW_ESTIMATE,FFTW_MEASURE}){
        if(count++)std::printf(",");
        test(n,interleaved,f);
    }
    std::printf("],\"concurrent\":");
    threaded(std::atoi(argv[1]));fftwf_cleanup();
    std::printf("}\n");
}
