/* Link the executable against a shared FFTW MPI. Count public MPI calls by direction. */
#include <fftw3-mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef struct {int fixed,variable,pairs,bytes[4];} Counter;
static int observing=0;
static Counter stats[2];
static void sent(MPI_Comm c,MPI_Datatype t,int peer,int count){
    int me,n,b;
    PMPI_Comm_rank(c,&me); PMPI_Comm_size(c,&n);
    if(n!=4||peer<0||peer>=n)MPI_Abort(c,8);
    PMPI_Type_size(t,&b);
    stats[observing-1].bytes[peer]+=count*b;
}
int MPI_Alltoall(const void *s,int n,MPI_Datatype a,void *d,int m,MPI_Datatype b,MPI_Comm c){
    if(observing){
        stats[observing-1].fixed++;
        for(int i=0;i<4;i++)sent(c,a,i,n);
    }
    return PMPI_Alltoall(s,n,a,d,m,b,c);
}
int MPI_Alltoallv(const void *s,const int *n,const int *u,MPI_Datatype a,
                  void *d,const int *m,const int *v,MPI_Datatype b,MPI_Comm c){
    if(observing){
        stats[observing-1].variable++;
        for(int i=0;i<4;i++) sent(c,a,i,n[i]);
    }
    return PMPI_Alltoallv(s,n,u,a,d,m,v,b,c);
}
int MPI_Sendrecv(const void *s,int n,MPI_Datatype a,int dest,int lab,
                 void *d,int m,MPI_Datatype b,int src,int other,MPI_Comm c,MPI_Status *status){
    if(observing){stats[observing-1].pairs++;sent(c,a,dest,n);}
    return PMPI_Sendrecv(s,n,a,dest,lab,d,m,b,src,other,c,status);
}
static void init(float *u,ptrdiff_t alloc,int xl,int x0,int y,int z){
    for(int i=0;i<2*alloc;i++)u[i]=-77;
    for(int i=0;i<xl;i++)for(int j=0;j<y;j++)for(int k=0;k<z;k++)
        u[(i*y+j)*2*(z/2+1)+k]=(i+x0==1 && j==4 && k==3);
}
static void run(int r,int X,int Y,int Z,int swap){
    int K=Z/2+1;
    ptrdiff_t x,x0,y,y0;
    ptrdiff_t a=fftwf_mpi_local_size_3d_transposed(X,Y,K,MPI_COMM_WORLD,&x,&x0,&y,&y0);
    float *u=fftwf_alloc_real(2*a);
    fftwf_complex *v=fftwf_alloc_complex(a);
    if(!u||!v)MPI_Abort(MPI_COMM_WORLD,6);
    double start=MPI_Wtime();
    fftwf_plan f=fftwf_mpi_plan_dft_r2c_3d(X,Y,Z,u,v,MPI_COMM_WORLD,
            FFTW_ESTIMATE|(swap?FFTW_MPI_TRANSPOSED_OUT:0));
    fftwf_plan b=fftwf_mpi_plan_dft_c2r_3d(X,Y,Z,v,u,MPI_COMM_WORLD,
            FFTW_ESTIMATE|(swap?FFTW_MPI_TRANSPOSED_IN:0));
    double create_us=(MPI_Wtime()-start)*1e6;
    if(!f||!b)MPI_Abort(MPI_COMM_WORLD,2);
    if(!r) {
        char name[100];
        snprintf(name,sizeof(name),"plan-%d-%d-%d-%d.txt",X,Y,Z,swap);
        FILE *stream=fopen(name,"w");if(!stream)MPI_Abort(MPI_COMM_WORLD,4);
        fftwf_fprint_plan(f,stream);fputc('\n',stream);
        fftwf_fprint_plan(b,stream);fputc('\n',stream);fclose(stream);
    }
    for(int p=0;p<2;p++)stats[p]=(Counter){0};
    double err[3]={0},freq=0,energy=0;
    for(int mode=0;mode<3;mode++){
        init(u,a,(int)x,(int)x0,Y,Z);
        observing=mode==0?1:0;
        fftwf_execute(f);observing=0;
        for(int i=0;i<(swap?y:x);i++)for(int j=0;j<(swap?X:Y);j++)for(int k=0;k<K;k++){
            int kx=swap?j:i+x0,ky=swap?i+y0:j;
            int t=(i*(swap?X:Y)+j)*K+k;
            double angle=-2*acos(-1.)*(kx/(double)X+ky*4./Y+k*3./Z);
            double re=v[t][0],im=v[t][1];
            if(!mode){
                freq=fmax(freq,hypot(re-cos(angle),im-sin(angle)));
                energy+=re*re+im*im;
            }
            /* mode 2: a consumer still thinks the second memory axis is ky */
            if((mode==1 && ky!=0)||(mode==2 && j!=0))v[t][0]=v[t][1]=0;
        }
        observing=mode==0?2:0;
        fftwf_execute(b);observing=0;
        for(int i=0;i<x;i++)for(int j=0;j<Y;j++)for(int k=0;k<Z;k++){
            double value=u[(i*Y+j)*2*K+k]/(double)(X*Y*Z);
            double target=(i+x0==1&&k==3)?(mode?1./Y:(j==4)):0;
            err[mode]=fmax(err[mode],fabs(value-target));
        }
    }
    if(err[0]>1e-5||err[1]>1e-5||freq>1e-5)MPI_Abort(MPI_COMM_WORLD,3);
    double local[11]={x,x0,y,y0,a,create_us,energy,freq,err[0],err[1],err[2]};
    double all[4][11]; Counter events[4][2];
    MPI_Gather(local,11,MPI_DOUBLE,all,11,MPI_DOUBLE,0,MPI_COMM_WORLD);
    MPI_Gather(stats,sizeof(stats),MPI_BYTE,events,sizeof(stats),MPI_BYTE,0,MPI_COMM_WORLD);
    if(!r)for(int j=0;j<4;j++){
        printf("%d %d %d %d %d",X,Y,Z,swap,j);
        for(int i=0;i<11;i++)printf(" %.10g",all[j][i]);
        for(int i=0;i<2;i++){
            Counter q=events[j][i];
            printf(" %d %d %d",q.fixed,q.variable,q.pairs);
            for(int t=0;t<4;t++)printf(" %d",q.bytes[t]);
        }
        puts("");
    }
    fftwf_destroy_plan(f);fftwf_destroy_plan(b);
    fftwf_free(u);fftwf_free(v);
}
int main(int argc,char **argv){
    MPI_Init(&argc,&argv);
    int r,n;
    MPI_Comm_rank(MPI_COMM_WORLD,&r);
    MPI_Comm_size(MPI_COMM_WORLD,&n);
    if(n!=4)MPI_Abort(MPI_COMM_WORLD,1);
    fftwf_mpi_init();
    for(int t=0;t<=1;t++){
        for(int z=7;z<=9;z++)run(r,4,6,z,t);
        run(r,16,24,32,t);
    }
    fftwf_mpi_cleanup();MPI_Finalize();return 0;
}
