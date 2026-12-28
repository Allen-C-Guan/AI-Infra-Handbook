/* Verify DMDA exchange coverage and the transpose count. No stencil reads invalid corners. */
#include <petscdmda.h>

static PetscErrorCode probe(DMDAStencilType kind)
{
  DM da;
  Vec x,l,sum;
  PetscMPIInt r;
  PetscInt i,j,x0,y0,m,n,gx,gy,gm,gn,same=0,changed=0;
  PetscScalar **values, **view,total,sample=-1;
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD,&r));
  PetscCall(DMDACreate2d(PETSC_COMM_WORLD,DM_BOUNDARY_NONE,DM_BOUNDARY_NONE,kind,8,8,2,2,1,2,NULL,NULL,&da));
  PetscCall(DMSetUp(da));
  PetscCall(DMDAGetCorners(da,&x0,&y0,NULL,&m,&n,NULL));
  PetscCall(DMDAGetGhostCorners(da,&gx,&gy,NULL,&gm,&gn,NULL));
  PetscCall(DMCreateGlobalVector(da,&x));
  PetscCall(VecDuplicate(x,&sum));
  PetscCall(DMCreateLocalVector(da,&l));
  PetscCall(DMDAVecGetArray(da,x,&values));
  for(j=y0;j<y0+n;j++)for(i=x0;i<x0+m;i++)values[j][i]=1+8*j+i;
  PetscCall(DMDAVecRestoreArray(da,x,&values));
  PetscCall(VecSet(l,-9.0));
  PetscCall(DMGlobalToLocalBegin(da,x,INSERT_VALUES,l));
  PetscCall(DMGlobalToLocalEnd(da,x,INSERT_VALUES,l));
  /* Count locations still holding our sentinel. Never consume it as a field value. */
  PetscCall(DMDAVecGetArrayRead(da,l,&view));
  for(j=gy;j<gy+gn;j++)for(i=gx;i<gx+gm;i++){
    if(view[j][i]==-9.0)same++;
    else{
      PetscCheck(view[j][i]==1+8*j+i,PETSC_COMM_SELF,PETSC_ERR_PLIB,"Incorrect coordinate");
      changed++;
    }
  }
  PetscCall(DMDAVecRestoreArrayRead(da,l,&view));
  PetscCall(VecSet(l,1.0));
  PetscCall(VecSet(sum,0.0));
  PetscCall(DMLocalToGlobalBegin(da,l,ADD_VALUES,sum));
  PetscCall(DMLocalToGlobalEnd(da,l,ADD_VALUES,sum));
  PetscCall(VecSum(sum,&total));
  if(x0==4 && y0==4) {
    PetscCall(DMDAVecGetArrayRead(da,sum,&view));
    sample=view[4][4];
    PetscCall(DMDAVecRestoreArrayRead(da,sum,&view));
  }
  PetscCall(PetscSynchronizedPrintf(PETSC_COMM_WORLD,
    "{\"type\":\"%s\",\"rank\":%d,\"xy\":[%d,%d],\"widths\":[%d,%d],\"written\":%d,\"unchanged\":%d,\"sum\":%d,\"point44\":%d}\n",
    (kind==DMDA_STENCIL_STAR?"STAR":"BOX"),(int)r,(int)x0,(int)y0,(int)gm,(int)gn,(int)changed,(int)same,(int)total,(int)sample));
  PetscCall(PetscSynchronizedFlush(PETSC_COMM_WORLD,PETSC_STDOUT));
  PetscCall(VecDestroy(&sum));
  PetscCall(VecDestroy(&l));
  PetscCall(VecDestroy(&x));
  PetscCall(DMDestroy(&da));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc,char **argv)
{
  PetscCall(PetscInitialize(&argc,&argv,NULL,NULL));
  PetscCall(probe(DMDA_STENCIL_STAR));
  PetscCall(probe(DMDA_STENCIL_BOX));
  PetscCall(PetscFinalize());
  return 0;
}
