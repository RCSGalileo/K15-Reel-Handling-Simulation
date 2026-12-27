#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cstring>
// Uniform per-joint sampling identical to Planner.samples. Return first forbidden contact.
extern "C" int verify(const mjModel* m,mjData* d,const mjModel* ro,mjData* rd,
 const double* knots,int nk,int grip,double offset,const double* anchor,
 const int* tag,int mask,int support,double* hit,double step){
 int frames=0;
 for(int i=0;i<nk;i++){
  const double* b=knots+32*i; const double* a=i?b-32:b;
  int n=i?0:1;
  for(int j=0;j<32;j++)n=std::max(n,(int)std::ceil(std::abs(a[j]-b[j])/step));
  for(int t=1;t<=n;t++){
   frames++;
   double* q=d->qpos;
   if(t==n)memcpy(q,b,32*sizeof(double));
   else for(int j=0;j<32;j++)q[j]=a[j]+(b[j]-a[j])*(double(t)/n);
   if(grip<0)memcpy(q+32,anchor,7*sizeof(double));
   else {
    memcpy(rd->qpos,q,32*sizeof(double));mj_kinematics(ro,rd);
    const double *o=rd->xmat+9*grip;
    for(int j=0;j<3;j++)q[32+j]=rd->xpos[3*grip+j]+offset*o[j*3+2];
    double rot[9];mju_mulMatMatT(rot,o,anchor,3,3,3);mju_mat2Quat(q+35,rot);
   }
   mj_fwdPosition(m,d);
   for(int c=0;c<d->ncon;c++){
    auto& co=d->contact[c]; if(co.dist>0) continue;
    int x=co.geom[0],y=co.geom[1];if(tag[x]==4)std::swap(x,y);
    if(tag[y]==4 && ((x==support && co.dist>=-.00006)||((tag[x]&mask)&&co.dist>=-.000055)))continue;
    hit[0]=x;hit[1]=y;hit[2]=co.dist*1000;
    return -frames;
   }
  }
 }
 return frames;
}
