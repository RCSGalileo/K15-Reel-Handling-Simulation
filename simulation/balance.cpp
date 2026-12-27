// Small dense weighted IK, using the same MuJoCo FK, orientation errors and Jacobians as solver.py.
#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>
#include <cstring>
using namespace std;
extern "C" int solve(const mjModel*m,mjData*d,double*q,const double*targets,const double*lim,int count,int iterations,double waist) {
    if(m->nv!=32 || count<1 || count>2) return 0;
    int n=6*count, b[2], ids[18], nv=0;
    double weights[18];
    if(waist>0) for(int k=0;k<4;k++) {ids[nv]=k;weights[nv++]=waist*(k==3?1.35:1);}
    for(int i=0;i<count;i++){
        b[i]=targets[9*i];int a=targets[9*i+1];
        for(int k=0;k<7;k++){ids[nv]=a+k;weights[nv++]=1;}
    }
    double lo[18],hi[18];
    for(int i=0;i<nv;i++){int k=ids[i];lo[i]=lim[k]+1e-5;hi[i]=lim[32+k]-1e-5;q[k]=clamp(q[k],lo[i],hi[i]);}
    const double tmax=.17450;
    double prev=1e5;int stuck=0;
    for(int j=0;j<iterations;j++){
        double jac[12*32],e[12],H[12][18],v[18];
        memcpy(d->qpos,q,32*sizeof(double));
        mj_kinematics(m,d);mj_comPos(m,d);
        for(int i=0;i<count;i++){
            int u=6*i,body=b[i];const double *p=targets+9*i+2;
            mju_sub3(e+u,p,d->xpos+3*body);
            double a[3];mju_subQuat(a,p+3,d->xquat+4*body);
            mju_mulMatVec3(e+u+3,d->xmat+9*body,a);
            mju_scl3(e+u+3,e+u+3,.32);
            mj_jacBody(m,d,jac+32*u,jac+32*(u+3),body);
        }
        double err=mju_dot(e,e,n);
        if(err<9e-12) return 1;
        if(err>prev*.9999)stuck++;else stuck=0;
        if(stuck>5)return 0;
        prev=err;
        double damping=clamp(err*.022,4e-6,.007);
        double pitch=q[0]-q[1]+q[2];
        bool blocked[18]={},tangent=false;
        for(int rep=0;rep<8;rep++){
            int freepitch=0;
            if(waist>0)for(int k=0;k<3;k++) freepitch+=!blocked[k];
            for(int a=0;a<n;a++){
                for(int k=0;k<nv;k++)H[a][k]=blocked[k]?0:jac[32*a+ids[k]]*weights[k]*(a%6<3?1:.32);
                if(tangent&&freepitch){
                    double t=(H[a][0]-H[a][1]+H[a][2])/freepitch;
                    for(int k=0;k<3;k++)if(!blocked[k])H[a][k]-=(k==1?-t:t);
                }
            }
            double M[144],x[12];
            for(int a=0;a<n;a++)for(int c=0;c<=a;c++)M[a*n+c]=mju_dot(H[a],H[c],nv)+(a==c?damping:0);
            mju_cholFactor(M,n,1e-12);mju_cholSolve(x,M,e,n);
            bool redo=false;
            for(int k=0;k<nv;k++){
                double w=0;for(int a=0;a<n;a++)w+=H[a][k]*x[a];
                v[k]=weights[k]*w;
                if(!blocked[k]&&((q[ids[k]]<=lo[k]+1e-7&&v[k]<0)||(q[ids[k]]>=hi[k]-1e-7&&v[k]>0))){blocked[k]=true;redo=true;}
            }
            if(waist>0&&!tangent&&abs(pitch)>=tmax-1e-7&&pitch*(v[0]-v[1]+v[2])>0)tangent=redo=true;
            if(!redo)break;
        }
        double scale=1;
        for(int k=0;k<nv;k++)scale=max(scale,abs(v[k])/.32);
        for(int k=0;k<nv;k++)q[ids[k]]=clamp(q[ids[k]]+v[k]/scale,lo[k],hi[k]);
        if(waist>0)for(int j=0;j<3;j++){
            double t=q[0]-q[1]+q[2],diff=t-clamp(t,-tmax,tmax);
            if(abs(diff)<1e-10)break;
            int f=0;
            for(int k=0;k<3;k++)f+=((k==1?-diff:diff)>0?q[k]>lo[k]:q[k]<hi[k]);
            if(!f)break;
            for(int k=0;k<3;k++)q[k]=clamp(q[k]-(k==1?-diff:diff)/f,lo[k],hi[k]);
        }
    }
    return 0;
}
