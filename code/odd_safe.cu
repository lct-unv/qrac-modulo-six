#include "arith.cuh"
#include <initializer_list>
__device__ I p[4][1025],part[4096];
__device__ int sizev[4],countv[4],bad;
__device__ I num(double x){return {x,x};}
__device__ I ratio(double a,double b){return {__ddiv_rd(a,b),__ddiv_ru(a,b)};}
__device__ I root(I x){return {__dsqrt_rd(x.l),__dsqrt_ru(x.h)};}
__device__ I pos(I a,I b){return {low(a.l,b.l),mul(a.h,b.h)};}
__global__ void init(int f,int m){
 int i=threadIdx.x;
 int r=f==1?m:(i==3?0:(f==2&&i==0?2*m:m));
 sizev[i]=r;countv[i]=f==1?r+1:r/2+1;
 I w={ldexp(1.,-r),ldexp(1.,-r)},mass={};
 for(int j=0;j<=r/2;j++){
   I t=pos(w,num(j*2==r?1:2));mass=mass+t;
   if(f==1)p[i][j]=p[i][r-j]=w;else p[i][j]=t;
   w=pos(w,ratio(r-j,j+1));
 }
 if(!(mass.l<=1&&mass.h>=1&&mass.h-mass.l<1e-11))atomicAdd(&bad,1);
}
__device__ I reduce(I x){
 __shared__ I a[256];int i=threadIdx.x;
 a[i]=x;__syncthreads();
 for(int k=128;k;k/=2){if(i<k)a[i]=a[i]+a[i+k];__syncthreads();}
 return a[0];
}
__device__ I shear[4096],other[4608];
__global__ void calc(int m){
 int d=m/2+1;
 I a={},b={},c={};
 for(int id=blockIdx.x*256+threadIdx.x;id<d*d*d;id+=4096*256){
  int i=id%d,j=id/d%d,k=id/d/d;
  if(j>i||k>j)continue;
  int x=m-2*i,y=m-2*j,z=m-2*k;
  x*=x;y*=y;z*=z;int q=x+y+z;
  I w=pos(num(i==k?1:(i==j||j==k?3:6)),pos(p[0][i],pos(p[1][j],p[2][k])));
  I r=root(num(q)); I inv={__ddiv_rd(1.,r.h),__ddiv_ru(1.,r.l)};
  I g=pos(w,pos(inv,ratio(1,3.*m*q)));
  double h=1.*x*y+1.*x*z+1.*y*z;
  b=b+pos(g,num(2*h));
  // average over 6 permutations, multiply split curvature by -1
  // sum X^2 (X^2 + Z^2) over cyclic assignment = q^2-h
  I A=num(1.*m*q)*num(q)+num(-2.*m*m*q-h);
  a=a+g*A*ratio(1,m-1);
  // independently condition two opposite signs: P=1/2, X from m-2
  I u={};
  int idx[]={i,j,k},sq[]={x,y,z};
  for(int l=0;l<3;l++){
   int t=idx[l];if(!t)continue;
   I v=pos(other[t-1],pos(p[0][idx[(l+1)%3]],p[0][idx[(l+2)%3]]));
   u=u+pos(v,num(q+sq[l]));
  }
  I v=pos(pos(inv,ratio(i==k?1:(i==j||j==k?3:6),6.*q)),u);
  c=c+pos(w,pos(r,ratio(1,3.*m)))+-v;
 }
 I s=reduce(a);__syncthreads();I t=reduce(b);__syncthreads();I v=reduce(c);
 if(!threadIdx.x){part[blockIdx.x]=s;shear[blockIdx.x]=t;other[blockIdx.x+512]=v;}
}
__global__ void prep(int m){
 m-=2;I w=num(ldexp(1.,-m));
 for(int j=0;j<=m/2;j++){other[j]=pos(w,num(2));w=pos(w,ratio(m-j,j+1));}
}
__global__ void report(int m){
 I a={},b={},c={};
 for(int i=threadIdx.x;i<4096;i+=256){a=a+part[i];b=b+shear[i];c=c+other[i+512];}
 I s=reduce(a);__syncthreads();I t=reduce(b);__syncthreads();I v=reduce(c);
 if(threadIdx.x)return;
 if(!(s.l>0&&t.l>0&&s.h>=s.l&&t.h>=t.l&&s.l<=v.h&&v.l<=s.h&&v.l>0))bad++;
 I u=pos(s,pos(num(m),root(num(m))));
 printf("m=%d n=%d minusSplit=[%.16g,%.16g] minusShear=[%.16g,%.16g] scaled=[%.13g,%.13g] errors=%d\n",m,3*m,s.l,s.h,t.l,t.h,u.l,u.h,bad);
}
int main(){
 for(int m=3;m<=1023;m+=2){
  init<<<1,4>>>(0,m);prep<<<1,1>>>(m);calc<<<4096,256>>>(m);report<<<1,256>>>(m);
  if(cudaGetLastError()||cudaDeviceSynchronize())return 2;
 }
 int e;if(cudaMemcpyFromSymbol(&e,bad,4))return 2;return e!=0;
}
