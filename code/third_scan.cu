#include "arith.cuh"
constexpr int N=125;
__device__ I p[N+1][N+1],scores[N+1][N+1],planes[N+1][N+1];
__device__ unsigned bad;
__device__ I n(double x){return {x,x};}
__device__ I rat(int a,int b){return {__ddiv_rd(a,b),__ddiv_ru(a,b)};}
__device__ I root(I x){return {__dsqrt_rd(fmax(0.,x.l)),__dsqrt_ru(x.h)};}
__device__ I pos(I x,I y){return {low(x.l,y.l),mul(x.h,y.h)};}
__global__ void table(){
 p[0][0]=n(1);
 for(int i=1;i<=N;i++)for(int j=0;j<=i;j++)
  p[i][j]=pos(n(.5),p[i-1][j]+(j?p[i-1][j-1]:n(0)));
}
__device__ I reduce(I x){
 __shared__ I a[256];int i=threadIdx.x;
 a[i]=x;__syncthreads();
 for(int k=128;k;k/=2){if(i<k)a[i]=a[i]+a[i+k];__syncthreads();}
 return a[0];
}
__global__ void orth(int t){
 int a=blockIdx.x,b=blockIdx.y,c=t-a-b;
 if(a>b||b>c)return;
 I s={};
 for(int i=threadIdx.x;i<(a+1)*(b+1)*(c+1);i+=256){
  int j=i%(a+1),k=i/(a+1)%(b+1),l=i/(a+1)/(b+1);
  int x=a-2*j,y=b-2*k,z=c-2*l;
  s=s+pos(root(n(x*x+y*y+z*z)),pos(p[a][j],pos(p[b][k],p[c][l])));
 }
 I v=reduce(s);if(!threadIdx.x)scores[a][b]=v;
}
__global__ void alt(int t){
 int z=2*(t/6)+1,l=t-z,a=blockIdx.x,b=blockIdx.y,c=l-a-b;
 if(!a||a>b||b>c||2*c>=l)return;
 int m[]={a,b,c,z};I scale[3],proj[3];
 for(int i=0;i<3;i++){
  scale[i]=rat(l,2*m[i]);proj[i]=root(rat(l-2*m[i],2*m[i]));
 }
 I s={};
 for(int i=threadIdx.x;i<(a+1)*(b+1)*(c+1)*(z+1);i+=256){
  int j=i;I h={},q={},w=n(1);
  for(int k=0;k<4;k++){
   int r=j%(m[k]+1);j/=m[k]+1;int x=m[k]-2*r;
   w=pos(w,p[m[k]][r]);
   if(k<3){h=h+proj[k]*n(x);q=q+pos(scale[k],n(x*x));}
   else q=q+n(x*x);
  }
  s=s+pos(w,root(q+-(h*h)));
 }
 I v=reduce(s);if(!threadIdx.x)planes[a][b]=v;
}
__global__ void report(int t){
 I best={};int x=0,y=0,count=0;
 for(int a=0;3*a<=t;a++)for(int b=a;b<=(t-a)/2;b++){
   I v=scores[a][b];count++;
   if(!(v.l>0&&v.h>=v.l&&isfinite(v.h)))bad++;
   if(v.l>best.l){best=v;x=a;y=b;}
 }
 for(int a=0;3*a<=t;a++)for(int b=a;b<=(t-a)/2;b++)
   if((a!=x||b!=y)&&!(scores[a][b].h<best.l))bad++;
 int z=2*(t/6)+1,l=t-z,u=0,v=0;I four={};
 for(int a=1;3*a<=l;a++)for(int b=a;2*b<=l-a;b++){
   if(2*(l-a-b)>=l)continue;
   I r=planes[a][b];
   if(!(r.l>0&&r.l<=r.h&&isfinite(r.h)))bad++;
   if(r.l>four.l){four=r;u=a;v=b;}
 }
 I d=(four+-best)*rat(1,2*t);
 if(!(d.l<=d.h&&(d.l>0||d.h<0)))bad++;
 printf("n=%d mod=%d triples=%d best=%d,%d,%d axes=%d,%d,%d,%d dP=[%.14g,%.14g] win=%d errors=%u\n",t,t%6,count,x,y,t-x-y,z,u,v,l-u-v,d.l,d.h,d.l>0,bad);
}
int main(){
 table<<<1,1>>>();if(cudaGetLastError())return 2;
 for(int t=12;t<=N;t++){
  orth<<<dim3(t/3+1,t/2+1),256>>>(t);if(cudaGetLastError())return 2;
  alt<<<dim3(t/3+1,t/2+1),256>>>(t);if(cudaGetLastError())return 2;
  report<<<1,1>>>(t);if(cudaGetLastError())return 2;
 }
 unsigned e;if(cudaDeviceSynchronize()||cudaMemcpyFromSymbol(&e,bad,4))return 2;
 return e!=0;
}
