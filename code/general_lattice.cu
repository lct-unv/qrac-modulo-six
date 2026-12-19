#include "arith.cuh"
constexpr int K=1024;
__device__ I part[4][4096];
__device__ I divide(double a,double b){return {__ddiv_rd(a,b),__ddiv_ru(a,b)};}
__device__ I reduce(I x){
 __shared__ I a[256];int i=threadIdx.x;
 __syncthreads();a[i]=x;__syncthreads();
 for(int k=128;k;k/=2){if(i<k)a[i]=a[i]+a[i+k];__syncthreads();}
 I y=a[0];__syncthreads();return y;
}
__global__ void lattice(){
 I v[4]={};
 for(int id=blockIdx.x*256+threadIdx.x;id<(K+1)*(K+1)*(K+1);id+=4096*256){
  int x=id%(K+1),y=id/(K+1)%(K+1),z=id/((K+1)*(K+1));
  if(!id)continue;
  double q=x*x+y*y+z*z;
  I t=divide(1<<((x>0)+(y>0)+(z>0)),q*q);
  int a[]={0,x,x+y,x+y+z};
  for(int j=0;j<4;j++)v[j]=v[j]+(a[j]%2?-t:t);
 }
 for(int j=0;j<4;j++){I t=reduce(v[j]);if(!threadIdx.x)part[j][blockIdx.x]=t;}
}
__global__ void report(){
 I pi={0x1.921fb54442d18p+1,0x1.921fb54442d19p+1};
 I p=pi*pi*pi*pi,h={__ddiv_rd(9.,p.h),__ddiv_ru(9.,p.l)};
 for(int j=0;j<4;j++){
  I s={};for(int i=threadIdx.x;i<4096;i+=256)s=s+part[j][i];
  I t=reduce(s);
  if(!threadIdx.x){
   I base=divide(81,315)+-divide(1215*41,288*945);
   if(j==1||j==2)base=base+-divide(1,10);
   I tail={-26./K,26./K};
   I b=base+-(t+tail)*h;
   printf("odd=%d K=%d limit=[%.17g,%.17g]\n",j,K,b.l,b.h);
  }
 }
}
int main(){
 lattice<<<4096,256>>>();if(cudaGetLastError())return 2;
 report<<<1,256>>>();return cudaGetLastError()||cudaDeviceSynchronize();
}
