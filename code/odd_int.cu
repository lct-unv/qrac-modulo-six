#include <cstdio>
#include <cuda_runtime.h>
using Z=__int128;
using L=unsigned long long;
__device__ unsigned bad;
__global__ void exact(){
 for(int m=3;m<=15;m+=2){
  L w[16]={1};
  for(int i=1;i<=m;i++)w[i]=w[i-1]*(m+1-i)/i;
  Z sum=0;
  for(int i=0;i<=m;i++)for(int j=0;j<=m;j++)for(int k=0;k<=m;k++){
   int x=m-2*i,y=m-2*j,z=m-2*k;x*=x;y*=y;z*=z;
   int q=x+y+z,a=m*q*q-2*m*m*q-x*y-x*z-y*z;
   Z lo=0,hi=(Z(1)<<32)+1;
   while(hi-lo>1){
    Z t=(hi+lo)/2;
    if(t*t*q*q*q<=(Z(1)<<64))lo=t;else hi=t;
   }
   sum+=Z(w[i])*w[j]*w[k]*a*(a>=0?lo:hi);
  }
  if(sum<=0)bad++;
  printf("m=%d lower=0x%llx%016llx errors=%u\n",m,L(sum>>64),L(sum),bad);
 }
}
int main(){
 exact<<<1,1>>>();unsigned e;
 if(cudaGetLastError()||cudaDeviceSynchronize()||cudaMemcpyFromSymbol(&e,bad,4))return 2;
 return e!=0;
}
